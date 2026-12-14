/*
Qwen3-8B MLP prefill on H200: y = down( silu(gate(x)) * up(x) ), bf16 in/out, FP32 accumulate.

v3: two launches of one persistent WGMMA kernel.
  - Tiles of both operands stream through a shared-memory ring with TMA. There is no producer warp: the last
    warp to finish with a ring slot (shared-memory atomic) issues that slot's next load.
  - Each warpgroup (128 threads) owns a 64x256 FP32 accumulator in registers and drives m64n256k16 WGMMAs.
    Narrower 64x128 ops were slower (v2).
  - Phase 1 runs gate then up for the same output tile. silu(g) stays in shared memory between the two
    passes, so the multiply is fused with no trip through L2.
  - SiLU uses single-instruction ex2/rcp approximations. An IEEE division here cost v1 ~13K cycles per tile.
  - Tiles run in groups of token rows, columns in order inside a group: SMs working side by side share each
    weight tile's HBM read, and x stays resident in L2 between columns. Less traffic = less power = higher clock.
*/
#include "../common/harness.h"
#include "../common/ptx.h"
#include <dlfcn.h>

constexpr int BK = 64;                            // K per ring slot
constexpr int BN = 256;                           // weight rows per ring slot: output columns of a tile
constexpr int CHUNK = 64 * 64 * 2;                // one 64x64 bf16 epilogue box (8 KB)

struct Args {
    CUtensorMap x, gate, up, down, h, hbox, ybox; // hbox/ybox: 64x64 boxes used by the epilogue
    int S;
    unsigned long long *diag;
    int group;                                    // token-row tiles per scheduling group
};
enum Phase { GATE_UP, DOWN };
template <int WG, int STAGES, Phase V>
struct Cfg {
    static constexpr int TM = WG * 64;
    static constexpr int A_BYTES = TM * BK * 2, B_BYTES = BN * BK * 2;
    static constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static constexpr int EPI_CHUNKS = V == GATE_UP ? 4 : 2;
    static constexpr int EPI_OFF = STAGES * STAGE_BYTES;       // output boxes, per warpgroup
    static constexpr int BAR_OFF = EPI_OFF + WG * EPI_CHUNKS * CHUNK;
    static constexpr int SMEM = BAR_OFF + STAGES * 12;
    static constexpr int THREADS = WG * 128;
    static constexpr int REGS = WG == 3 ? 168 : 240;
};

__device__ __forceinline__ void wg_sync(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }

template <int WG, int STAGES, Phase V, bool DIAG>
__global__ __maxnreg__((Cfg<WG, STAGES, V>::REGS)) void mlp_kernel(const __grid_constant__ Args args) {
    using C = Cfg<WG, STAGES, V>;
    constexpr int OPS = V == GATE_UP ? 2 : 1;                  // gate pass, then up pass
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t *full = (uint64_t *)(sm + C::BAR_OFF);
    int *done = (int *)(full + STAGES);                        // warps finished with each ring slot

    constexpr int TN = BN;                                     // output columns per tile
    constexpr int COLS = ((V == DOWN) ? HIDDEN : INTER) / TN;
    constexpr int NK = ((V == DOWN) ? INTER : HIDDEN) / BK;
    const int rows = (args.S + C::TM - 1) / C::TM;
    const int tiles = rows * COLS;

    auto locate = [&](int t, int &row, int &col) {             // tile index -> first output row / column
        const int g = t / (args.group * COLS), in = t - g * args.group * COLS;
        const int n = min(args.group, rows - g * args.group);
        row = (g * args.group + in % n) * C::TM;
        col = in / n * TN;
    };
    // Issue the loads of ring iteration `i` (its tile and k follow from it).
    auto issue = [&](int i) {
        const int t = blockIdx.x + i / (NK * OPS) * gridDim.x;
        if (t >= tiles) return;
        int row, col;
        locate(t, row, col);
        const int k = i % NK * BK, s = i % STAGES;
        uint8_t *p = sm + s * C::STAGE_BYTES;
        mbar_arrive_expect_tx(full + s, C::STAGE_BYTES);
        tma_load_2d(p, V == DOWN ? &args.down : i / NK % 2 ? &args.up : &args.gate, full + s, k, col);
        tma_load_2d(p + C::B_BYTES, V == DOWN ? &args.h : &args.x, full + s, k, row);
    };
    auto release = [&](int i) {                                // called once per warp per iteration
        if (atomicAdd(done + i % STAGES, 1) == WG * 4 - 1) {
            done[i % STAGES] = 0;
            issue(i + STAGES);
        }
    };

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int i = 0; i < STAGES; ++i) { mbar_init(full + i, 1); done[i] = 0; }
        mbar_init_fence();
        for (int i = 0; i < STAGES; ++i) issue(i);
    }
    __syncthreads();

    const int wg = tid / 128, wtid = tid % 128, lane = tid % 32, warp = wtid / 32;
    const bool leader = wtid == 0;
    uint8_t *epi = sm + C::EPI_OFF + wg * C::EPI_CHUNKS * CHUNK;
    int it = 0;
    float d[128];
    uint64_t c_wait = 0, c_epi = 0, c0 = clock64(), c1;
    for (auto &v : d) v = 0;

    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        int row, col;
        locate(t, row, col);
        row += wg * 64;
        for (int op = 0; op < OPS; ++op) {
        for (int k = 0; k < NK; ++k, ++it) {
            const int s = it % STAGES;
            if (DIAG) c1 = clock64();
            mbar_wait(full + s, (it / STAGES) & 1);
            if (DIAG) c_wait += clock64() - c1;
            const uint64_t db = wgmma_desc(sm + s * C::STAGE_BYTES);
            const uint64_t da = wgmma_desc(sm + s * C::STAGE_BYTES + C::B_BYTES + wg * 64 * BK * 2);
            wgmma_fence();
#pragma unroll
            for (int j = 0; j < 4; ++j) wgmma_m64n256k16(d, da + j * 2, db + j * 2, j ? 1 : k != 0);
            wgmma_commit();
            if (k) {
                wgmma_wait<1>();                               // this warp is done with the previous slot
                if (lane == 0) release(it - 1);
            }
        }
        wgmma_wait<0>();
        if (lane == 0) release(it - 1);
        if (DIAG) c1 = clock64();

        // Epilogue: 64x64 boxes through a two-entry ring, written out by TMA.
#pragma unroll
        for (int c = 0; c < TN / 64; ++c) {
            uint8_t *buf = epi + c % C::EPI_CHUNKS * CHUNK;
            if (c % C::EPI_CHUNKS == 0 && op == 0) {                                  // both ring entries free again
                if (leader) tma_store_wait_read();
                wg_sync(wg + 1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {                      // 8 columns per i
#pragma unroll
                for (int half = 0; half < 2; ++half) {         // rows r and r + 8
                    const int r = warp * 16 + lane / 4 + half * 8;
                    const int off = r * 128 + ((i ^ (r & 7)) * 16) + (lane & 3) * 4;
                    const int e = (c * 8 + i) * 4 + half * 2;
                    float v0 = d[e], v1 = d[e + 1];
                    if constexpr (V == GATE_UP) {                 // gate pass parks silu(g) in shared memory, up multiplies it
                        if (op == 0) {
                            v0 = silu(v0);
                            v1 = silu(v1);
                        } else {
                            const __nv_bfloat162 g = *(__nv_bfloat162 *)(buf + off);
                            v0 *= __low2float(g);
                            v1 *= __high2float(g);
                        }
                    }
                    *(__nv_bfloat162 *)(buf + off) = __floats2bfloat162_rn(v0, v1);
                }
            }
            if (V == GATE_UP && op == 0) continue;
            fence_async_smem();
            wg_sync(wg + 1);
            if (leader) {
                tma_store_2d((V == DOWN) ? &args.ybox : &args.hbox, buf, col + c * 64, row);
                tma_store_commit();
            }
        }
        if (DIAG) c_epi += clock64() - c1;
        }
    }
    if (DIAG && leader) {
        unsigned long long *q = args.diag + (blockIdx.x * WG + wg) * 3;
        q[0] = clock64() - c0; q[1] = c_wait; q[2] = c_epi;
    }
    if (leader) tma_store_wait();
}

// --------------------------------------------------------------------------- host
static CUtensorMap tensor_map(void *p, int rows, int cols, int box_rows) {
    static auto enc = (decltype(&cuTensorMapEncodeTiled))dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled");
    CUtensorMap m;
    cuuint64_t dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, stride[1] = {(cuuint64_t)cols * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
    CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p, dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r) { fprintf(stderr, "cuTensorMapEncodeTiled: %d\n", r); exit(1); }
    return m;
}

template <int WG1, int ST1, int WG2, int ST2>
void bench(const char *name, int group1, int group2, const Mlp &m, const std::vector<float> &ref) {
    if (const char *f = getenv("BENCH_FILTER")) if (!strstr(name, f)) return;
    using C1 = Cfg<WG1, ST1, GATE_UP>;
    using C2 = Cfg<WG2, ST2, DOWN>;
    Args a;
    a.S = m.S;
    a.x = tensor_map(m.x, m.S, HIDDEN, C1::TM);
    a.gate = tensor_map(m.gate, INTER, HIDDEN, BN);
    a.up = tensor_map(m.up, INTER, HIDDEN, BN);
    a.down = tensor_map(m.down, HIDDEN, INTER, BN);
    a.h = tensor_map(m.h, m.S, INTER, C2::TM);
    a.hbox = tensor_map(m.h, m.S, INTER, 64);
    a.ybox = tensor_map(m.y, m.S, HIDDEN, 64);
    CUDA_CHECK(cudaMalloc(&a.diag, 132 * 3 * 24));
    const int r1 = (m.S + C1::TM - 1) / C1::TM, r2 = (m.S + C2::TM - 1) / C2::TM;
    const int g1 = std::min(132, r1 * INTER / BN), g2 = std::min(132, r2 * HIDDEN / BN);
    auto run = [&](auto k, int g, int group, auto c) {
        a.group = group;
        using C = decltype(c);
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        k<<<g, C::THREADS, C::SMEM>>>(a);
    };
    auto p1 = [&] { run(mlp_kernel<WG1, ST1, GATE_UP, false>, g1, std::min(group1, r1), C1{}); };
    auto p2 = [&] { run(mlp_kernel<WG2, ST2, DOWN, false>, g2, std::min(group2, r2), C2{}); };
    report(name, m, [&] { p1(); p2(); }, ref);
    CUDA_CHECK(cudaGetLastError());
    if (getenv("BENCH_ONCE")) return;
    auto diag = [&](const char *what, int g, int WG, double fl) {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<unsigned long long> q(g * WG * 3);
        cudaMemcpy(q.data(), a.diag, q.size() * 8, cudaMemcpyDeviceToHost);
        double s[3] = {};
        for (size_t i = 0; i < q.size(); ++i) s[i % 3] += (double)q[i] / (g * WG);
        printf("    %-8s %8.0f clk/SM, ideal %8.0f (%4.1f%%) | waiting on loads %4.1f%% | epilogue %4.1f%% (per warpgroup)\n", what,
               s[0], fl / g / 4096, 100 * fl / g / 4096 / s[0], 100 * s[1] / s[0], 100 * s[2] / s[0]);
    };
    run(mlp_kernel<WG1, ST1, GATE_UP, true>, g1, std::min(group1, r1), C1{});
    diag("gate+up", g1, WG1, m.flops() * 2 / 3);
    run(mlp_kernel<WG2, ST2, DOWN, true>, g2, std::min(group2, r2), C2{});
    diag("down", g2, WG2, m.flops() / 3);
    cudaFree(a.diag);
}

int main(int argc, char **argv) {
    for (int S : seq_lens(argc, argv, {512, 2048, 4096})) {
        Mlp m = make_mlp(S);
        auto ref = fp32_reference(m);
        constexpr int ALL = 1 << 20;
        bench<2, 3, 2, 4>("v3 128 all/all", ALL, ALL, m, ref);
        bench<2, 3, 2, 4>("v3 128 g16/g16", 16, 16, m, ref);
        bench<2, 3, 2, 4>("v3 128 g8/g16", 8, 16, m, ref);
        bench<3, 2, 2, 4>("v3 192+128 all/g16", ALL, 16, m, ref);
        bench<3, 2, 2, 4>("v3 192+128 g11/g16", 11, 16, m, ref);
        free_mlp(m);
    }
}
