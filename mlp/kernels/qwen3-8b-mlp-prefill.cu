/*
Qwen3-8B MLP prefill on H200: y = down( silu(gate(x)) * up(x) ), bf16 in/out, FP32 accumulate.

v2: two launches of one persistent WGMMA kernel.
  - Tiles of both operands stream through a shared-memory ring with TMA. There is no producer warp: the last
    warp to finish with a ring slot (shared-memory atomic) issues that slot's next load.
  - Phase 1 computes gate and up TOGETHER: each warpgroup holds a 64x128 gate and a 64x128 up accumulator in
    registers and shares one x tile between them, so silu(g)*u is a register-only epilogue. (v1 ran gate and
    up back to back through memory; its ~13K-cycle epilogues cost 16% of phase 1.)
  - Phase 2 (down) uses the same ring with one 64x256 accumulator per warpgroup.
  - Tiles run in groups of token rows, columns in order inside a group: SMs working side by side share each
    weight tile's HBM read, and x stays resident in L2 between columns.
*/
#include "../common/harness.h"
#include "../common/ptx.h"
#include <dlfcn.h>

constexpr int BK = 64;                            // K per ring slot
constexpr int BN = 256;                           // weight rows per ring slot: 256 down, or 128 gate + 128 up
constexpr int CHUNK = 64 * 64 * 2;                // one 64x64 bf16 epilogue box (8 KB)

struct Args {
    CUtensorMap x, gate, up, down, h, hbox, ybox; // hbox/ybox: 64x64 boxes used by the epilogue
    int S;
    int group;                                    // token-row tiles per scheduling group
};
template <int WG, int STAGES>
struct Cfg {
    static constexpr int TM = WG * 64;
    static constexpr int A_BYTES = TM * BK * 2, B_BYTES = BN * BK * 2;
    static constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static constexpr int EPI_OFF = STAGES * STAGE_BYTES;       // 2 chunks per warpgroup
    static constexpr int BAR_OFF = EPI_OFF + WG * 2 * CHUNK;
    static constexpr int SMEM = BAR_OFF + STAGES * 12;
    static constexpr int THREADS = WG * 128;
    static constexpr int REGS = WG == 3 ? 168 : 240;
};

__device__ __forceinline__ void wg_sync(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }

template <int WG, int STAGES, bool PHASE_DOWN>
__global__ __maxnreg__((Cfg<WG, STAGES>::REGS)) void mlp_kernel(const __grid_constant__ Args args) {
    using C = Cfg<WG, STAGES>;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t *full = (uint64_t *)(sm + C::BAR_OFF);
    int *done = (int *)(full + STAGES);                        // warps finished with each ring slot

    constexpr int TN = PHASE_DOWN ? 256 : 128;                 // output columns per tile
    constexpr int COLS = (PHASE_DOWN ? HIDDEN : INTER) / TN;
    constexpr int NK = (PHASE_DOWN ? INTER : HIDDEN) / BK;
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
        const int t = blockIdx.x + i / NK * gridDim.x;
        if (t >= tiles) return;
        int row, col;
        locate(t, row, col);
        const int k = i % NK * BK, s = i % STAGES;
        uint8_t *p = sm + s * C::STAGE_BYTES;
        mbar_arrive_expect_tx(full + s, C::STAGE_BYTES);
        if (PHASE_DOWN) {
            tma_load_2d(p, &args.down, full + s, k, col);
            tma_load_2d(p + C::B_BYTES, &args.h, full + s, k, row);
        } else {
            tma_load_2d(p, &args.gate, full + s, k, col);
            tma_load_2d(p + C::B_BYTES / 2, &args.up, full + s, k, col);
            tma_load_2d(p + C::B_BYTES, &args.x, full + s, k, row);
        }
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
    uint8_t *epi = sm + C::EPI_OFF + wg * 2 * CHUNK;
    int it = 0;
    float d[PHASE_DOWN ? 128 : 64], u[64];                     // down | gate, up
    for (auto &v : d) v = 0;
    for (auto &v : u) v = 0;

    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        int row, col;
        locate(t, row, col);
        row += wg * 64;
        for (int k = 0; k < NK; ++k, ++it) {
            const int s = it % STAGES;
            mbar_wait(full + s, (it / STAGES) & 1);
            const uint64_t db = wgmma_desc(sm + s * C::STAGE_BYTES);
            const uint64_t da = wgmma_desc(sm + s * C::STAGE_BYTES + C::B_BYTES + wg * 64 * BK * 2);
            wgmma_fence();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int acc = j ? 1 : k != 0;
                if constexpr (PHASE_DOWN) {
                    wgmma_m64n256k16(d, da + j * 2, db + j * 2, acc);
                } else {
                    const uint64_t dbu = wgmma_desc(sm + s * C::STAGE_BYTES + C::B_BYTES / 2);
                    wgmma_m64n128k16(d, da + j * 2, db + j * 2, acc);
                    wgmma_m64n128k16(u, da + j * 2, dbu + j * 2, acc);
                }
            }
            wgmma_commit();
            if (k) {
                wgmma_wait<1>();                               // this warp is done with the previous slot
                if (lane == 0) release(it - 1);
            }
        }
        wgmma_wait<0>();
        if (lane == 0) release(it - 1);

        // Epilogue: 64x64 boxes through a two-entry ring, written out by TMA.
#pragma unroll
        for (int c = 0; c < TN / 64; ++c) {
            uint8_t *buf = epi + (c & 1) * CHUNK;
            if (c % 2 == 0) {                                  // both ring entries free again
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
                    if constexpr (!PHASE_DOWN) {
                        v0 *= u[e] / (1.f + expf(-v0));
                        v1 *= u[e + 1] / (1.f + expf(-v1));
                    }
                    *(__nv_bfloat162 *)(buf + off) = __floats2bfloat162_rn(v0, v1);
                }
            }
            fence_async_smem();
            wg_sync(wg + 1);
            if (leader) {
                tma_store_2d(PHASE_DOWN ? &args.ybox : &args.hbox, buf, col + c * 64, row);
                tma_store_commit();
            }
        }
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

template <int WG, int STAGES>
void bench(const char *name, int group, const Mlp &m, const std::vector<float> &ref) {
    if (const char *f = getenv("BENCH_FILTER")) if (!strstr(name, f)) return;
    using C = Cfg<WG, STAGES>;
    Args a;
    a.S = m.S;
    a.x = tensor_map(m.x, m.S, HIDDEN, C::TM);
    a.gate = tensor_map(m.gate, INTER, HIDDEN, BN / 2);
    a.up = tensor_map(m.up, INTER, HIDDEN, BN / 2);
    a.down = tensor_map(m.down, HIDDEN, INTER, BN);
    a.h = tensor_map(m.h, m.S, INTER, C::TM);
    a.hbox = tensor_map(m.h, m.S, INTER, 64);
    a.ybox = tensor_map(m.y, m.S, HIDDEN, 64);
    auto k1 = mlp_kernel<WG, STAGES, false>;
    auto k2 = mlp_kernel<WG, STAGES, true>;
    CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    const int rows = (m.S + C::TM - 1) / C::TM;
    a.group = std::min(group, rows);
    const int g1 = std::min(132, rows * INTER / 128), g2 = std::min(132, rows * HIDDEN / 256);
    report(name, m, [&] {
        k1<<<g1, C::THREADS, C::SMEM>>>(a);
        k2<<<g2, C::THREADS, C::SMEM>>>(a);
    }, ref);
    CUDA_CHECK(cudaGetLastError());
}

int main(int argc, char **argv) {
    for (int S : seq_lens(argc, argv, {512, 2048, 4096})) {
        Mlp m = make_mlp(S);
        auto ref = fp32_reference(m);
        bench<2, 4>("v2 128 all-rows", 1 << 20, m, ref);
        bench<2, 4>("v2 128 group16", 16, m, ref);
        bench<2, 4>("v2 128 group8", 8, m, ref);
        bench<3, 3>("v2 192 all-rows", 1 << 20, m, ref);
        free_mlp(m);
    }
}
