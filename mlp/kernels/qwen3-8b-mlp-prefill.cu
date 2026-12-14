/*
Qwen3-8B MLP prefill on H200: y = down( silu(gate(x)) * up(x) ), bf16 in/out, FP32 accumulate.

v7: two launches of one persistent WGMMA kernel (v4 plus SM pairs; the single launch of v5/v6 is gone).
  - Tiles of both operands stream through a 4-slot shared-memory ring with TMA. There is no producer warp: the
    last warp to finish with a ring slot (shared-memory atomic) issues that slot's next load.
  - Each of two warpgroups owns a 64x256 FP32 accumulator in registers and drives m64n256k16 WGMMAs.
  - Phase 1 runs gate then up for the same output tile. silu(g) waits in registers as bf16 (64 per thread)
    during the up pass, so shared memory is left entirely to the ring: 3 slots starve the tensor cores.
  - SiLU uses single-instruction ex2/rcp approximations instead of an IEEE division.
  - K-split: when the tiles would not fill the GPU evenly (short prompts), KS SMs each sum 1/KS of the inner
    dimension of one tile and part 0 adds the FP32 partials.
  - SM pairs (PAIR, a 2-block cluster): both SMs work on the same weight columns and neighbouring token rows. The
    ring counter is shared: the last of their 16 warps to finish with a slot issues its next loads for both. Each
    weight slot is read from L2 once and multicast, which removes a third of the L2 reads.
  - Tiles run in groups of 16 token-row tiles, columns in order inside a group: SMs working side by side share
    each weight tile's HBM read, and x is reused from L2. Less traffic = less power = higher clock.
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
    float *partial;                               // K-split partial sums
    int *ready;                                   // K-split partials available, per warpgroup
    unsigned long long *diag;
    int group;                                    // token-row tiles per scheduling group
};
enum Phase { GATE_UP, DOWN };
constexpr int WG = 2, STAGES = 4;                  // warpgroups per block, ring slots
constexpr int TM = WG * 64;
constexpr int A_BYTES = TM * BK * 2, B_BYTES = BN * BK * 2, SLOT = A_BYTES + B_BYTES;
constexpr int EPI_OFF = STAGES * SLOT;             // two 64x64 output boxes per warpgroup
constexpr int BAR_OFF = EPI_OFF + WG * 2 * CHUNK;
constexpr int SMEM = BAR_OFF + STAGES * 12;
constexpr int THREADS = WG * 128;

__device__ __forceinline__ void wg_sync(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }

template <Phase V, int KS, bool PAIR, bool DIAG>
__global__ __maxnreg__((255)) __cluster_dims__((PAIR ? 2 : 1), 1, 1) void mlp_kernel(const __grid_constant__ Args args) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t *full = (uint64_t *)(sm + BAR_OFF);
    int *done = (int *)(full + STAGES);                        // warps finished with each ring slot

    constexpr int OPS = V == GATE_UP ? 2 : 1;                  // gate pass, then up pass
    constexpr int COLS = (V == DOWN ? HIDDEN : INTER) / BN;
    constexpr int NK = (V == DOWN ? INTER : HIDDEN) / BK / KS;
    constexpr int C = PAIR ? 2 : 1, TH = TM * C;               // SMs per tile, token rows per tile
    const int G = gridDim.x / C, b = blockIdx.x / C, me = blockIdx.x % C;
    const int rows = (args.S + TH - 1) / TH;
    const int units = rows * COLS * KS;                        // unit = tile * KS + part
    const int part = b % KS;                                   // G % KS == 0, so fixed per block

    auto locate = [&](int t, int &row, int &col) {             // tile index -> first output row / column
        const int g = t / (args.group * COLS), in = t - g * args.group * COLS;
        const int n = min(args.group, rows - g * args.group);
        row = (g * args.group + in % n) * TH;
        col = in / n * BN;
    };
    // Issue the loads of ring iteration `i` (its tile, pass and k all follow from it).
    auto issue = [&](int i) {
        const int unit = b + i / (NK * OPS) * G;
        if (unit >= units) return;
        int row, col;
        locate(unit / KS, row, col);
        const int k = (i % NK + part * NK) * BK, s = i % STAGES;
        uint8_t *p = sm + s * SLOT;
        const CUtensorMap *w = V == DOWN ? &args.down : i / NK % 2 ? &args.up : &args.gate;
        const CUtensorMap *in = V == DOWN ? &args.h : &args.x;
        if constexpr (PAIR) {
            for (int m = 0; m < C; ++m) mbar_arrive_expect_tx_remote(full + s, m, SLOT);
            tma_load_2d_multicast(p, w, full + s, k, col, 3);
            for (int m = 0; m < C; ++m) tma_load_2d_multicast(p + B_BYTES, in, full + s, k, row + m * TM, 1 << m);
        } else {
            mbar_arrive_expect_tx(full + s, SLOT);
            tma_load_2d(p, w, full + s, k, col);
            tma_load_2d(p + B_BYTES, in, full + s, k, row);
        }
    };
    auto release = [&](int i) {                                // called once per warp per iteration
        int *q = done + i % STAGES;
        if constexpr (PAIR) {                                  // the counter lives in the pair's first SM
            if (cluster_add(q, 0, 1) == C * WG * 4 - 1) {
                cluster_add(q, 0, -C * WG * 4);
                issue(i + STAGES);
            }
        } else if (atomicAdd(q, 1) == WG * 4 - 1) {
            *q = 0;
            issue(i + STAGES);
        }
    };

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int i = 0; i < STAGES; ++i) { mbar_init(full + i, 1); done[i] = 0; }
        mbar_init_fence();
    }
    if (PAIR) cluster_sync(); else __syncthreads();
    if (tid == 0 && me == 0)
        for (int i = 0; i < STAGES; ++i) issue(i);

    const int wg = tid / 128, wtid = tid % 128, lane = tid % 32, warp = wtid / 32;
    const bool leader = wtid == 0;
    uint8_t *epi = sm + EPI_OFF + wg * 2 * CHUNK;
    int it = 0;
    float d[128];
    uint32_t g[V == GATE_UP ? 64 : 1];                         // this thread's share of silu(gate), packed bf16 pairs
    uint64_t c_wait = 0, c_epi = 0, c0 = clock64(), c1;
    for (auto &v : d) v = 0;

    for (int unit = b; unit < units; unit += G) {
        int row, col;
        locate(unit / KS, row, col);
        row += me * TM + wg * 64;
#pragma unroll
        for (int op = 0; op < OPS; ++op) {
            for (int k = 0; k < NK; ++k, ++it) {
                const int s = it % STAGES;
                if (DIAG) c1 = clock64();
                mbar_wait(full + s, (it / STAGES) & 1);
                if (DIAG) c_wait += clock64() - c1;
                const uint64_t db = wgmma_desc(sm + s * SLOT);
                const uint64_t da = wgmma_desc(sm + s * SLOT + B_BYTES + wg * 64 * BK * 2);
                wgmma_fence();
#pragma unroll
                for (int j = 0; j < 4; ++j) wgmma_m64n256k16(d, da + j * 2, db + j * 2, j ? 1 : k != 0);
                wgmma_commit();
                if (k) {
                    wgmma_wait<1>();                           // this warp is done with the previous slot
                    if (lane == 0) release(it - 1);
                }
            }
            wgmma_wait<0>();
            if (lane == 0) release(it - 1);
            if (DIAG) c1 = clock64();

            if constexpr (KS > 1) {                            // combine the K-split partial sums
                const size_t slot = (size_t)(unit / KS) * OPS + op;
                int *ready = args.ready + slot * WG + wg;
                float *q = args.partial + (slot * (KS - 1) * WG + wg) * 128 * 128 + wtid;
                if (part) {
                    q += (size_t)(part - 1) * WG * 128 * 128;
#pragma unroll
                    for (int e = 0; e < 128; ++e) q[e * 128] = d[e];
                    __threadfence();
                    wg_sync(wg + 1);
                    if (leader) atomicAdd(ready, 1);
                    if (DIAG) c_epi += clock64() - c1;
                    continue;
                }
                if (leader) {
                    while (atomicAdd(ready, 0) != KS - 1) {}
                    *ready = 0;
                    __threadfence();
                }
                wg_sync(wg + 1);
                for (int p = 1; p < KS; ++p, q += WG * 128 * 128)
#pragma unroll
                    for (int e = 0; e < 128; ++e) d[e] += q[e * 128];
            }

            if constexpr (V == GATE_UP) {
                if (op == 0) {                                 // keep silu(g) in registers for the up pass
#pragma unroll
                    for (int e = 0; e < 64; ++e) g[e] = pack_bf16(silu(d[2 * e]), silu(d[2 * e + 1]));
                    if (DIAG) c_epi += clock64() - c1;
                    continue;
                }
            }
            // Write the tile: four 64x64 boxes through a two-entry ring, stored by TMA.
#pragma unroll
            for (int c = 0; c < BN / 64; ++c) {
                uint8_t *buf = epi + c % 2 * CHUNK;
                if (c % 2 == 0) {                              // both entries free again
                    if (leader) tma_store_wait_read();
                    wg_sync(wg + 1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {                  // 8 columns per i
#pragma unroll
                    for (int half = 0; half < 2; ++half) {     // rows r and r + 8
                        const int r = warp * 16 + lane / 4 + half * 8;
                        const int off = r * 128 + ((i ^ (r & 7)) * 16) + (lane & 3) * 4;
                        const int e = (c * 8 + i) * 2 + half;
                        float v0 = d[2 * e], v1 = d[2 * e + 1];
                        if constexpr (V == GATE_UP) {
                            v0 *= __uint_as_float(g[e] << 16);
                            v1 *= __uint_as_float(g[e] & 0xFFFF0000u);
                        }
                        *(uint32_t *)(buf + off) = pack_bf16(v0, v1);
                    }
                }
                fence_async_smem();
                wg_sync(wg + 1);
                if (leader) {
                    tma_store_2d(V == DOWN ? &args.ybox : &args.hbox, buf, col + c * 64, row);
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
    if (PAIR) cluster_sync();                                  // the partner may still issue loads into this SM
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

// K-split factor with the shortest schedule (in full-tile times), counting the measured cost of combining.
static int pick_split(int tiles, double over2, double over4) {
    double best = (tiles + 131) / 132, c2 = (tiles * 2 + 131) / 132 / 2. * over2, c4 = (tiles * 4 + 131) / 132 / 4. * over4;
    return c2 < best && c2 <= c4 ? 2 : c4 < best ? 4 : 1;
}

void bench(const char *name, bool pair, const Mlp &m, const std::vector<float> &ref) {
    if (const char *f = getenv("BENCH_FILTER")) if (!strstr(name, f)) return;
    const int C = pair ? 2 : 1;
    const int rows = (m.S + TM * C - 1) / (TM * C), t1 = rows * INTER / BN, t2 = rows * HIDDEN / BN;
    const int ks1 = pair ? 1 : pick_split(t1, 1.2, 99), ks2 = pair ? 1 : pick_split(t2, 1.08, 1.15);
    Args a;
    a.S = m.S;
    a.group = std::min(16 / C, rows);
    a.x = tensor_map(m.x, m.S, HIDDEN, TM);
    a.gate = tensor_map(m.gate, INTER, HIDDEN, BN);
    a.up = tensor_map(m.up, INTER, HIDDEN, BN);
    a.down = tensor_map(m.down, HIDDEN, INTER, BN);
    a.h = tensor_map(m.h, m.S, INTER, TM);
    a.hbox = tensor_map(m.h, m.S, INTER, 64);
    a.ybox = tensor_map(m.y, m.S, HIDDEN, 64);
    CUDA_CHECK(cudaMalloc(&a.diag, 132 * WG * 24));
    const size_t slots = std::max<size_t>(1, std::max(t1 * 2 * (ks1 - 1), t2 * (ks2 - 1)));
    CUDA_CHECK(cudaMalloc(&a.partial, slots * WG * 128 * 128 * 4));
    CUDA_CHECK(cudaMalloc(&a.ready, t1 * 2 * WG * 4));
    CUDA_CHECK(cudaMemset(a.ready, 0, t1 * 2 * WG * 4));
    const int g1 = std::min(132 / C, t1 * ks1) * C, g2 = std::min(132 / C, t2 * ks2) * C;
    auto run = [&](auto k, int g) {
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        k<<<g, THREADS, SMEM>>>(a);
    };
    auto p1 = [&](auto diag) {
        constexpr bool D = decltype(diag)::value;
        run(pair ? mlp_kernel<GATE_UP, 1, true, D> : ks1 == 1 ? mlp_kernel<GATE_UP, 1, false, D> : mlp_kernel<GATE_UP, 2, false, D>, g1);
    };
    auto p2 = [&](auto diag) {
        constexpr bool D = decltype(diag)::value;
        run(pair ? mlp_kernel<DOWN, 1, true, D> : ks2 == 1 ? mlp_kernel<DOWN, 1, false, D> : ks2 == 2 ? mlp_kernel<DOWN, 2, false, D> : mlp_kernel<DOWN, 4, false, D>, g2);
    };
    report(name, m, [&] { p1(std::false_type{}); p2(std::false_type{}); }, ref);
    CUDA_CHECK(cudaGetLastError());
    if (!getenv("BENCH_ONCE")) {
        auto diag = [&](const char *what, int g, int ks, double fl) {
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<unsigned long long> q(g * WG * 3);
            cudaMemcpy(q.data(), a.diag, q.size() * 8, cudaMemcpyDeviceToHost);
            double s[3] = {}, mx = 0;
            for (size_t i = 0; i < q.size(); ++i) { s[i % 3] += (double)q[i] / (g * WG); if (i % 3 == 0) mx = std::max(mx, (double)q[i]); }
            printf("    %-8s split %d on %3d SMs: avg %8.0f max %8.0f clk, ideal (132 SMs) %8.0f = %4.1f%% of max | load wait %4.1f%% | epilogue %4.1f%%\n",
                   what, ks, g, s[0], mx, fl / 132 / 4096, 100 * fl / 132 / 4096 / mx, 100 * s[1] / s[0], 100 * s[2] / s[0]);
        };
        p1(std::true_type{});
        diag("gate+up", g1, ks1, m.flops() * 2 / 3);
        p2(std::true_type{});
        diag("down", g2, ks2, m.flops() / 3);
    }
    cudaFree(a.diag); cudaFree(a.partial); cudaFree(a.ready);
}

int main(int argc, char **argv) {
    for (int S : seq_lens(argc, argv, {512, 1024, 2048, 4096})) {
        Mlp m = make_mlp(S);
        auto ref = fp32_reference(m);
        bench("v7 single", false, m, ref);
        bench("v7 pair", true, m, ref);
        free_mlp(m);
    }
}
