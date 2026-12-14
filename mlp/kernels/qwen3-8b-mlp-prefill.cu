/*
Qwen3-8B MLP prefill on H200: y = down( silu(gate(x)) * up(x) ), bf16 in/out, FP32 accumulate.

v6: a persistent WGMMA kernel that runs gate/up tiles, then down tiles.
  - Long prompts: two launches, one per phase. SMs stay in step, so neighbours share HBM and L2 reads.
  - Short prompts (S <= 384): one launch. A down tile starts once its own token rows of h are complete (per-row
    counters). The ~14 us saved per launch outweighs the lost lockstep there.
  - Tiles of both operands stream through a 4-slot shared-memory ring with TMA. There is no producer warp: the
    last warp to finish with a ring slot (shared-memory atomic) issues that slot's next load.
  - Each of two warpgroups owns a 64x256 FP32 accumulator in registers and drives m64n256k16 WGMMAs.
  - Phase 1 (gate/up) runs gate then up for the same output tile. silu(g) waits in registers as bf16 (64 per thread)
    during the up pass, so shared memory is left entirely to the ring: 3 slots starve the tensor cores.
  - SiLU uses single-instruction ex2/rcp approximations instead of an IEEE division.
  - K-split: when the tiles would not fill the GPU evenly (short prompts), KS SMs each sum 1/KS of the inner
    dimension of one tile and part 0 adds the FP32 partials.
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
    int *rows_done;                               // gate/up tiles finished per token-row tile, over all calls
    int rows_target;                              // value of rows_done once this call's h row is complete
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

struct Stats { uint64_t wait = 0, epi = 0; };

// Work units are numbered gate/up first, then down; SM b runs units b, b + gridDim.x, ... in order.
// unit = first + tile * KS + part. `it` counts ring iterations over the whole kernel.
template <Phase V, int KS, bool DIAG>
__device__ __forceinline__ void run_phase(const Args &args, uint8_t *sm, int first, int units, int &it, float (&d)[128], Stats &st) {
    uint64_t *full = (uint64_t *)(sm + BAR_OFF);
    int *done = (int *)(full + STAGES);                        // warps finished with each ring slot

    constexpr int OPS = V == GATE_UP ? 2 : 1;                  // gate pass, then up pass
    constexpr int COLS = (V == DOWN ? HIDDEN : INTER) / BN;
    constexpr int NK = (V == DOWN ? INTER : HIDDEN) / BK / KS;
    const int rows = (args.S + TM - 1) / TM;
    const int G = gridDim.x, b = blockIdx.x;
    const int u0 = (b >= first ? b : b + (first - b + G - 1) / G * G) - first;  // this SM's first unit
    const int it0 = it;                                        // always a multiple of STAGES

    auto locate = [&](int t, int &row, int &col) {             // tile index -> first output row / column
        const int g = t / (args.group * COLS), in = t - g * args.group * COLS;
        const int n = min(args.group, rows - g * args.group);
        row = (g * args.group + in % n) * TM;
        col = in / n * BN;
    };
    // Issue the loads of ring iteration `i` (its tile, pass and k all follow from it).
    auto issue = [&](int i) {
        const int j = i - it0, unit = u0 + j / (NK * OPS) * G;
        if (unit >= units) return;
        int row, col;
        locate(unit / KS, row, col);
        if (V == DOWN && j % NK == 0) {                        // wait for this tile's rows of h
            while (atomicAdd(args.rows_done + row / TM, 0) - args.rows_target < 0) {}
            __threadfence();
        }
        const int k = (j % NK + unit % KS * NK) * BK, s = i % STAGES;
        uint8_t *p = sm + s * SLOT;
        mbar_arrive_expect_tx(full + s, SLOT);
        tma_load_2d(p, V == DOWN ? &args.down : j / NK % 2 ? &args.up : &args.gate, full + s, k, col);
        tma_load_2d(p + B_BYTES, V == DOWN ? &args.h : &args.x, full + s, k, row);
    };
    auto release = [&](int i) {                                // called once per warp per iteration
        if (atomicAdd(done + i % STAGES, 1) == WG * 4 - 1) {
            done[i % STAGES] = 0;
            issue(i + STAGES);
        }
    };

    const int tid = threadIdx.x;
    if (tid == 0)
        for (int i = 0; i < STAGES; ++i) issue(it0 + i);

    const int wg = tid / 128, wtid = tid % 128, lane = tid % 32, warp = wtid / 32;
    const bool leader = wtid == 0;
    uint8_t *epi = sm + EPI_OFF + wg * 2 * CHUNK;
    uint32_t g[V == GATE_UP ? 64 : 1];                         // this thread's share of silu(gate), packed bf16 pairs
    uint64_t c1 = 0;
    int stored_row = -1;                                       // h row whose TMA stores are still in flight
    auto publish = [&] {                                       // leader: make the last tile's rows visible to down
        tma_store_wait();
        if (V == GATE_UP && stored_row >= 0) {
            __threadfence();
            atomicAdd(args.rows_done + stored_row, 1);
        }
    };

    for (int unit = u0; unit < units; unit += G) {
        const int part = unit % KS;
        int row, col;
        locate(unit / KS, row, col);
        row += wg * 64;
#pragma unroll
        for (int op = 0; op < OPS; ++op) {
            for (int k = 0; k < NK; ++k, ++it) {
                const int s = it % STAGES;
                if (DIAG) c1 = clock64();
                mbar_wait(full + s, (it / STAGES) & 1);
                if (DIAG) st.wait += clock64() - c1;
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
                const size_t slot = (size_t)first * 2 + unit / KS * OPS + op;  // disjoint between phases
                int *ready = args.ready + slot * WG + wg;
                float *q = args.partial + (slot * 3 * WG + wg) * 128 * 128 + wtid;
                if (part) {
                    q += (size_t)(part - 1) * WG * 128 * 128;
#pragma unroll
                    for (int e = 0; e < 128; ++e) q[e * 128] = d[e];
                    __threadfence();
                    wg_sync(wg + 1);
                    if (leader) atomicAdd(ready, 1);
                    if (DIAG) st.epi += clock64() - c1;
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
                    if (DIAG) st.epi += clock64() - c1;
                    continue;
                }
            }
            // Write the tile: four 64x64 boxes through a two-entry ring, stored by TMA.
#pragma unroll
            for (int c = 0; c < BN / 64; ++c) {
                uint8_t *buf = epi + c % 2 * CHUNK;
                if (c % 2 == 0) {                              // both entries free again
                    if (leader) c ? tma_store_wait_read() : publish();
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
            stored_row = row / TM;
            if (DIAG) st.epi += clock64() - c1;
        }
    }
    if (leader) publish();
}

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

enum Launch { BOTH, ONLY_GATE_UP, ONLY_DOWN };

template <int KS1, int KS2, Launch L, bool DIAG>
__global__ __maxnreg__((255)) void mlp_kernel(const __grid_constant__ Args args) {
    extern __shared__ __align__(1024) uint8_t sm[];
    const uint64_t t0 = DIAG ? now_ns() : 0, c0 = DIAG ? clock64() : 0;
    if (threadIdx.x == 0) {
        uint64_t *full = (uint64_t *)(sm + BAR_OFF);
        for (int i = 0; i < STAGES; ++i) { mbar_init(full + i, 1); ((int *)(full + STAGES))[i] = 0; }
        mbar_init_fence();
    }
    __syncthreads();

    const int rows = (args.S + TM - 1) / TM;
    const int n1 = L == ONLY_DOWN ? 0 : rows * (INTER / BN) * KS1, n2 = rows * (HIDDEN / BN) * KS2;
    int it = 0;
    float d[128];
    for (auto &v : d) v = 0;
    Stats s1, s2;
    if (L != ONLY_DOWN) run_phase<GATE_UP, KS1, DIAG>(args, sm, 0, n1, it, d, s1);
    if (L == BOTH) __syncthreads();
    const uint64_t c1 = DIAG ? clock64() : 0;
    if (L != ONLY_GATE_UP) run_phase<DOWN, KS2, DIAG>(args, sm, n1, n2, it, d, s2);

    if (DIAG && threadIdx.x == 0) {                            // sampled on warpgroup 0
        unsigned long long *q = args.diag + blockIdx.x * 8;
        q[0] = t0; q[1] = now_ns(); q[2] = clock64() - c0; q[3] = c1 - c0;
        q[4] = s1.wait; q[5] = s1.epi; q[6] = s2.wait; q[7] = s2.epi;
    }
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

template <bool D>
static void configure() {                                      // allow the full shared memory in every variant
    for (auto k : {mlp_kernel<1, 1, BOTH, D>, mlp_kernel<1, 2, BOTH, D>, mlp_kernel<1, 4, BOTH, D>, mlp_kernel<2, 1, BOTH, D>,
                   mlp_kernel<2, 2, BOTH, D>, mlp_kernel<2, 4, BOTH, D>, mlp_kernel<1, 1, ONLY_GATE_UP, D>, mlp_kernel<2, 1, ONLY_GATE_UP, D>,
                   mlp_kernel<1, 1, ONLY_DOWN, D>, mlp_kernel<1, 2, ONLY_DOWN, D>, mlp_kernel<1, 4, ONLY_DOWN, D>})
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
}

void bench(const char *name, int group, const Mlp &m, const std::vector<float> &ref) {
    if (const char *f = getenv("BENCH_FILTER")) if (!strstr(name, f)) return;
    const int rows = (m.S + TM - 1) / TM, t1 = rows * INTER / BN, t2 = rows * HIDDEN / BN;
    const int ks1 = pick_split(t1, 1.2, 99), ks2 = pick_split(t2, 1.08, 1.15);
    const bool single = m.S <= (getenv("BENCH_SINGLE") ? atoi(getenv("BENCH_SINGLE")) : 384);
    Args a;
    a.S = m.S;
    a.group = std::min(group, rows);
    a.x = tensor_map(m.x, m.S, HIDDEN, TM);
    a.gate = tensor_map(m.gate, INTER, HIDDEN, BN);
    a.up = tensor_map(m.up, INTER, HIDDEN, BN);
    a.down = tensor_map(m.down, HIDDEN, INTER, BN);
    a.h = tensor_map(m.h, m.S, INTER, TM);
    a.hbox = tensor_map(m.h, m.S, INTER, 64);
    a.ybox = tensor_map(m.y, m.S, HIDDEN, 64);
    // K-split scratch, indexed by global unit; only allocated when splitting.
    const size_t slots = (size_t)(t1 * ks1 + t2 * ks2) * 2 + 8;
    CUDA_CHECK(cudaMalloc(&a.partial, ks1 * ks2 > 1 ? slots * 3 * WG * 128 * 128 * 4 : 4));
    CUDA_CHECK(cudaMalloc(&a.ready, slots * WG * 4));
    CUDA_CHECK(cudaMemset(a.ready, 0, slots * WG * 4));
    CUDA_CHECK(cudaMalloc(&a.rows_done, rows * 4));
    CUDA_CHECK(cudaMemset(a.rows_done, 0, rows * 4));
    CUDA_CHECK(cudaMalloc(&a.diag, 132 * 64));
    a.rows_target = 0;
    auto launch = [&](auto k, int units) {
        k<<<std::min(132, units), THREADS, SMEM>>>(a);
    };
    auto dispatch = [&](auto diag) {
        constexpr bool D = decltype(diag)::value;
        a.rows_target += INTER / BN * WG;
        if (single) {
            launch(ks1 == 1 ? (ks2 == 1 ? mlp_kernel<1, 1, BOTH, D> : ks2 == 2 ? mlp_kernel<1, 2, BOTH, D> : mlp_kernel<1, 4, BOTH, D>)
                            : (ks2 == 1 ? mlp_kernel<2, 1, BOTH, D> : ks2 == 2 ? mlp_kernel<2, 2, BOTH, D> : mlp_kernel<2, 4, BOTH, D>),
                   t1 * ks1 + t2 * ks2);
        } else {
            launch(ks1 == 1 ? mlp_kernel<1, 1, ONLY_GATE_UP, D> : mlp_kernel<2, 1, ONLY_GATE_UP, D>, t1 * ks1);
            launch(ks2 == 1 ? mlp_kernel<1, 1, ONLY_DOWN, D> : ks2 == 2 ? mlp_kernel<1, 2, ONLY_DOWN, D> : mlp_kernel<1, 4, ONLY_DOWN, D>, t2 * ks2);
        }
    };
    configure<false>();
    configure<true>();
    report(name, m, [&] { dispatch(std::false_type{}); }, ref);
    CUDA_CHECK(cudaGetLastError());
    if (single && !getenv("BENCH_ONCE")) {
        // Instrumented call in the middle of sustained load, so clocks are the throttled ones.
        const int warm = std::max(20, (int)(400000 / (m.S * 0.46)));
        for (int i = 0; i < warm; ++i) dispatch(std::false_type{});
        dispatch(std::true_type{});
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<unsigned long long> q(std::min(132, t1 * ks1 + t2 * ks2) * 8);
        const int blocks = q.size() / 8;
        cudaMemcpy(q.data(), a.diag, q.size() * 8, cudaMemcpyDeviceToHost);
        double t0 = 1e30, t1e = 0, clk = 0, p1 = 0, w1 = 0, e1 = 0, w2 = 0, e2 = 0, mhz = 0, mx = 0;
        for (int i = 0; i < blocks; ++i) {
            auto *r = &q[i * 8];
            t0 = std::min(t0, (double)r[0]); t1e = std::max(t1e, (double)r[1]); mx = std::max(mx, (double)r[2]);
            mhz += 1e3 * r[2] / (r[1] - r[0]) / blocks;
            clk += (double)r[2] / blocks; p1 += (double)r[3] / blocks;
            w1 += (double)r[4] / blocks; e1 += (double)r[5] / blocks; w2 += (double)r[6] / blocks; e2 += (double)r[7] / blocks;
        }
        const double ideal = m.flops() / 132 / 4096;
        printf("    group %d split %d/%d, %d SMs: first start to last end %.1f us at %.0f MHz | clk avg %.0f max %.0f, ideal %.0f (%.1f%% / %.1f%%)\n"
               "    gate+up %.0f clk (ideal %.0f): load wait %.1f%% epilogue %.1f%% | down %.0f clk (ideal %.0f): load wait %.1f%% epilogue %.1f%%\n",
               a.group, ks1, ks2, blocks, (t1e - t0) * 1e-3, mhz, clk, mx, ideal, 100 * ideal / clk, 100 * ideal / mx, p1, ideal * 2 / 3,
               100 * w1 / p1, 100 * e1 / p1, clk - p1, ideal / 3, 100 * w2 / (clk - p1), 100 * e2 / (clk - p1));
    }
    cudaFree(a.diag); cudaFree(a.partial); cudaFree(a.ready); cudaFree(a.rows_done);
}

int main(int argc, char **argv) {
    const char *g = getenv("BENCH_GROUPS");                    // e.g. "16,8,4"
    for (int S : seq_lens(argc, argv, {256, 512, 1024, 2048, 4096})) {
        Mlp m = make_mlp(S);
        auto ref = fp32_reference(m);
        for (const char *p = g ? g : "16"; p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) bench("v6", atoi(p), m, ref);
        free_mlp(m);
    }
}
