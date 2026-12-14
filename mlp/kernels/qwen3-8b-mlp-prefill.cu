/*
Qwen3-8B MLP prefill on H200: y = down( silu(gate(x)) * up(x) ), bf16 in/out, FP32 accumulate.

v1: two launches of one persistent WGMMA kernel.
  - Tiles of both operands stream through a shared-memory ring with TMA. There is no producer warp: the last
    warp to finish with a ring slot (shared-memory atomic) issues that slot's next load. This frees enough
    registers for three 64x256 FP32 accumulators (3 x 128 threads x 168 regs), i.e. a 192x256 tile, which
    needs 22% less L2 bandwidth per FLOP than the usual 128x256.
  - WG warpgroups each own 64 x 256 of the (64*WG) x 256 output tile.
  - gate and up tiles for the same outputs run back to back on one SM: gate leaves silu(g) in h,
    up's epilogue reads it back (an L2 hit), multiplies and overwrites it. No extra buffer, no extra pass.
  - Tiles are ordered token-rows-first, so all SMs working on one weight tile share its single HBM read.
*/
#include "../common/harness.h"
#include "../common/ptx.h"
#include <dlfcn.h>

constexpr int TN = 256, BK = 64;                  // output tile width, K per stage
constexpr int CHUNK = 64 * 64 * 2;                // one 64x64 bf16 epilogue box (8 KB)

struct Args {
    CUtensorMap x, gate, up, down, h, hbox, ybox; // hbox/ybox: 64x64 boxes used by the epilogue
    int S;
};
enum Op { GATE, UP, DOWN };

template <int WG, int STAGES>
struct Cfg {
    static constexpr int TM = WG * 64;
    static constexpr int A_BYTES = TM * BK * 2, B_BYTES = TN * BK * 2;
    static constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    static constexpr int EPI_OFF = STAGES * STAGE_BYTES;       // 2 chunks per warpgroup
    static constexpr int BAR_OFF = EPI_OFF + WG * 2 * CHUNK;
    static constexpr int SMEM = BAR_OFF + (STAGES + 2 * WG) * 8 + STAGES * 4;
    static constexpr int THREADS = WG * 128;
    static constexpr int REGS = WG == 3 ? 168 : 240;
};

__device__ __forceinline__ void wg_sync(int id) { asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory"); }

template <int WG, int STAGES, bool PHASE_DOWN>
__global__ __maxnreg__((Cfg<WG, STAGES>::REGS)) void mlp_kernel(const __grid_constant__ Args args) {
    using C = Cfg<WG, STAGES>;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t *full = (uint64_t *)(sm + C::BAR_OFF), *epi_full = full + STAGES;
    int *done = (int *)(epi_full + 2 * WG);                    // warps finished with each ring slot

    constexpr int COLS = (PHASE_DOWN ? HIDDEN : INTER) / TN;
    constexpr int NK = (PHASE_DOWN ? INTER : HIDDEN) / BK;
    constexpr int OPS = PHASE_DOWN ? 1 : 2;
    const int rows = (args.S + C::TM - 1) / C::TM;
    const int tiles = rows * COLS;

    // Issue the loads of ring iteration `i` (tile, op and k all follow from it).
    auto issue = [&](int i) {
        const int t = blockIdx.x + i / (NK * OPS) * gridDim.x;
        if (t >= tiles) return;
        const int k = i % NK, op = i / NK % OPS, s = i % STAGES;
        uint8_t *p = sm + s * C::STAGE_BYTES;
        const CUtensorMap *mb = PHASE_DOWN ? &args.down : op == 0 ? &args.gate : &args.up;
        mbar_arrive_expect_tx(full + s, C::STAGE_BYTES);
        tma_load_2d(p, mb, full + s, k * BK, t / rows * TN);
        tma_load_2d(p + C::B_BYTES, PHASE_DOWN ? &args.h : &args.x, full + s, k * BK, t % rows * C::TM);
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
        for (int i = 0; i < 2 * WG; ++i) mbar_init(epi_full + i, 1);
        mbar_init_fence();
        for (int i = 0; i < STAGES; ++i) issue(i);
    }
    __syncthreads();

    const int wg = tid / 128, wtid = tid % 128, lane = tid % 32, warp = wtid / 32;
    const bool leader = wtid == 0;
    uint8_t *epi = sm + C::EPI_OFF + wg * 2 * CHUNK;
    epi_full += wg * 2;
    int it = 0, epi_it = 0;
    float d[128];
    for (int i = 0; i < 128; ++i) d[i] = 0;

    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        const int row = t % rows * C::TM + wg * 64, col = t / rows * TN;
        for (int op = 0; op < OPS; ++op) {
            for (int k = 0; k < NK; ++k, ++it) {
                const int s = it % STAGES;
                mbar_wait(full + s, (it / STAGES) & 1);
                const uint64_t db = wgmma_desc(sm + s * C::STAGE_BYTES);
                const uint64_t da = wgmma_desc(sm + s * C::STAGE_BYTES + C::B_BYTES + wg * 64 * BK * 2);
                wgmma_fence();
                wgmma_m64n256k16(d, da, db, k != 0);
                wgmma_m64n256k16(d, da + 2, db + 2, 1);
                wgmma_m64n256k16(d, da + 4, db + 4, 1);
                wgmma_m64n256k16(d, da + 6, db + 6, 1);
                wgmma_commit();
                if (k) {
                    wgmma_wait<1>();                           // this warp is done with the previous slot
                    if (lane == 0) release(it - 1);
                }
            }
            wgmma_wait<0>();
            if (lane == 0) release(it - 1);

            // Epilogue: four 64x64 boxes through a two-entry ring.
            const bool mul = !PHASE_DOWN && op == 1;
            if (mul && leader) {
                tma_store_wait();  // gate's silu(g) is now visible
                for (int c = 0; c < 2; ++c) {
                    mbar_arrive_expect_tx(epi_full + c, CHUNK);
                    tma_load_2d(epi + c * CHUNK, &args.hbox, epi_full + c, col + c * 64, row);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t *buf = epi + (c & 1) * CHUNK;
                if (mul) mbar_wait(epi_full + (c & 1), (epi_it + c / 2) & 1);
                else if (leader) tma_store_wait_read();      // ring slot free again
                if (!mul) wg_sync(wg + 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {                // 8 columns per i
#pragma unroll
                    for (int half = 0; half < 2; ++half) {   // rows r and r + 8
                        const int r = warp * 16 + lane / 4 + half * 8;
                        const int off = r * 128 + ((i ^ (r & 7)) * 16) + (lane & 3) * 4;
                        bf16 *q = (bf16 *)(buf + off);
                        float v0 = d[(c * 8 + i) * 4 + half * 2], v1 = d[(c * 8 + i) * 4 + half * 2 + 1];
                        if (!PHASE_DOWN && op == 0) {
                            v0 = v0 / (1.f + expf(-v0));
                            v1 = v1 / (1.f + expf(-v1));
                        } else if (mul) {
                            const __nv_bfloat162 g = *(__nv_bfloat162 *)q;
                            v0 *= __low2float(g);
                            v1 *= __high2float(g);
                        }
                        *(__nv_bfloat162 *)q = __floats2bfloat162_rn(v0, v1);
                    }
                }
                fence_async_smem();
                wg_sync(wg + 1);
                if (leader) {
                    tma_store_2d(PHASE_DOWN ? &args.ybox : &args.hbox, buf, col + c * 64, row);
                    tma_store_commit();
                    if (mul && c < 2) {
                        tma_store_wait_read();
                        mbar_arrive_expect_tx(epi_full + c, CHUNK);
                        tma_load_2d(buf, &args.hbox, epi_full + c, col + (c + 2) * 64, row);
                    }
                }
            }
            if (mul) epi_it += 2;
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
void bench(const char *name, const Mlp &m, const std::vector<float> &ref) {
    using C = Cfg<WG, STAGES>;
    Args a;
    a.S = m.S;
    a.x = tensor_map(m.x, m.S, HIDDEN, C::TM);
    a.gate = tensor_map(m.gate, INTER, HIDDEN, TN);
    a.up = tensor_map(m.up, INTER, HIDDEN, TN);
    a.down = tensor_map(m.down, HIDDEN, INTER, TN);
    a.h = tensor_map(m.h, m.S, INTER, C::TM);
    a.hbox = tensor_map(m.h, m.S, INTER, 64);
    a.ybox = tensor_map(m.y, m.S, HIDDEN, 64);
    auto k1 = mlp_kernel<WG, STAGES, false>;
    auto k2 = mlp_kernel<WG, STAGES, true>;
    CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    const int rows = (m.S + C::TM - 1) / C::TM;
    const int g1 = std::min(132, rows * INTER / TN), g2 = std::min(132, rows * HIDDEN / TN);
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
        bench<2, 4>("v1 128x256 4-stage", m, ref);
        bench<3, 3>("v1 192x256 3-stage", m, ref);
        free_mlp(m);
    }
}
