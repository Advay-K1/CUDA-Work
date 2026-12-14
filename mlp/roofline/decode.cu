/*
Decode is bounded by how fast 302 MB of weights can leave HBM. What read pattern gets the most bandwidth?
Every pattern reads the same 1.2 GB (4 layers) exactly once per launch; nothing is computed.
  seq     : TMA tensor boxes, neighbouring SMs read neighbouring columns
  rows    : each SM owns a band of rows and walks along K, all SMs in lockstep (the natural GEMV order)
  stagger : same bands, each SM starts at a different K
  linear  : TMA 1D copies of contiguous memory (what a repacked weight layout could reach)
Also: the cost of a launch, since a decode step is many ~70 us kernels.
*/
#include "../common/harness.h"
#include "../common/ptx.h"

enum Pattern { SEQ, ROWS, STAGGER, LINEAR };
constexpr int BAND = 192, BOX = BAND * 128;               // 24 KB: 192 rows x 64 bf16

__global__ __launch_bounds__(32, 1) void weight_read(const __grid_constant__ CUtensorMap map, const uint8_t *base, int rows, Pattern p, int slots) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t *bar = (uint64_t *)(sm + slots * BOX);
    if (threadIdx.x) return;
    for (int i = 0; i < slots; ++i) mbar_init(bar + i, 1);
    mbar_init_fence();
    const int G = gridDim.x, b = blockIdx.x, bands = rows / BAND, total = bands * 64;
    int it = 0;
    auto turn = [&] {                                      // wait until this ring slot is free
        const int s = it % slots, r = it / slots;
        if (r) mbar_wait(bar + s, (r - 1) & 1);
        return s;
    };
    for (int i = 0;; ++i) {
        int band, k;
        if (p == SEQ || p == LINEAR) {
            const int box = i * G + b;
            if (box >= total) break;
            band = box / 64; k = box % 64;
        } else {
            band = b + i / 64 * G;
            if (band >= bands) break;
            k = (i + (p == STAGGER ? b * 37 : 0)) % 64;
        }
        const int s = turn();
        mbar_arrive_expect_tx(bar + s, BOX);
        if (p == LINEAR)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(smem_addr(sm + s * BOX)), "l"(base + (size_t)(band * 64 + k) * BOX), "r"(BOX), "r"(smem_addr(bar + s)) : "memory");
        else
            tma_load_2d(sm + s * BOX, &map, bar + s, k * 64, band * BAND);
        ++it;
    }
    for (int i = 0; i < slots; ++i, ++it) turn();
}
__global__ void empty() {}

int main() {
    auto enc = (decltype(&cuTensorMapEncodeTiled))dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled");
    const int rows = 3 * INTER * 4;                        // 4 layers of gate + up + down, as 4096-wide rows
    const double bytes = rows * 8192.0;
    uint8_t *buf;
    CUDA_CHECK(cudaMalloc(&buf, (size_t)rows * 8192));
    CUDA_CHECK(cudaMemset(buf, 0, (size_t)rows * 8192));
    CUtensorMap map;
    cuuint64_t dim[2] = {4096, (cuuint64_t)rows}, str[1] = {8192};
    cuuint32_t box[2] = {64, BAND}, es[2] = {1, 1};
    if (enc(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, buf, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) return 1;
    auto go = [&](const char *name, Pattern p, int sms, int slots) {
        const size_t sm = slots * (BOX + 8);
        CUDA_CHECK(cudaFuncSetAttribute(weight_read, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        const Sustained t = time_sustained([&] { weight_read<<<sms, 32, sm>>>(map, buf, rows, p, slots); }, 0.5);
        CUDA_CHECK(cudaGetLastError());
        printf("%-8s %3d SMs, %3d KB in flight per SM : %5.2f TB/s -> %5.1f us per layer | %4.0f MHz %3.0f W\n", name, sms,
               slots * BOX / 1024, bytes / t.us * 1e-6, t.us / 4, t.mhz, t.watts);
        fflush(stdout);
    };
    go("seq", SEQ, 132, 8);
    go("seq", SEQ, 128, 8);
    go("seq", SEQ, 128, 4);
    go("seq", SEQ, 128, 2);
    go("rows", ROWS, 128, 8);
    go("rows", ROWS, 128, 4);
    go("stagger", STAGGER, 128, 8);
    go("stagger", STAGGER, 128, 4);
    go("linear", LINEAR, 128, 8);
    go("linear", LINEAR, 132, 8);
    const Sustained e = time_sustained([&] { empty<<<1, 32>>>(); }, 0.1);
    printf("empty launch, back to back : %.2f us\n", e.us);
}
