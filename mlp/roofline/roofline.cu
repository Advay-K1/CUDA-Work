/*
Measured ceilings on one H200 for the bf16 MLP:
  wgmma : tensor-core throughput with operands already in shared memory (no loads at all)
  hbm   : TMA read bandwidth over a buffer much larger than L2
  l2    : TMA read bandwidth over a buffer that fits in L2
*/
#include "../common/harness.h"
#include "../common/ptx.h"
#include <dlfcn.h>

template <int WG, int NN>  // WG warpgroups, each computing 64 x NN x 64 repeatedly
__global__ __launch_bounds__(WG * 128, 1) void peak_wgmma(const bf16 *src, int iters, float *sink, uint64_t *clk) {
    extern __shared__ __align__(1024) uint8_t sm[];
    bf16 *buf = (bf16 *)sm;  // WG A tiles (64x64) then one B tile (NN x 64)
    const int nb = (WG * 64 + NN) * 64, wg = threadIdx.x / 128;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) buf[i] = src[i];
    __syncthreads();
    fence_async_smem();
    uint64_t t0 = clock64(), g0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
    float d[NN / 2];
    for (int i = 0; i < NN / 2; ++i) d[i] = 0;
    uint64_t a = wgmma_desc(buf + wg * 64 * 64), b = wgmma_desc(buf + WG * 64 * 64);
    for (int it = 0; it < iters; ++it) {
        wgmma_fence();
        for (int k = 0; k < 4; ++k) {
            if constexpr (NN == 256) wgmma_m64n256k16(d, a + k * 2, b + k * 2, 1);
            else wgmma_m64n128k16(d, a + k * 2, b + k * 2, 1);
        }
        wgmma_commit();
        wgmma_wait<1>();
    }
    wgmma_wait<0>();
    float s = 0;
    for (int i = 0; i < NN / 2; ++i) s += d[i];
    if (s == 1.2345f) *sink = s;
    uint64_t g1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    if (threadIdx.x == 0 && blockIdx.x == 0) { clk[0] = clock64() - t0; clk[1] = g1 - g0; }
}

// Each SM streams 32 KB TMA boxes (256 rows x 64 bf16) with 6 in flight.
__global__ __launch_bounds__(32, 1) void tma_read(const __grid_constant__ CUtensorMap map, int rows, int iters) {
    extern __shared__ __align__(1024) uint8_t sm[];
    constexpr int ST = 6, BYTES = 32768;
    uint64_t *bar = (uint64_t *)(sm + ST * BYTES);
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) mbar_init(bar + i, 1);
        mbar_init_fence();
        const int nr = rows / 256, total = nr * 64;  // 64 column boxes per row box (4096 wide)
        for (int it = 0; it < iters + ST; ++it) {
            int s = it % ST, round = it / ST;
            if (round) mbar_wait(bar + s, (round - 1) & 1);
            if (it < iters) {
                int box = (int)(((long long)it * gridDim.x + blockIdx.x) % total);
                mbar_arrive_expect_tx(bar + s, BYTES);
                tma_load_2d(sm + s * BYTES, &map, bar + s, box % 64 * 64, box / 64 * 256);
            }
        }
    }
}

int main() {
    auto enc = (decltype(&cuTensorMapEncodeTiled))dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled");
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int drv; cudaDriverGetVersion(&drv);
    printf("%s | %d SMs | L2 %.1f MB | smem %zu | driver CUDA %d\n", p.name, p.multiProcessorCount, p.l2CacheSize / 1e6,
           (size_t)p.sharedMemPerBlockOptin, drv);
    const int SMS = p.multiProcessorCount;
    Mlp m = make_mlp(256);
    float *sink; uint64_t *clk;
    cudaMalloc(&sink, 4); cudaMalloc(&clk, 16);
    auto peak = [&](auto kernel, int wg, int nn) {
        size_t sm = (wg * 64 + nn) * 128;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
        const int iters = 4000;
        const Sustained t = time_sustained([&] { kernel<<<SMS, wg * 128, sm>>>(m.gate, iters, sink, clk); });
        const double us = t.us;
        uint64_t c[2];
        cudaMemcpy(c, clk, 16, cudaMemcpyDeviceToHost);
        double fl = 2.0 * SMS * wg * 64 * nn * 64 * iters, mhz = 1e3 * c[0] / c[1];
        printf("wgmma %d x m64n%d : %7.1f TFLOP/s at %.0f MHz = %.1f%% of 4096 FLOP/clk/SM, %.0f W, %.2f pJ/FLOP\n", wg, nn, fl / us * 1e-6, mhz,
               100 * fl / (c[0] * 4096.0 * SMS), t.watts, t.joules / fl * 1e12);
    };
    peak(peak_wgmma<1, 256>, 1, 256);
    peak(peak_wgmma<2, 256>, 2, 256);
    peak(peak_wgmma<3, 256>, 3, 256);
    peak(peak_wgmma<2, 128>, 2, 128);
    peak(peak_wgmma<3, 128>, 3, 128);

    size_t sm = 6 * 32768 + 64;
    CUDA_CHECK(cudaFuncSetAttribute(tma_read, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    for (int rows : {2048, 4096, 1 << 20}) {  // 16 MB, 32 MB (L2) and 8 GB (HBM)
        bf16 *buf;
        CUDA_CHECK(cudaMalloc(&buf, (size_t)rows * 8192));
        CUDA_CHECK(cudaMemset(buf, 0, (size_t)rows * 8192));
        CUtensorMap map;
        cuuint64_t dim[2] = {4096, (cuuint64_t)rows}, str[1] = {8192};
        cuuint32_t box[2] = {64, 256}, es[2] = {1, 1};
        if (enc(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void *)buf, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)) exit(1);
        int iters = 1900;
        const Sustained t = time_sustained([&] { tma_read<<<SMS, 32, sm>>>(map, rows, iters); });
        const double us = t.us;
        printf("tma read %7.0f MB : %6.2f TB/s at %.0f MHz, %.0f W\n", rows * 8192e-6, (double)SMS * iters * 32768 / us * 1e-6, t.mhz, t.watts);
        cudaFree(buf);
    }
}
