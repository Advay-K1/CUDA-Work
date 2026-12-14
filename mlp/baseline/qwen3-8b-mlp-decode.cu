/*
Qwen3-8B MLP decode baselines: y = down( silu(gate(x)) * up(x) ), bf16, x = [B, 4096] with one token per sequence.

naive  : one warp per weight row on ordinary FP32 cores, no shared memory, 3 launches + SiLU
cublas : cublasGemmEx bf16 x3 + one SiLU*mul kernel. This is what PyTorch runs. THE baseline to beat.
gemv   : B=1 only, cublasTSTgemvStridedBatched instead of cublasGemmEx
*/
#include "../common/decode.h"

// C[B,N] = A[B,K] * W[N,K]^T. Each warp computes one output element.
__global__ void naive_gemv(int B, int N, int K, const __nv_bfloat16 *A, const __nv_bfloat16 *W, __nv_bfloat16 *C) {
    const int lane = threadIdx.x % 32, warps = blockDim.x / 32;
    for (int i = blockIdx.x * warps + threadIdx.x / 32; i < B * N; i += gridDim.x * warps) {
        const int b = i / N, n = i % N;
        float s = 0;
        for (int k = lane; k < K; k += 32) s += __bfloat162float(A[(size_t)b * K + k]) * __bfloat162float(W[(size_t)n * K + k]);
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        if (lane == 0) C[i] = __float2bfloat16(s);
    }
}
__global__ void silu_mul(const __nv_bfloat16 *g, __nv_bfloat16 *u, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = __bfloat162float(g[i]);
        u[i] = __float2bfloat16(__bfloat162float(u[i]) * __bfloat162float(__float2bfloat16(v / (1.f + expf(-v)))));
    }
}

int main(int argc, char **argv) {
    cublasHandle_t c;
    cublasCreate(&c);
    DecodeBench d;
    for (int B : seq_lens(argc, argv, {1, 2, 4, 8, 16, 32, 64, 128})) {
        d.set_batch(B);
        const int nh = B * INTER, sb = std::min(132 * 4, (nh + 255) / 256);
        __nv_bfloat16 *g;
        CUDA_CHECK(cudaMalloc(&g, (size_t)nh * 2));
        const float one = 1, zero = 0;
        auto ok = [](cublasStatus_t s) { if (s) { fprintf(stderr, "cublas error %d\n", s); exit(1); } };
        auto mlp = [&](auto mul) {
            return [&, mul](int l) {
                const Mlp &m = d.m[l];
                mul(m.gate, m.x, g, INTER, HIDDEN);
                mul(m.up, m.x, m.h, INTER, HIDDEN);
                silu_mul<<<sb, 256>>>(g, m.h, nh);
                mul(m.down, m.h, m.y, HIDDEN, INTER);
            };
        };
        if (B == 1 || getenv("BENCH_NAIVE"))
            d.report("baseline/naive", mlp([&](auto *W, auto *in, auto *out, int n, int k) {
                naive_gemv<<<132 * 8, 256>>>(B, n, k, in, W, out); }));
        d.report("baseline/cublas", mlp([&](auto *W, auto *in, auto *out, int n, int k) {
            ok(cublasGemmEx(c, CUBLAS_OP_T, CUBLAS_OP_N, n, B, k, &one, W, CUDA_R_16BF, k, in, CUDA_R_16BF, k,
                            &zero, out, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }));
        if (B == 1)
            d.report("baseline/cublas-gemv", mlp([&](auto *W, auto *in, auto *out, int n, int k) {
                ok(cublasTSTgemvStridedBatched(c, CUBLAS_OP_T, k, n, &one, W, k, 0, in, 1, 0, &zero, out, 1, 0, 1)); }));
        cudaFree(g);
    }
}
