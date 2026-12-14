/*
Qwen3-8B MLP prefill baselines: y = down( silu(gate(x)) * up(x) ), bf16.

naive  : shared-memory tiled GEMM on ordinary FP32 cores (matmul5 style), 3 launches + SiLU
cublas : cublasGemmEx bf16 x3 + one SiLU*mul kernel. This is what PyTorch runs (slightly better:
         PyTorch uses separate SiLU and multiply kernels). THE baseline to beat.
*/
#include "../common/harness.h"

template <int BM, int BN, int BK, int TM, int TN>
__global__ void naive_gemm(int M, int N, int K, const __nv_bfloat16 *A, const __nv_bfloat16 *W, __nv_bfloat16 *C) {
    __shared__ float As[BM][BK], Ws[BN][BK];          // C[M,N] = A[M,K] * W[N,K]^T
    const int tid = threadIdx.x, row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int tr = tid / (BN / TN) * TM, tc = tid % (BN / TN) * TN;
    float acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK; i += blockDim.x) {
            int r = row0 + i / BK;
            As[i / BK][i % BK] = r < M ? __bfloat162float(A[(size_t)r * K + k0 + i % BK]) : 0.f;
        }
        for (int i = tid; i < BN * BK; i += blockDim.x)
            Ws[i / BK][i % BK] = __bfloat162float(W[(size_t)(col0 + i / BK) * K + k0 + i % BK]);
        __syncthreads();
        for (int k = 0; k < BK; ++k)
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j) acc[i][j] += As[tr + i][k] * Ws[tc + j][k];
        __syncthreads();
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            if (row0 + tr + i < M) C[(size_t)(row0 + tr + i) * N + col0 + tc + j] = __float2bfloat16(acc[i][j]);
}
__global__ void silu_mul(const __nv_bfloat16 *g, __nv_bfloat16 *u, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = __bfloat162float(g[i]);
        u[i] = __float2bfloat16(__bfloat162float(u[i]) * __bfloat162float(__float2bfloat16(v / (1.f + expf(-v)))));
    }
}

int main(int argc, char **argv) {
    cublasHandle_t c;
    cublasCreate(&c);
    for (int S : seq_lens(argc, argv, {512, 2048, 4096})) {
        Mlp m = make_mlp(S);
        auto ref = fp32_reference(m);
        __nv_bfloat16 *g;
        size_t nh = (size_t)S * INTER;
        CUDA_CHECK(cudaMalloc(&g, nh * 2));
        auto naive = [&] {
            dim3 b(256), gi(INTER / 128, (S + 127) / 128), gh(HIDDEN / 128, (S + 127) / 128);
            naive_gemm<128, 128, 16, 8, 8><<<gi, b>>>(S, INTER, HIDDEN, m.x, m.gate, g);
            naive_gemm<128, 128, 16, 8, 8><<<gi, b>>>(S, INTER, HIDDEN, m.x, m.up, m.h);
            silu_mul<<<132 * 8, 256>>>(g, m.h, nh);
            naive_gemm<128, 128, 16, 8, 8><<<gh, b>>>(S, HIDDEN, INTER, m.h, m.down, m.y);
        };
        auto gemm = [&](__nv_bfloat16 *W, __nv_bfloat16 *in, __nv_bfloat16 *out, int n, int k) {
            float one = 1, zero = 0;
            auto s = cublasGemmEx(c, CUBLAS_OP_T, CUBLAS_OP_N, n, S, k, &one, W, CUDA_R_16BF, k, in, CUDA_R_16BF, k,
                                  &zero, out, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s) { fprintf(stderr, "cublas error %d\n", s); exit(1); }
        };
        auto cublas = [&] {
            gemm(m.gate, m.x, g, INTER, HIDDEN);
            gemm(m.up, m.x, m.h, INTER, HIDDEN);
            silu_mul<<<132 * 8, 256>>>(g, m.h, nh);
            gemm(m.down, m.h, m.y, HIDDEN, INTER);
        };
        if (getenv("BENCH_NAIVE")) report("baseline/naive", m, naive, ref);
        report("baseline/cublas", m, cublas, ref);
        cudaFree(g);
        free_mlp(m);
    }
}
