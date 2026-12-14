#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>

template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemmV6(int M, int N, int K, float alpha, const float *A,
                        const float *B, float beta, float *C) {
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];

    const int tid = threadIdx.x;
    const int threadRow = tid / (BN / TN);
    const int threadCol = tid % (BN / TN);

    const int innerRowA = tid / (BK / 4), innerColA = tid % (BK / 4);
    const int innerRowB = tid / (BN / 4), innerColB = tid % (BN / 4);

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    A += blockRow * K;
    B += blockCol;
    C += blockRow * N + blockCol;

    float res[TM][TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for (int kBase = 0; kBase < K; kBase += BK) {
        float4 a = reinterpret_cast<const float4 *>(&A[innerRowA * K + innerColA * 4])[0];
        As[innerColA * 4 + 0][innerRowA] = a.x;
        As[innerColA * 4 + 1][innerRowA] = a.y;
        As[innerColA * 4 + 2][innerRowA] = a.z;
        As[innerColA * 4 + 3][innerRowA] = a.w;

        reinterpret_cast<float4 *>(&Bs[innerRowB][innerColB * 4])[0] =
            reinterpret_cast<const float4 *>(&B[innerRowB * N + innerColB * 4])[0];

        __syncthreads();

        A += BK;
        B += BK * N;

        for (int k = 0; k < BK; ++k) {
            for (int i = 0; i < TM; ++i) regM[i] = As[k][threadRow * TM + i];
            for (int j = 0; j < TN; ++j) regN[j] = Bs[k][threadCol * TN + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    res[i][j] += regM[i] * regN[j];
        }

        __syncthreads();
    }

    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; j += 4) {
            float4 *cPtr = reinterpret_cast<float4 *>(&C[(threadRow * TM + i) * N + threadCol * TN + j]);
            float4 c = cPtr[0];
            c.x = alpha * res[i][j + 0] + beta * c.x;
            c.y = alpha * res[i][j + 1] + beta * c.y;
            c.z = alpha * res[i][j + 2] + beta * c.z;
            c.w = alpha * res[i][j + 3] + beta * c.w;
            cPtr[0] = c;
        }
    }
}

int main() {
    int M = 4096, N = 4096, K = 4096;
    float alpha = 1.0f, beta = 0.0f;
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;

    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N, 0.0f);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (auto &x : h_A) x = dist(gen);
    for (auto &x : h_B) x = dist(gen);

    float *d_A, *d_B, *d_C;
    size_t sizeA = (size_t)M * K * sizeof(float);
    size_t sizeB = (size_t)K * N * sizeof(float);
    size_t sizeC = (size_t)M * N * sizeof(float);
    cudaMalloc(&d_A, sizeA); cudaMalloc(&d_B, sizeB); cudaMalloc(&d_C, sizeC);
    cudaMemcpy(d_A, h_A.data(), sizeA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), sizeB, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C.data(), sizeC, cudaMemcpyHostToDevice);

    dim3 gridDim(N / BN, M / BM);
    dim3 blockDim((BM * BN) / (TM * TN));

    sgemmV6<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(M, N, K, alpha, d_A, d_B, beta, d_C);

    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        return 1;
    }

    cudaMemcpy(h_C.data(), d_C, sizeC, cudaMemcpyDeviceToHost);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}