#include <iostream>
#include <vector>
#include <random>
#include <cuda_runtime.h>

template <int BM, int BN, int BK, int TM>
__global__ void sgemmV4(int M, int N, int K, float alpha, const float *A,
                        const float *B, float beta, float *C) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.x;
    const int threadCol = tid % BN;
    const int threadRow = tid / BN;

    const int innerRowA = tid / BK, innerColA = tid % BK;
    const int innerRowB = tid / BN, innerColB = tid % BN;

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    float res[TM] = {0.0f};

    for (int kBase = 0; kBase < K; kBase += BK) {
        int aRow = blockRow + innerRowA, aCol = kBase + innerColA;
        As[innerRowA][innerColA] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;

        int bRow = kBase + innerRowB, bCol = blockCol + innerColB;
        Bs[innerRowB][innerColB] = (bRow < K && bCol < N) ? B[bRow * N + bCol] : 0.0f;

        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            float b = Bs[k][threadCol];
            for (int r = 0; r < TM; ++r) {
                res[r] += As[threadRow * TM + r][k] * b;
            }
        }

        __syncthreads();
    }

    const int col = blockCol + threadCol;
    for (int r = 0; r < TM; ++r) {
        int row = blockRow + threadRow * TM + r;
        if (row < M && col < N) {
            C[row * N + col] = alpha * res[r] + beta * C[row * N + col];
        }
    }
}

int main() {
    int M = 4096, N = 4096, K = 4096;
    float alpha = 1.0f, beta = 0.0f;
    constexpr int BM = 64, BN = 64, BK = 8, TM = 8;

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

    dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 blockDim((BM * BN) / TM);

    sgemmV4<BM, BN, BK, TM><<<gridDim, blockDim>>>(M, N, K, alpha, d_A, d_B, beta, d_C);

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