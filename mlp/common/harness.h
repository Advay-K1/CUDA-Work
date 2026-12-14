// Shared host code: real Qwen3-8B layer weights, inputs, FP32 reference, timing, accuracy.
#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <glob.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

constexpr int HIDDEN = 4096;   // Qwen3-8B hidden_size
constexpr int INTER = 12288;   // Qwen3-8B intermediate_size
constexpr double PEAK_FLOP_PER_CLK = 4096.0 * 132;  // H200 SXM dense bf16

#define CUDA_CHECK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); exit(1); } } while (0)

struct Mlp {                  // y = down( silu(x gate^T) * (x up^T) ), all row-major bf16
    int S;                    // prefill tokens
    __nv_bfloat16 *x;         // [S, HIDDEN]
    __nv_bfloat16 *gate, *up; // [INTER, HIDDEN]
    __nv_bfloat16 *down;      // [HIDDEN, INTER]
    __nv_bfloat16 *h;         // [S, INTER] scratch
    __nv_bfloat16 *y;         // [S, HIDDEN]
    double flops() const { return 2.0 * S * HIDDEN * INTER * 3; }
};

inline std::string model_dir() {
    if (const char *p = getenv("QWEN3_DIR")) return p;
    std::string pat = std::string(getenv("HOME")) + "/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*";
    glob_t g;
    if (glob(pat.c_str(), 0, nullptr, &g) || !g.gl_pathc) { fprintf(stderr, "Qwen3-8B not found; set QWEN3_DIR\n"); exit(1); }
    std::string r = g.gl_pathv[0];
    globfree(&g);
    return r;
}

// Reads one bf16 tensor from whichever safetensors shard holds it.
inline std::vector<uint16_t> load_tensor(const std::string &name, size_t count) {
    for (int s = 1; s <= 5; ++s) {
        char f[64];
        snprintf(f, sizeof f, "/model-%05d-of-00005.safetensors", s);
        int fd = open((model_dir() + f).c_str(), O_RDONLY);
        if (fd < 0) { perror("open shard"); exit(1); }
        uint64_t hl;
        if (pread(fd, &hl, 8, 0) != 8) exit(1);
        std::string hdr(hl, 0);
        if (pread(fd, &hdr[0], hl, 8) != (ssize_t)hl) exit(1);
        size_t p = hdr.find("\"" + name + "\"");
        if (p != std::string::npos) {
            size_t q = hdr.find("\"data_offsets\":[", p);
            unsigned long long a, b;
            if (sscanf(hdr.c_str() + q + 16, "%llu,%llu", &a, &b) != 2 || b - a != count * 2) {
                fprintf(stderr, "unexpected size for %s\n", name.c_str()); exit(1);
            }
            std::vector<uint16_t> v(count);
            for (size_t off = 0; off < count * 2;) {
                ssize_t n = pread(fd, (char *)v.data() + off, count * 2 - off, 8 + hl + a + off);
                if (n <= 0) exit(1);
                off += n;
            }
            close(fd);
            return v;
        }
        close(fd);
    }
    fprintf(stderr, "tensor %s not found\n", name.c_str());
    exit(1);
}

inline __nv_bfloat16 *to_device(const std::vector<uint16_t> &v) {
    __nv_bfloat16 *p;
    CUDA_CHECK(cudaMalloc(&p, v.size() * 2));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
    return p;
}
inline float bf_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
inline uint16_t f_to_bf(float f) {  // round to nearest even
    uint32_t u; memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// Layer weights are real. x is Gaussian scaled by the layer's RMSNorm weight, which matches the
// per-channel scale the MLP sees (data matters: it sets tensor-core power, hence clocks).
inline Mlp make_mlp(int S, int layer = 0) {
    static std::vector<uint16_t> norm, g, u, d;
    if (norm.empty()) {
        std::string pre = "model.layers." + std::to_string(layer) + ".";
        norm = load_tensor(pre + "post_attention_layernorm.weight", HIDDEN);
        g = load_tensor(pre + "mlp.gate_proj.weight", (size_t)HIDDEN * INTER);
        u = load_tensor(pre + "mlp.up_proj.weight", (size_t)HIDDEN * INTER);
        d = load_tensor(pre + "mlp.down_proj.weight", (size_t)HIDDEN * INTER);
    }
    Mlp m{};
    m.S = S;
    std::vector<uint16_t> x((size_t)S * HIDDEN);
    std::mt19937 gen(42);
    std::normal_distribution<float> nd;
    for (size_t i = 0; i < x.size(); ++i) x[i] = f_to_bf(nd(gen) * bf_to_f(norm[i % HIDDEN]));
    m.x = to_device(x); m.gate = to_device(g); m.up = to_device(u); m.down = to_device(d);
    CUDA_CHECK(cudaMalloc(&m.h, (size_t)S * INTER * 2));
    CUDA_CHECK(cudaMalloc(&m.y, (size_t)S * HIDDEN * 2));
    return m;
}
inline void free_mlp(Mlp &m) { for (auto p : {m.x, m.gate, m.up, m.down, m.h, m.y}) cudaFree(p); }

// ------------------------------------------------------------ FP32 reference
__global__ void ref_widen(const __nv_bfloat16 *a, float *b, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __bfloat162float(a[i]);
}
__global__ void ref_silu_mul(const float *g, float *u, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        u[i] *= g[i] / (1.0f + expf(-g[i]));
}
inline std::vector<float> fp32_reference(const Mlp &m) {
    size_t nx = (size_t)m.S * HIDDEN, nw = (size_t)HIDDEN * INTER, nh = (size_t)m.S * INTER;
    float *x, *w, *g, *u, *y;
    cudaMalloc(&x, nx * 4); cudaMalloc(&w, nw * 4); cudaMalloc(&g, nh * 4); cudaMalloc(&u, nh * 4);
    CUDA_CHECK(cudaMalloc(&y, nx * 4));
    cublasHandle_t c; cublasCreate(&c);
    float one = 1, zero = 0;
    auto gemm = [&](const __nv_bfloat16 *W, const float *in, float *out, int n, int k) {
        ref_widen<<<1024, 256>>>(W, w, nw);
        if (cublasSgemm(c, CUBLAS_OP_T, CUBLAS_OP_N, n, m.S, k, &one, w, k, in, k, &zero, out, n)) exit(1);
    };
    ref_widen<<<1024, 256>>>(m.x, x, nx);
    gemm(m.gate, x, g, INTER, HIDDEN);
    gemm(m.up, x, u, INTER, HIDDEN);
    ref_silu_mul<<<1024, 256>>>(g, u, nh);
    gemm(m.down, u, y, HIDDEN, INTER);
    std::vector<float> r(nx);
    CUDA_CHECK(cudaMemcpy(r.data(), y, nx * 4, cudaMemcpyDeviceToHost));
    for (auto p : {x, w, g, u, y}) cudaFree(p);
    cublasDestroy(c);
    return r;
}
// Relative Frobenius error of m.y against the FP32 reference.
inline double rel_error(const Mlp &m, const std::vector<float> &ref) {
    std::vector<uint16_t> y(ref.size());
    CUDA_CHECK(cudaMemcpy(y.data(), m.y, y.size() * 2, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        double e = (double)bf_to_f(y[i]) - ref[i];
        num += e * e; den += (double)ref[i] * ref[i];
    }
    return std::sqrt(num / den);
}

// ------------------------------------------------------------------- timing
// NVML (loaded at run time): the H200 is power-capped on this workload, so joules matter as much as cycles.
struct Nvml {
    void *dev = nullptr;
    int (*clock)(void *, int, unsigned *) = nullptr;
    int (*energy)(void *, unsigned long long *) = nullptr;
    Nvml() {
        void *l = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!l) return;
        auto init = (int (*)())dlsym(l, "nvmlInit_v2");
        auto get = (int (*)(const char *, void **))dlsym(l, "nvmlDeviceGetHandleByPciBusId_v2");
        char bus[32];
        if (!init || !get || init() || cudaDeviceGetPCIBusId(bus, 32, 0) || get(bus, &dev)) { dev = nullptr; return; }
        clock = (decltype(clock))dlsym(l, "nvmlDeviceGetClockInfo");
        energy = (decltype(energy))dlsym(l, "nvmlDeviceGetTotalEnergyConsumption");
    }
    double mhz() { unsigned v = 0; return dev && !clock(dev, 1 /* SM */, &v) ? v : 0; }
    double joules() { unsigned long long v = 0; return dev && !energy(dev, &v) ? v * 1e-3 : 0; }
};
struct Sustained { double us, mhz, watts, joules; };   // joules per call

inline Sustained time_sustained(const std::function<void()> &fn, double seconds = 0.8) {
    static Nvml nv;
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (int i = 0; i < 3; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    double t0 = now();
    fn(); CUDA_CHECK(cudaDeviceSynchronize());
    const int iters = std::max(5, (int)(seconds / std::max(1e-6, now() - t0)));
    for (int i = 0; i < iters / 3; ++i) fn();          // reach steady clocks
    CUDA_CHECK(cudaDeviceSynchronize());
    double mhz = 0, e0 = nv.joules();
    int samples = 0;
    t0 = now();
    for (int i = 0; i < iters; ++i) fn();              // back to back, as in a running model
    while (cudaStreamQuery(0) == cudaErrorNotReady) { mhz += nv.mhz(); ++samples; usleep(10000); }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double dt = now() - t0, j = nv.joules() - e0;
    return {dt / iters * 1e6, samples ? mhz / samples : 0, j / dt, j / iters};
}
// One isolated call, launch to completion (median).
inline double time_isolated_us(const std::function<void()> &fn, int n = 21) {
    std::vector<double> t;
    for (int i = 0; i < n; ++i) {
        auto a = std::chrono::steady_clock::now();
        fn(); CUDA_CHECK(cudaDeviceSynchronize());
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[n / 2];
}
inline void report(const char *name, const Mlp &m, const std::function<void()> &fn, const std::vector<float> &ref) {
    CUDA_CHECK(cudaMemset(m.h, 0, (size_t)m.S * INTER * 2));
    CUDA_CHECK(cudaMemset(m.y, 0, (size_t)m.S * HIDDEN * 2));
    fn(); CUDA_CHECK(cudaDeviceSynchronize());
    if (getenv("BENCH_ONCE")) { printf("%s S=%d ran once (profiling)\n", name, m.S); return; }
    double err = rel_error(m, ref);
    const Sustained t = time_sustained(fn);
    const double sus = t.us, iso = time_isolated_us(fn), err2 = rel_error(m, ref);
    const double tf = m.flops() / sus * 1e-6;
    printf("%-22s S=%-5d %8.1f us %6.1f TFLOP/s | %4.0f MHz %3.0f W %.3f J/call | %4.1f%% of peak/clk | isolated %8.1f us | "
           "rel err %.3e %.3e\n", name, m.S, sus, tf, t.mhz, t.watts, t.joules,
           t.mhz ? 100 * tf * 1e6 / (PEAK_FLOP_PER_CLK * t.mhz) : 0, iso, err, err2);
    fflush(stdout);
}
inline std::vector<int> seq_lens(int argc, char **argv, std::vector<int> def) {
    if (argc < 2) return def;
    std::vector<int> v;
    for (int i = 1; i < argc; ++i) v.push_back(atoi(argv[i]));
    return v;
}
