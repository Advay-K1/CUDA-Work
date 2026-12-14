// Decode benchmark: B sequences, one token each. Calls rotate through several real layers (302 MB of weights each),
// as a running model does. Looping over one layer could let part of its weights hit in the 50 MB L2.
#pragma once
#include "harness.h"

constexpr int LAYERS = 4;
constexpr double WEIGHT_BYTES = 3.0 * HIDDEN * INTER * 2;

struct DecodeBench {
    std::vector<uint16_t> norm[LAYERS];
    std::vector<Mlp> m;                         // weights stay loaded; x, h, y are reallocated per batch size
    std::vector<std::vector<float>> ref;
    DecodeBench() : m(LAYERS), ref(LAYERS) {
        for (int l = 0; l < LAYERS; ++l) {
            const std::string pre = "model.layers." + std::to_string(l) + ".";
            const size_t n = (size_t)HIDDEN * INTER;
            norm[l] = load_tensor(pre + "post_attention_layernorm.weight", HIDDEN);
            m[l].gate = to_device(load_tensor(pre + "mlp.gate_proj.weight", n));
            m[l].up = to_device(load_tensor(pre + "mlp.up_proj.weight", n));
            m[l].down = to_device(load_tensor(pre + "mlp.down_proj.weight", n));
        }
    }
    void set_batch(int B) {
        for (int l = 0; l < LAYERS; ++l) {
            for (auto p : {m[l].x, m[l].h, m[l].y}) cudaFree(p);
            m[l].S = B;
            std::vector<uint16_t> x((size_t)B * HIDDEN);
            std::mt19937 gen(42 + l);
            std::normal_distribution<float> nd;
            for (size_t i = 0; i < x.size(); ++i) x[i] = f_to_bf(nd(gen) * bf_to_f(norm[l][i % HIDDEN]));
            m[l].x = to_device(x);
            CUDA_CHECK(cudaMalloc(&m[l].h, (size_t)B * INTER * 2));
            CUDA_CHECK(cudaMalloc(&m[l].y, (size_t)B * HIDDEN * 2));
            ref[l] = fp32_reference(m[l]);
        }
    }
    double worst_error() const {
        double e = 0;
        for (int l = 0; l < LAYERS; ++l) { const double r = rel_error(m[l], ref[l]); if (!(r <= e)) e = r; }
        return e;
    }
    // run(l) launches the MLP of layer l.
    void report(const char *name, const std::function<void(int)> &run) {
        for (auto &k : m) CUDA_CHECK(cudaMemset(k.y, 0, (size_t)k.S * HIDDEN * 2));
        for (int l = 0; l < LAYERS; ++l) run(l);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (getenv("BENCH_ONCE")) { printf("%s B=%d ran once per layer (profiling)\n", name, m[0].S); return; }
        const double e0 = worst_error();
        int c = 0;
        auto fn = [&] { run(c++ % LAYERS); };
        const Sustained t = time_sustained(fn, 0.6);
        const double iso = time_isolated_us(fn, 41), e1 = worst_error();   // outputs after thousands of calls
        CUDA_CHECK(cudaGetLastError());
        printf("%-26s B=%-4d %7.1f us | weights %5.2f TB/s | %6.1f TFLOP/s | %4.0f MHz %3.0f W %.4f J/call | isolated %7.1f us | "
               "rel err %.2e %.2e\n", name, m[0].S, t.us, WEIGHT_BYTES / t.us * 1e-6, m[0].flops() / t.us * 1e-6, t.mhz, t.watts,
               t.joules, iso, e0, e1);
        fflush(stdout);
    }
};
