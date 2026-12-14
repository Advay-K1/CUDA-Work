// Thin wrappers over the Hopper (sm_90a) PTX used by the MLP kernels:
// WGMMA (warpgroup tensor-core ops), TMA (bulk tensor copies) and mbarriers.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// ---------------------------------------------------------------- mbarrier
__device__ __forceinline__ void mbar_init(uint64_t *b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, uint32_t parity) {
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE;\n"
        "bra LAB_WAIT;\n"
        "DONE:\n"
        "}" ::"r"(smem_addr(b)), "r"(parity) : "memory");
}

// --------------------------------------------------------------------- TMA
// c0 is the innermost (contiguous) coordinate.
__device__ __forceinline__ void tma_load_2d(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];" ::"r"(smem_addr(dst)), "l"(map), "r"(smem_addr(bar)), "r"(c0), "r"(c1) : "memory");
}
// Same load delivered to every block of the cluster in `mask` (same shared-memory offsets everywhere).
__device__ __forceinline__ void tma_load_2d_multicast(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1, uint16_t mask) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_addr(dst)), "l"(map), "r"(smem_addr(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
// Thread block cluster: rank, barrier, and operations on another block's shared memory (same offset as `p` here).
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_addr(const void *p, uint32_t cta) {
    uint32_t a;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smem_addr(p)), "r"(cta));
    return a;
}
__device__ __forceinline__ int cluster_add(int *p, uint32_t cta, int v) {
    int r;
    asm volatile("atom.acq_rel.cluster.shared::cluster.add.s32 %0, [%1], %2;" : "=r"(r) : "r"(cluster_addr(p, cta)), "r"(v) : "memory");
    return r;
}
__device__ __forceinline__ void mbar_arrive_expect_tx_remote(uint64_t *b, uint32_t cta, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], %1;" ::"r"(cluster_addr(b, cta)), "r"(bytes) : "memory");
}
// Arrive on the same barrier in another block of the cluster.
__device__ __forceinline__ void mbar_arrive_remote(uint64_t *b, uint32_t cta) {
    asm volatile("{\n.reg .b32 a;\nmapa.shared::cluster.u32 a, %0, %1;\nmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n}"
                 ::"r"(smem_addr(b)), "r"(cta) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap *map, const void *src, int c0, int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.tile [%0, {%2, %3}], [%1];" ::"l"(map),
        "r"(smem_addr(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
// Source buffer is reusable after this.
__device__ __forceinline__ void tma_store_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
// Writes are visible to this thread after this.
__device__ __forceinline__ void tma_store_wait() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
// Order normal shared-memory writes before later TMA / WGMMA reads of them.
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// ------------------------------------------------------------------- WGMMA
// Shared-memory matrix descriptor: 128B-swizzled, K-major (64 bf16 per row).
__device__ __forceinline__ uint64_t wgmma_desc(const void *p) {
    uint64_t d = 0;
    d |= (uint64_t)((smem_addr(p) & 0x3FFFF) >> 4);
    d |= (uint64_t)1 << 16;             // leading-dim offset (unused when swizzled, K-major)
    d |= (uint64_t)(1024 >> 4) << 32;   // stride: 8 rows * 128 B
    d |= (uint64_t)1 << 62;             // 128B swizzle
    return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

#define PTX_T10(t) "%" #t "0,%" #t "1,%" #t "2,%" #t "3,%" #t "4,%" #t "5,%" #t "6,%" #t "7,%" #t "8,%" #t "9"
#define PTX_C8(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
#define PTX_C32(o) PTX_C8(o), PTX_C8(o + 8), PTX_C8(o + 16), PTX_C8(o + 24)
#define PTX_REGS64 PTX_T10() "," PTX_T10(1) "," PTX_T10(2) "," PTX_T10(3) "," PTX_T10(4) "," PTX_T10(5) ",%60,%61,%62,%63"
#define PTX_REGS128 PTX_T10() "," PTX_T10(1) "," PTX_T10(2) "," PTX_T10(3) "," PTX_T10(4) "," PTX_T10(5) "," \
    PTX_T10(6) "," PTX_T10(7) "," PTX_T10(8) "," PTX_T10(9) "," PTX_T10(10) "," PTX_T10(11) \
    ",%120,%121,%122,%123,%124,%125,%126,%127"

// d[64 x 256] = a[64 x 16] * b[256 x 16]^T + (accumulate ? d : 0), bf16 in, fp32 accumulate.
__device__ __forceinline__ void wgmma_m64n256k16(float (&d)[128], uint64_t a, uint64_t b, int accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" PTX_REGS128 "}, %128, %129, p, 1, 1, 0, 0;\n}"
        : PTX_C32(0), PTX_C32(32), PTX_C32(64), PTX_C32(96)
        : "l"(a), "l"(b), "r"(accumulate));
}
__device__ __forceinline__ void wgmma_m64n128k16(float (&d)[64], uint64_t a, uint64_t b, int accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" PTX_REGS64 "}, %64, %65, p, 1, 1, 0, 0;\n}"
        : PTX_C32(0), PTX_C32(32)
        : "l"(a), "l"(b), "r"(accumulate));
}

// SiLU with single-instruction approximations (~1e-7 relative, far below bf16 precision). The plain
// v / (1 + expf(-v)) compiles to an IEEE-exact division and costs several times more.
__device__ __forceinline__ float silu(float v) {
    float e, r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * -1.44269504f));
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
    return v * r;
}

// Round two floats to a bf16 pair in one 32-bit register (lo in the low half).
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t r;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
