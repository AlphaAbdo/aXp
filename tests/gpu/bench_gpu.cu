// SPDX-License-Identifier: MIT
// aXp — GPU Compute-Bound Benchmark: fp128 vs double-double
//
// WHY THIS BENCHMARK EXISTS:
//   A naïve GPU benchmark (1 op per thread, read 2 arrays, write 1) is
//   memory-bandwidth-bound.  Every type from float to fp128 hits the same
//   ~4400 Mops/s ceiling on RTX 4060 because the GPU's memory bus saturates
//   before the ALU.  That benchmark measures DRAM throughput, not arithmetic.
//
// HOW THIS BENCHMARK WORKS:
//   Each thread loads two operands ONCE, performs K=1000 *dependent*
//   arithmetic ops in a register chain, then stores the final result.
//   Memory traffic ≈ 3 × sizeof(T) × N bytes  (negligible)
//   Compute       ≈ K × flops_per_op × N      (dominates)
//
//   Arithmetic intensity = K × flops / (3 × sizeof(T))
//     fp128 add: 1000 × ~50 / 48  = 1042  flops/byte  (compute-bound)
//     DD    add: 1000 × ~20 / 48  =  417  flops/byte  (compute-bound)
//     float add: 1000 ×  1  / 12  =   83  flops/byte  (borderline)
//
//   RTX 4060 balance point ≈ 60 flops/byte → all extended types are
//   firmly compute-bound.
//
// WHAT THIS REVEALS:
//   fp128 uses float ALU (FP32).  DD uses double ALU (FP64).
//   On consumer Ada GPUs, FP32:FP64 throughput ratio = 64:1.
//   So fp128 should be dramatically faster than DD when compute-bound,
//   despite having more flops per op.

#include "aXp/core/types.hpp"
#include "aXp/math/functions128.hpp"
#include "aXp/baseline/double_double.hpp"

#include <cstdio>
#include <cstdlib>

// =========================================================================
// CUDA helpers
// =========================================================================
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d — %s: %s\n",           \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(err__));                          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// =========================================================================
// Benchmark config
// =========================================================================
static constexpr int N       = 262'144;         // 256K threads (saturates SMs)
static constexpr int BLOCK   = 256;
static constexpr int GRID    = N / BLOCK;        // 1024 blocks
static constexpr int K       = 1000;             // dependent ops per thread
static constexpr int WARMUP  = 3;
static constexpr int REPEATS = 5;

static constexpr long long TOTAL_OPS = static_cast<long long>(N) * K;  // 262.1 M

// =========================================================================
// Compute-bound kernel templates
//
// Each thread: load a,b → K dependent ops → store result.
// #pragma unroll 1 keeps the dependency chain honest (no software pipeline).
// =========================================================================
template<typename T>
__global__ void compute_add(const T* __restrict__ a, const T* __restrict__ b,
                            T* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) acc = acc + step;
    out[i] = acc;
}

template<typename T>
__global__ void compute_sub(const T* __restrict__ a, const T* __restrict__ b,
                            T* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) acc = acc - step;
    out[i] = acc;
}

template<typename T>
__global__ void compute_mul(const T* __restrict__ a, const T* __restrict__ b,
                            T* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) acc = acc * step;
    out[i] = acc;
}

template<typename T>
__global__ void compute_div(const T* __restrict__ a, const T* __restrict__ b,
                            T* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) acc = acc / step;
    out[i] = acc;
}

// =========================================================================
// Compute-bound MATH kernels (fp128c — GPU transcendentals)
// Each thread: K_MATH dependent function calls with value management.
// =========================================================================
static constexpr int K_MATH = 20;
static constexpr long long TOTAL_MATH_OPS = static_cast<long long>(N) * K_MATH;

enum class MathFunc { SIN, COS, TAN, EXP, LOG, SQRT };

template<MathFunc F>
__global__ void compute_fp128_math(const aXp::fp128* __restrict__ a,
                                    aXp::fp128* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    aXp::fp128 acc = a[i];

    #pragma unroll 1
    for (int k = 0; k < K_MATH; ++k) {
        if constexpr (F == MathFunc::SIN)
            acc = aXp::sin(acc + aXp::fp128(2.0f));
        else if constexpr (F == MathFunc::COS)
            acc = aXp::cos(acc + aXp::fp128(2.0f));
        else if constexpr (F == MathFunc::TAN)
            acc = aXp::tan(acc * aXp::fp128(0.3f));
        else if constexpr (F == MathFunc::EXP)
            acc = aXp::exp(acc * aXp::fp128(0.001f));
        else if constexpr (F == MathFunc::LOG)
            acc = aXp::log(acc * acc + aXp::fp128(2.0f));
        else if constexpr (F == MathFunc::SQRT)
            acc = aXp::sqrt(acc * acc + aXp::fp128(1.0f));
    }
    out[i] = acc;
}

// =========================================================================
// Single-op correctness kernels (fp128 GPU vs CPU spot-check)
// =========================================================================
__global__ void kern_fp128_add1(const aXp::fp128* a, const aXp::fp128* b,
                                aXp::fp128* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
__global__ void kern_fp128_sub1(const aXp::fp128* a, const aXp::fp128* b,
                                aXp::fp128* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}
__global__ void kern_fp128_mul1(const aXp::fp128* a, const aXp::fp128* b,
                                aXp::fp128* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}
__global__ void kern_fp128_div1(const aXp::fp128* a, const aXp::fp128* b,
                                aXp::fp128* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] / b[i];
}

// =========================================================================
// Timing helper — returns ms per kernel launch (averaged over REPEATS)
// =========================================================================
template<typename LaunchFn>
static double time_kernel(LaunchFn&& launch) {
    for (int i = 0; i < WARMUP; ++i) {
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < REPEATS; ++i) launch();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return static_cast<double>(ms) / REPEATS;
}

// =========================================================================
// Main
// =========================================================================
int main()
{
    // ---- Device info ----
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int fp32_cores = prop.multiProcessorCount * 128;  // Ada: 128 FP32/SM
    double fp32_tflops = 2.0 * fp32_cores * (prop.clockRate / 1e6) / 1e3;
    double fp64_tflops = fp32_tflops / 64.0;  // consumer Ada: 1:64

    std::printf("================================================================\n");
    std::printf("aXp — GPU Compute-Bound Benchmark: fp128 vs double-double\n");
    std::printf("================================================================\n");
    std::printf("  Device:     %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("  SMs:        %d × 128 cores = %d FP32 cores @ %d MHz\n",
                prop.multiProcessorCount, fp32_cores, prop.clockRate / 1000);
    std::printf("  FP32 peak:  %.2f TFLOPS\n", fp32_tflops);
    std::printf("  FP64 peak:  %.2f TFLOPS  (1:64 consumer ratio)\n", fp64_tflops);
    std::printf("  Threads:    %d (%.0fK)   Chain depth: K=%d\n", N, N/1e3, K);
    std::printf("  Ops/kernel: %.1f M\n", TOTAL_OPS / 1e6);
    std::printf("================================================================\n");
    std::printf("  fp128 = float ALU   (FP32)  — benefits from FP32 throughput\n");
    std::printf("  DD    = double ALU  (FP64)  — limited by FP64 throughput\n");
    std::printf("================================================================\n\n");

    // ---- Allocate & init host data ----
    // add/sub step: small values (no overflow after K additions)
    // mul/div step: near 1.0 (no overflow after K multiplications)

    auto* h_fp_a   = new aXp::fp128[N];
    auto* h_fp_ba  = new aXp::fp128[N];  // add/sub operand
    auto* h_fp_bm  = new aXp::fp128[N];  // mul/div operand
    auto* h_fp_r   = new aXp::fp128[N];

    auto* h_dd_a   = new baseline::double_double[N];
    auto* h_dd_ba  = new baseline::double_double[N];
    auto* h_dd_bm  = new baseline::double_double[N];

    auto* h_f_a    = new float[N];
    auto* h_f_ba   = new float[N];
    auto* h_f_bm   = new float[N];

    auto* h_d_a    = new double[N];
    auto* h_d_ba   = new double[N];
    auto* h_d_bm   = new double[N];

    for (int i = 0; i < N; ++i) {
        float va  = static_cast<float>(i + 1) * 1.234e-3f;
        float vba = static_cast<float>((i % 1000) + 1) * 1e-10f;
        float vbm = 1.0f + static_cast<float>((i % 100) + 1) * 1e-7f;

        h_fp_a[i]   = aXp::fp128(va);
        h_fp_ba[i]  = aXp::fp128(vba);
        h_fp_bm[i]  = aXp::fp128(vbm);

        h_dd_a[i]   = baseline::double_double(static_cast<double>(va));
        h_dd_ba[i]  = baseline::double_double(static_cast<double>(vba));
        h_dd_bm[i]  = baseline::double_double(static_cast<double>(vbm));

        h_f_a[i]    = va;
        h_f_ba[i]   = vba;
        h_f_bm[i]   = vbm;

        h_d_a[i]    = static_cast<double>(va);
        h_d_ba[i]   = static_cast<double>(vba);
        h_d_bm[i]   = static_cast<double>(vbm);
    }

    // ---- Device allocation ----
    aXp::fp128 *d_fp_a, *d_fp_ba, *d_fp_bm, *d_fp_r;
    CUDA_CHECK(cudaMalloc(&d_fp_a,  N * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_fp_ba, N * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_fp_bm, N * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_fp_r,  N * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMemcpy(d_fp_a,  h_fp_a,  N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp_ba, h_fp_ba, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp_bm, h_fp_bm, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));

    baseline::double_double *d_dd_a, *d_dd_ba, *d_dd_bm, *d_dd_r;
    CUDA_CHECK(cudaMalloc(&d_dd_a,  N * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMalloc(&d_dd_ba, N * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMalloc(&d_dd_bm, N * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMalloc(&d_dd_r,  N * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMemcpy(d_dd_a,  h_dd_a,  N * sizeof(baseline::double_double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dd_ba, h_dd_ba, N * sizeof(baseline::double_double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dd_bm, h_dd_bm, N * sizeof(baseline::double_double), cudaMemcpyHostToDevice));

    float *d_f_a, *d_f_ba, *d_f_bm, *d_f_r;
    CUDA_CHECK(cudaMalloc(&d_f_a,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f_ba, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f_bm, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f_r,  N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_f_a,  h_f_a,  N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f_ba, h_f_ba, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f_bm, h_f_bm, N * sizeof(float), cudaMemcpyHostToDevice));

    double *d_d_a, *d_d_ba, *d_d_bm, *d_d_r;
    CUDA_CHECK(cudaMalloc(&d_d_a,  N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_d_ba, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_d_bm, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_d_r,  N * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_d_a,  h_d_a,  N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d_ba, h_d_ba, N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d_bm, h_d_bm, N * sizeof(double), cudaMemcpyHostToDevice));

    // Result storage: [add, sub, mul, div]
    double t_f[4], t_d[4], t_dd[4], t_fp[4];

    // ==================================================================
    // ADDITION  (uses b_add — small step)
    // ==================================================================
    std::printf("--- Addition (K=%d dependent ops/thread) ---\n", K);

    t_f[0]  = time_kernel([&]{ compute_add<<<GRID,BLOCK>>>(d_f_a,  d_f_ba,  d_f_r,  N); });
    t_d[0]  = time_kernel([&]{ compute_add<<<GRID,BLOCK>>>(d_d_a,  d_d_ba,  d_d_r,  N); });
    t_dd[0] = time_kernel([&]{ compute_add<<<GRID,BLOCK>>>(d_dd_a, d_dd_ba, d_dd_r, N); });
    t_fp[0] = time_kernel([&]{ compute_add<<<GRID,BLOCK>>>(d_fp_a, d_fp_ba, d_fp_r, N); });

    std::printf("  float:          %8.3f ms  → %9.1f Mops/s\n",  t_f[0],  TOTAL_OPS/t_f[0]/1e3);
    std::printf("  double:         %8.3f ms  → %9.1f Mops/s\n",  t_d[0],  TOTAL_OPS/t_d[0]/1e3);
    std::printf("  double-double:  %8.3f ms  → %9.1f Mops/s\n",  t_dd[0], TOTAL_OPS/t_dd[0]/1e3);
    std::printf("  aXp fp128:      %8.3f ms  → %9.1f Mops/s\n",  t_fp[0], TOTAL_OPS/t_fp[0]/1e3);
    std::printf("  --> fp128 vs DD:  %.1fx   (fp128 uses FP32 ALU, DD uses FP64)\n\n",
                t_dd[0] / t_fp[0]);

    // ==================================================================
    // SUBTRACTION  (uses b_add — small step)
    // ==================================================================
    std::printf("--- Subtraction (K=%d) ---\n", K);

    t_f[1]  = time_kernel([&]{ compute_sub<<<GRID,BLOCK>>>(d_f_a,  d_f_ba,  d_f_r,  N); });
    t_d[1]  = time_kernel([&]{ compute_sub<<<GRID,BLOCK>>>(d_d_a,  d_d_ba,  d_d_r,  N); });
    t_dd[1] = time_kernel([&]{ compute_sub<<<GRID,BLOCK>>>(d_dd_a, d_dd_ba, d_dd_r, N); });
    t_fp[1] = time_kernel([&]{ compute_sub<<<GRID,BLOCK>>>(d_fp_a, d_fp_ba, d_fp_r, N); });

    std::printf("  float:          %8.3f ms  → %9.1f Mops/s\n",  t_f[1],  TOTAL_OPS/t_f[1]/1e3);
    std::printf("  double:         %8.3f ms  → %9.1f Mops/s\n",  t_d[1],  TOTAL_OPS/t_d[1]/1e3);
    std::printf("  double-double:  %8.3f ms  → %9.1f Mops/s\n",  t_dd[1], TOTAL_OPS/t_dd[1]/1e3);
    std::printf("  aXp fp128:      %8.3f ms  → %9.1f Mops/s\n",  t_fp[1], TOTAL_OPS/t_fp[1]/1e3);
    std::printf("  --> fp128 vs DD:  %.1fx\n\n", t_dd[1] / t_fp[1]);

    // ==================================================================
    // MULTIPLICATION  (uses b_mul — near 1.0, prevents overflow)
    // ==================================================================
    std::printf("--- Multiplication (K=%d) ---\n", K);

    t_f[2]  = time_kernel([&]{ compute_mul<<<GRID,BLOCK>>>(d_f_a,  d_f_bm,  d_f_r,  N); });
    t_d[2]  = time_kernel([&]{ compute_mul<<<GRID,BLOCK>>>(d_d_a,  d_d_bm,  d_d_r,  N); });
    t_dd[2] = time_kernel([&]{ compute_mul<<<GRID,BLOCK>>>(d_dd_a, d_dd_bm, d_dd_r, N); });
    t_fp[2] = time_kernel([&]{ compute_mul<<<GRID,BLOCK>>>(d_fp_a, d_fp_bm, d_fp_r, N); });

    std::printf("  float:          %8.3f ms  → %9.1f Mops/s\n",  t_f[2],  TOTAL_OPS/t_f[2]/1e3);
    std::printf("  double:         %8.3f ms  → %9.1f Mops/s\n",  t_d[2],  TOTAL_OPS/t_d[2]/1e3);
    std::printf("  double-double:  %8.3f ms  → %9.1f Mops/s\n",  t_dd[2], TOTAL_OPS/t_dd[2]/1e3);
    std::printf("  aXp fp128:      %8.3f ms  → %9.1f Mops/s\n",  t_fp[2], TOTAL_OPS/t_fp[2]/1e3);
    std::printf("  --> fp128 vs DD:  %.1fx\n\n", t_dd[2] / t_fp[2]);

    // ==================================================================
    // DIVISION  (uses b_mul — near 1.0, prevents underflow)
    // ==================================================================
    std::printf("--- Division (K=%d) ---\n", K);

    t_f[3]  = time_kernel([&]{ compute_div<<<GRID,BLOCK>>>(d_f_a,  d_f_bm,  d_f_r,  N); });
    t_d[3]  = time_kernel([&]{ compute_div<<<GRID,BLOCK>>>(d_d_a,  d_d_bm,  d_d_r,  N); });
    t_dd[3] = time_kernel([&]{ compute_div<<<GRID,BLOCK>>>(d_dd_a, d_dd_bm, d_dd_r, N); });
    t_fp[3] = time_kernel([&]{ compute_div<<<GRID,BLOCK>>>(d_fp_a, d_fp_bm, d_fp_r, N); });

    std::printf("  float:          %8.3f ms  → %9.1f Mops/s\n",  t_f[3],  TOTAL_OPS/t_f[3]/1e3);
    std::printf("  double:         %8.3f ms  → %9.1f Mops/s\n",  t_d[3],  TOTAL_OPS/t_d[3]/1e3);
    std::printf("  double-double:  %8.3f ms  → %9.1f Mops/s\n",  t_dd[3], TOTAL_OPS/t_dd[3]/1e3);
    std::printf("  aXp fp128:      %8.3f ms  → %9.1f Mops/s\n",  t_fp[3], TOTAL_OPS/t_fp[3]/1e3);
    std::printf("  --> fp128 vs DD:  %.1fx\n\n", t_dd[3] / t_fp[3]);

    // ==================================================================
    // CORRECTNESS: fp128 single-op GPU vs CPU (spot-check with N elements)
    // ==================================================================
    std::printf("--- Correctness: fp128 GPU vs CPU ---\n");
    int total_mismatch = 0;

    auto check = [&](const char* name, auto kern, auto cpu_op) {
        kern<<<GRID, BLOCK>>>(d_fp_a, d_fp_ba, d_fp_r, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_fp_r, d_fp_r, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));
        int m = 0;
        for (int i = 0; i < N; ++i) {
            aXp::fp128 expected = cpu_op(h_fp_a[i], h_fp_ba[i]);
            if (!(h_fp_r[i] == expected)) ++m;
        }
        std::printf("  %s mismatches: %d / %d\n", name, m, N);
        total_mismatch += m;
    };

    check("Add", kern_fp128_add1,
          [](const aXp::fp128& x, const aXp::fp128& y) { return x + y; });
    check("Sub", kern_fp128_sub1,
          [](const aXp::fp128& x, const aXp::fp128& y) { return x - y; });
    check("Mul", kern_fp128_mul1,
          [](const aXp::fp128& x, const aXp::fp128& y) { return x * y; });

    // div uses b_mul (non-zero values)
    kern_fp128_div1<<<GRID, BLOCK>>>(d_fp_a, d_fp_bm, d_fp_r, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_fp_r, d_fp_r, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));
    {
        int m = 0;
        for (int i = 0; i < N; ++i) {
            aXp::fp128 expected = h_fp_a[i] / h_fp_bm[i];
            if (!(h_fp_r[i] == expected)) ++m;
        }
        std::printf("  Div mismatches: %d / %d\n", m, N);
        total_mismatch += m;
    }

    // ==================================================================
    // SUMMARY
    // ==================================================================
    std::printf("\n================================================================\n");
    std::printf("SUMMARY — Compute-bound throughput (Mops/s, higher = better)\n");
    std::printf("================================================================\n");
    std::printf("  %-14s %10s %10s %10s %10s\n", "Type", "Add", "Sub", "Mul", "Div");
    std::printf("  %-14s %10.1f %10.1f %10.1f %10.1f\n", "float",
                TOTAL_OPS/t_f[0]/1e3, TOTAL_OPS/t_f[1]/1e3,
                TOTAL_OPS/t_f[2]/1e3, TOTAL_OPS/t_f[3]/1e3);
    std::printf("  %-14s %10.1f %10.1f %10.1f %10.1f\n", "double",
                TOTAL_OPS/t_d[0]/1e3, TOTAL_OPS/t_d[1]/1e3,
                TOTAL_OPS/t_d[2]/1e3, TOTAL_OPS/t_d[3]/1e3);
    std::printf("  %-14s %10.1f %10.1f %10.1f %10.1f\n", "double-double",
                TOTAL_OPS/t_dd[0]/1e3, TOTAL_OPS/t_dd[1]/1e3,
                TOTAL_OPS/t_dd[2]/1e3, TOTAL_OPS/t_dd[3]/1e3);
    std::printf("  %-14s %10.1f %10.1f %10.1f %10.1f\n", "aXp fp128",
                TOTAL_OPS/t_fp[0]/1e3, TOTAL_OPS/t_fp[1]/1e3,
                TOTAL_OPS/t_fp[2]/1e3, TOTAL_OPS/t_fp[3]/1e3);
    std::printf("  %-14s %9.1fx %9.1fx %9.1fx %9.1fx\n", "fp128/DD",
                t_dd[0]/t_fp[0], t_dd[1]/t_fp[1], t_dd[2]/t_fp[2], t_dd[3]/t_fp[3]);
    std::printf("================================================================\n");

    if (total_mismatch == 0) {
        std::printf("GPU correctness: PASS\n");
    } else {
        std::printf("GPU correctness: FAIL (%d mismatches)\n", total_mismatch);
    }

    // ==================================================================
    // ×sub NORMALIZATION (all ops / same-type GPU subtraction)
    // ==================================================================
    std::printf("\n================================================================\n");
    std::printf("  ×sub NORMALIZATION (GPU op time / GPU sub time, per type)\n");
    std::printf("================================================================\n");
    std::printf("  %-14s %10s %10s %10s %10s\n", "Type", "Add", "Sub", "Mul", "Div");
    std::printf("  %-14s %9.2f× %9.2f× %9.2f× %9.2f×\n", "float_c",
                t_f[0]/t_f[1], 1.0, t_f[2]/t_f[1], t_f[3]/t_f[1]);
    std::printf("  %-14s %9.2f× %9.2f× %9.2f× %9.2f×\n", "double_c",
                t_d[0]/t_d[1], 1.0, t_d[2]/t_d[1], t_d[3]/t_d[1]);
    std::printf("  %-14s %9.2f× %9.2f× %9.2f× %9.2f×\n", "DD_c",
                t_dd[0]/t_dd[1], 1.0, t_dd[2]/t_dd[1], t_dd[3]/t_dd[1]);
    std::printf("  %-14s %9.2f× %9.2f× %9.2f× %9.2f×\n", "fp128c",
                t_fp[0]/t_fp[1], 1.0, t_fp[2]/t_fp[1], t_fp[3]/t_fp[1]);
    std::printf("================================================================\n");

    // ==================================================================
    // fp128c MATH FUNCTIONS (GPU transcendentals)
    // ==================================================================
    std::printf("\n================================================================\n");
    std::printf("  fp128c MATH — K_MATH=%d dependent calls/thread, %d threads\n",
                K_MATH, N);
    std::printf("  Ops/kernel: %.1f M   (vs arithmetic: %.1f M)\n",
                TOTAL_MATH_OPS / 1e6, TOTAL_OPS / 1e6);
    std::printf("================================================================\n\n");

    struct MathRow { const char* name; double ms; };
    MathRow math_rows[] = {
        {"sin",  time_kernel([&]{ compute_fp128_math<MathFunc::SIN> <<<GRID,BLOCK>>>(d_fp_a, d_fp_r, N); })},
        {"cos",  time_kernel([&]{ compute_fp128_math<MathFunc::COS> <<<GRID,BLOCK>>>(d_fp_a, d_fp_r, N); })},
        {"tan",  time_kernel([&]{ compute_fp128_math<MathFunc::TAN> <<<GRID,BLOCK>>>(d_fp_a, d_fp_r, N); })},
        {"exp",  time_kernel([&]{ compute_fp128_math<MathFunc::EXP> <<<GRID,BLOCK>>>(d_fp_a, d_fp_r, N); })},
        {"log",  time_kernel([&]{ compute_fp128_math<MathFunc::LOG> <<<GRID,BLOCK>>>(d_fp_a, d_fp_r, N); })},
        {"sqrt", time_kernel([&]{ compute_fp128_math<MathFunc::SQRT><<<GRID,BLOCK>>>(d_fp_a, d_fp_r, N); })},
    };

    double sub_fp128c_ms = t_fp[1];

    std::printf("  fp128c sub baseline: %.3f ms for %lld ops → %.1f Mops/s\n\n",
                sub_fp128c_ms, TOTAL_OPS, TOTAL_OPS / sub_fp128c_ms / 1e3);

    std::printf("  %-8s  %10s  %10s  %10s  %10s\n",
                "Func", "ms/kernel", "Mops/s", "ns/op", "×sub_fp128c");
    std::printf("  %-8s  %10s  %10s  %10s  %10s\n",
                "--------", "----------", "----------", "----------", "----------");

    for (auto& r : math_rows) {
        double mops = TOTAL_MATH_OPS / r.ms / 1e3;
        double ns_per_op = r.ms * 1e6 / TOTAL_MATH_OPS;
        double sub_ns = sub_fp128c_ms * 1e6 / TOTAL_OPS;
        double xsub = ns_per_op / sub_ns;
        std::printf("  %-8s  %10.3f  %10.1f  %10.1f  %9.1f×\n",
                    r.name, r.ms, mops, ns_per_op, xsub);
    }

    std::printf("\n  Note: ×sub_fp128c = math_ns / fp128c_sub_ns (GPU-local normalization).\n");
    std::printf("        Compare with CPU ×sub_fp128 to see GPU vs CPU efficiency.\n");
    std::printf("================================================================\n");

    // Cleanup
    cudaFree(d_fp_a);  cudaFree(d_fp_ba);  cudaFree(d_fp_bm);  cudaFree(d_fp_r);
    cudaFree(d_dd_a);  cudaFree(d_dd_ba);  cudaFree(d_dd_bm);  cudaFree(d_dd_r);
    cudaFree(d_f_a);   cudaFree(d_f_ba);   cudaFree(d_f_bm);   cudaFree(d_f_r);
    cudaFree(d_d_a);   cudaFree(d_d_ba);   cudaFree(d_d_bm);   cudaFree(d_d_r);
    delete[] h_fp_a;  delete[] h_fp_ba;  delete[] h_fp_bm;  delete[] h_fp_r;
    delete[] h_dd_a;  delete[] h_dd_ba;  delete[] h_dd_bm;
    delete[] h_f_a;   delete[] h_f_ba;   delete[] h_f_bm;
    delete[] h_d_a;   delete[] h_d_ba;   delete[] h_d_bm;

    return total_mismatch > 0 ? 1 : 0;
}
