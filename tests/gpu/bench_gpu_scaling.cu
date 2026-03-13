// SPDX-License-Identifier: MIT
// aXp — GPU Scaling Benchmark v3: Dense K sweep (step 32) + Grid sweep
//
// TWO EXPERIMENTS:
//
//   Experiment 1 — DENSE K SWEEP  (arithmetic intensity, linear spacing)
//     Fixed N threads (default 65 536, configurable via argv).
//     K swept linearly: 1, then K_STEP, 2×K_STEP, …, K_MAX  (default 32→50000).
//     → ~1564 data points → gpu_k_sweep.csv
//     Reveals memory→compute transition with sub-warp granularity.
//
//   Experiment 2 — GRID SWEEP  (occupancy / saturation sweep)
//     Fixed K = 100  (compute-bound for fp128).
//     N swept: 49 152 … 4 194 304  (8 points).
//     → gpu_grid_sweep.csv
//
// STATISTICAL METHOD:
//   Global warmup once per op+type (WARMUP launches).
//   Each K point: REPEATS × INNER_REPEATS timed launches → mean ± stddev.
//   No per-point warmup → large time saving on 1500+ points.
//
// USAGE:
//   ./bench_gpu_scaling [N_threads] [K_step] [K_max]
//   Defaults: N=65536  K_step=32  K_max=50000
//
// RUNTIME ESTIMATE (RTX 4060 Laptop, defaults):
//   K sweep:   ~35–45 min  (DD at high K dominates due to 1:64 FP64)
//   Grid sweep: ~2 min
//   Total:      ~40 min
//   Use K_step=64 → ~20 min;  K_step=128 → ~10 min.

#include "aXp/core/types.hpp"
#include "aXp/baseline/double_double.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <numeric>
#include <chrono>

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
// Tuning constants
// =========================================================================
static constexpr int BLOCK         = 256;
static constexpr int WARMUP        = 3;     // global warmup per op (not per K)
static constexpr int REPEATS       = 5;     // outer statistical repeats
static constexpr int INNER_REPEATS = 2;     // launches averaged per repeat

// ---- Experiment 2: Grid sweep ----
static constexpr int GRID_SWEEP_K = 100;
static constexpr int N_VALUES[] = {
    49152, 98304, 196608, 393216, 786432,
    1048576, 2097152, 4194304
};
static constexpr int N_N = sizeof(N_VALUES) / sizeof(N_VALUES[0]);

// =========================================================================
// Kernels (K passed as runtime parameter, unrolling suppressed)
// =========================================================================
template<typename T>
__global__ void kern_add(const T* __restrict__ a, const T* __restrict__ b,
                         T* __restrict__ out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int j = 0; j < k; ++j) acc = acc + step;
    out[i] = acc;
}

template<typename T>
__global__ void kern_sub(const T* __restrict__ a, const T* __restrict__ b,
                         T* __restrict__ out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int j = 0; j < k; ++j) acc = acc - step;
    out[i] = acc;
}

template<typename T>
__global__ void kern_mul(const T* __restrict__ a, const T* __restrict__ b,
                         T* __restrict__ out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T acc = a[i], step = b[i];
    #pragma unroll 1
    for (int j = 0; j < k; ++j) acc = acc * step;
    out[i] = acc;
}

// =========================================================================
// Timing: one sample = average of INNER_REPEATS launches (ms)
// =========================================================================
template<typename LaunchFn>
static double time_kernel_once(LaunchFn&& launch) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < INNER_REPEATS; ++i) launch();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return static_cast<double>(ms) / INNER_REPEATS;
}

// =========================================================================
// Statistical measurement WITHOUT per-point warmup (dense sweep)
// =========================================================================
struct TimeStat { double mean; double stddev; };

template<typename LaunchFn>
static TimeStat measure_raw(LaunchFn&& launch) {
    std::vector<double> samples(REPEATS);
    for (int r = 0; r < REPEATS; ++r)
        samples[r] = time_kernel_once(launch);
    double sum  = std::accumulate(samples.begin(), samples.end(), 0.0);
    double mean = sum / REPEATS;
    double sq   = 0;
    for (double s : samples) sq += (s - mean) * (s - mean);
    double sd = (REPEATS > 1) ? std::sqrt(sq / (REPEATS - 1)) : 0.0;
    return { mean, sd };
}

// With warmup (grid sweep — few points, can afford it)
template<typename LaunchFn>
static TimeStat measure(LaunchFn&& launch) {
    for (int i = 0; i < WARMUP; ++i) {
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return measure_raw(std::forward<LaunchFn>(launch));
}

static double mops(long long total_ops, double ms) {
    return total_ops / ms / 1e3;  // Mops/s
}

using Clock = std::chrono::steady_clock;

static double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// =========================================================================
// Summary analysis helper
// =========================================================================
struct OpStats {
    double plateau_mean;
    double plateau_sd;
    int    transition_k;
    double max_ratio;
    int    max_ratio_k;
};

static OpStats analyze_ratios(const std::vector<int>& ks,
                              const std::vector<double>& ratios) {
    OpStats st = {};
    int n = static_cast<int>(ratios.size());
    if (n == 0) return st;

    // Plateau: mean of last 50% of points
    int p0 = n / 2;
    double psum = 0;
    for (int i = p0; i < n; ++i) psum += ratios[i];
    st.plateau_mean = psum / (n - p0);
    double psq = 0;
    for (int i = p0; i < n; ++i)
        psq += (ratios[i] - st.plateau_mean) * (ratios[i] - st.plateau_mean);
    st.plateau_sd = (n - p0 > 1) ? std::sqrt(psq / (n - p0 - 1)) : 0;

    // Max ratio
    auto it = std::max_element(ratios.begin(), ratios.end());
    st.max_ratio   = *it;
    st.max_ratio_k = ks[it - ratios.begin()];

    // Transition: first K where ratio > 80% of plateau
    double thresh = 0.80 * st.plateau_mean;
    st.transition_k = ks.back();
    for (int i = 0; i < n; ++i) {
        if (ratios[i] >= thresh) {
            st.transition_k = ks[i];
            break;
        }
    }
    return st;
}

// =========================================================================
// Main
// =========================================================================
int main(int argc, char** argv)
{
    // ---- Parse arguments ----
    if (argc > 1 && (std::strcmp(argv[1], "-h") == 0 ||
                     std::strcmp(argv[1], "--help") == 0)) {
        std::printf("Usage: %s [N_threads] [K_step] [K_max]\n", argv[0]);
        std::printf("  N_threads: thread count for K sweep (default 65536)\n");
        std::printf("  K_step:    linear step between K values (default 32)\n");
        std::printf("  K_max:     maximum K value (default 50000)\n");
        return 0;
    }

    int sweep_n = (argc > 1) ? std::atoi(argv[1]) : 65536;
    int k_step  = (argc > 2) ? std::atoi(argv[2]) : 32;
    int k_max   = (argc > 3) ? std::atoi(argv[3]) : 50000;

    // Round N up to multiple of BLOCK
    sweep_n = ((sweep_n + BLOCK - 1) / BLOCK) * BLOCK;
    if (sweep_n < BLOCK)  sweep_n = BLOCK;
    if (k_step < 1) k_step = 1;
    if (k_max < 1)  k_max = 1;

    // Build K array: {1, k_step, 2*k_step, ..., k_max}
    std::vector<int> k_values;
    k_values.push_back(1);
    for (int k = k_step; k <= k_max; k += k_step)
        k_values.push_back(k);
    if (k_values.back() < k_max)
        k_values.push_back(k_max);
    const int n_k = static_cast<int>(k_values.size());

    // Max N needed (grid sweep max or K sweep N, whichever is larger)
    int max_n = sweep_n;
    for (int i = 0; i < N_N; ++i)
        if (N_VALUES[i] > max_n) max_n = N_VALUES[i];

    // ---- Device info ----
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int fp32_cores = prop.multiProcessorCount * 128;
    double peak_bw = 2.0 * (prop.memoryClockRate / 1e6) * (prop.memoryBusWidth / 8.0);
    double fp32_tflops = 2.0 * fp32_cores * (prop.clockRate / 1e6) / 1e3;
    double fp64_tflops = fp32_tflops / 64.0;

    std::printf("================================================================\n");
    std::printf("  aXp  GPU Scaling Benchmark v3  Dense K Sweep\n");
    std::printf("================================================================\n");
    std::printf("  Device:       %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("  SMs:          %d x 128 = %d FP32 cores @ %d MHz\n",
                prop.multiProcessorCount, fp32_cores, prop.clockRate / 1000);
    std::printf("  FP32 peak:    %.2f TFLOPS    FP64: ~%.3f TFLOPS (1:64)\n",
                fp32_tflops, fp64_tflops);
    std::printf("  Mem BW:       ~%.0f GB/s\n", peak_bw);
    std::printf("  Balance pt:   ~%.0f flops/byte\n", fp32_tflops * 1e3 / peak_bw);
    std::printf("  ──────────────────────────────────────────────────────────\n");
    std::printf("  K sweep:      N=%d, K=1..%d step %d (%d points)\n",
                sweep_n, k_max, k_step, n_k);
    std::printf("  Grid sweep:   K=%d, N=%d..%d (%d points)\n",
                GRID_SWEEP_K, N_VALUES[0], N_VALUES[N_N-1], N_N);
    std::printf("  Stats:        WARMUP=%d (global), REPEATS=%d x INNER=%d = %d launches/point\n",
                WARMUP, REPEATS, INNER_REPEATS, REPEATS * INNER_REPEATS);
    std::printf("================================================================\n\n");

    // ================================================================
    // ALLOCATE (max_n, reuse for both experiments)
    // ================================================================
    auto* h_fp_a   = new aXp::fp128[max_n];
    auto* h_fp_ba  = new aXp::fp128[max_n];
    auto* h_fp_bm  = new aXp::fp128[max_n];

    auto* h_dd_a   = new baseline::double_double[max_n];
    auto* h_dd_ba  = new baseline::double_double[max_n];
    auto* h_dd_bm  = new baseline::double_double[max_n];

    auto* h_f_a    = new float[max_n];
    auto* h_f_ba   = new float[max_n];
    auto* h_f_bm   = new float[max_n];

    auto* h_d_a    = new double[max_n];
    auto* h_d_ba   = new double[max_n];
    auto* h_d_bm   = new double[max_n];

    for (int i = 0; i < max_n; ++i) {
        float va  = static_cast<float>(i + 1) * 1.234e-3f;
        float vba = static_cast<float>((i % 1000) + 1) * 1e-10f;
        float vbm = 1.0f + static_cast<float>((i % 100) + 1) * 1e-7f;

        h_fp_a[i]  = aXp::fp128(va);
        h_fp_ba[i] = aXp::fp128(vba);
        h_fp_bm[i] = aXp::fp128(vbm);

        h_dd_a[i]  = baseline::double_double(static_cast<double>(va));
        h_dd_ba[i] = baseline::double_double(static_cast<double>(vba));
        h_dd_bm[i] = baseline::double_double(static_cast<double>(vbm));

        h_f_a[i] = va;  h_f_ba[i] = vba;  h_f_bm[i] = vbm;
        h_d_a[i] = va;  h_d_ba[i] = vba;  h_d_bm[i] = vbm;
    }

    // Device allocation
    aXp::fp128 *d_fp_a, *d_fp_ba, *d_fp_bm, *d_fp_r;
    CUDA_CHECK(cudaMalloc(&d_fp_a,  max_n * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_fp_ba, max_n * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_fp_bm, max_n * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_fp_r,  max_n * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMemcpy(d_fp_a,  h_fp_a,  max_n * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp_ba, h_fp_ba, max_n * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp_bm, h_fp_bm, max_n * sizeof(aXp::fp128), cudaMemcpyHostToDevice));

    baseline::double_double *d_dd_a, *d_dd_ba, *d_dd_bm, *d_dd_r;
    CUDA_CHECK(cudaMalloc(&d_dd_a,  max_n * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMalloc(&d_dd_ba, max_n * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMalloc(&d_dd_bm, max_n * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMalloc(&d_dd_r,  max_n * sizeof(baseline::double_double)));
    CUDA_CHECK(cudaMemcpy(d_dd_a,  h_dd_a,  max_n * sizeof(baseline::double_double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dd_ba, h_dd_ba, max_n * sizeof(baseline::double_double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dd_bm, h_dd_bm, max_n * sizeof(baseline::double_double), cudaMemcpyHostToDevice));

    float *d_f_a, *d_f_ba, *d_f_bm, *d_f_r;
    CUDA_CHECK(cudaMalloc(&d_f_a,  max_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f_ba, max_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f_bm, max_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f_r,  max_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_f_a,  h_f_a,  max_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f_ba, h_f_ba, max_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f_bm, h_f_bm, max_n * sizeof(float), cudaMemcpyHostToDevice));

    double *d_d_a, *d_d_ba, *d_d_bm, *d_d_r;
    CUDA_CHECK(cudaMalloc(&d_d_a,  max_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_d_ba, max_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_d_bm, max_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_d_r,  max_n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_d_a,  h_d_a,  max_n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d_ba, h_d_ba, max_n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d_bm, h_d_bm, max_n * sizeof(double), cudaMemcpyHostToDevice));

    // CSV files
    FILE* csv_k    = std::fopen("gpu_k_sweep.csv", "w");
    FILE* csv_grid = std::fopen("gpu_grid_sweep.csv", "w");
    if (!csv_k || !csv_grid) {
        std::fprintf(stderr, "ERROR: cannot open CSV output files\n");
        return 1;
    }
    std::fprintf(csv_k,    "op,K,type,ms_mean,ms_stddev,Mops_s,ratio_fp128_dd\n");
    std::fprintf(csv_grid, "op,N,type,ms_mean,ms_stddev,Mops_s,ratio_fp128_dd\n");

    auto t_total = Clock::now();

    // ================================================================
    //  EXPERIMENT 1 — DENSE K SWEEP
    // ================================================================
    {
        const int n    = sweep_n;
        const int grid = n / BLOCK;

        std::printf("EXPERIMENT 1: DENSE K SWEEP\n");
        std::printf("  N = %d   K = 1..%d step %d   (%d points)\n\n",
                    n, k_max, k_step, n_k);

        // Storage for summary analysis
        const char* op_names[3] = { "add", "sub", "mul" };
        std::vector<int>    op_ks[3];
        std::vector<double> op_ratios[3];

        // ---- Lambda: dense sweep for one operation ----
        auto run_dense_sweep = [&](int op_idx, const char* op_name,
                                   auto kern_fp, auto kern_dd,
                                   auto kern_f, auto kern_d,
                                   auto* d_fp_b, auto* d_dd_b,
                                   auto* d_f_b, auto* d_d_b) {

            auto t_op = Clock::now();
            auto& ks     = op_ks[op_idx];
            auto& ratios = op_ratios[op_idx];
            ks.reserve(n_k);
            ratios.reserve(n_k);

            // Global warmup (once for all 4 types at medium K)
            int k_warm = std::min(100, k_max);
            for (int w = 0; w < WARMUP; ++w) {
                kern_f<<<grid,BLOCK>>>(d_f_a,   d_f_b,   d_f_r,  n, k_warm);
                kern_d<<<grid,BLOCK>>>(d_d_a,   d_d_b,   d_d_r,  n, k_warm);
                kern_dd<<<grid,BLOCK>>>(d_dd_a,  d_dd_b,  d_dd_r, n, k_warm);
                kern_fp<<<grid,BLOCK>>>(d_fp_a,  d_fp_b,  d_fp_r, n, k_warm);
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            std::printf("  %s: ", op_name);
            std::fflush(stdout);

            for (int ki = 0; ki < n_k; ++ki) {
                int k = k_values[ki];
                long long total_ops = static_cast<long long>(n) * k;

                auto s_f  = measure_raw([&]{ kern_f<<<grid,BLOCK>>>(d_f_a,   d_f_b,   d_f_r,  n, k); });
                auto s_d  = measure_raw([&]{ kern_d<<<grid,BLOCK>>>(d_d_a,   d_d_b,   d_d_r,  n, k); });
                auto s_dd = measure_raw([&]{ kern_dd<<<grid,BLOCK>>>(d_dd_a,  d_dd_b,  d_dd_r, n, k); });
                auto s_fp = measure_raw([&]{ kern_fp<<<grid,BLOCK>>>(d_fp_a,  d_fp_b,  d_fp_r, n, k); });

                double m_f  = mops(total_ops, s_f.mean);
                double m_d  = mops(total_ops, s_d.mean);
                double m_dd = mops(total_ops, s_dd.mean);
                double m_fp = mops(total_ops, s_fp.mean);
                double ratio = (m_dd > 0) ? (m_fp / m_dd) : 0;

                ks.push_back(k);
                ratios.push_back(ratio);

                // CSV (all 4 types)
                std::fprintf(csv_k, "%s,%d,float,%.6f,%.6f,%.1f,\n",
                             op_name, k, s_f.mean, s_f.stddev, m_f);
                std::fprintf(csv_k, "%s,%d,double,%.6f,%.6f,%.1f,\n",
                             op_name, k, s_d.mean, s_d.stddev, m_d);
                std::fprintf(csv_k, "%s,%d,DD,%.6f,%.6f,%.1f,\n",
                             op_name, k, s_dd.mean, s_dd.stddev, m_dd);
                std::fprintf(csv_k, "%s,%d,fp128,%.6f,%.6f,%.1f,%.4f\n",
                             op_name, k, s_fp.mean, s_fp.stddev, m_fp, ratio);

                // Progress (every 50 points + last)
                if ((ki + 1) % 50 == 0 || ki == n_k - 1) {
                    double el = elapsed_s(t_op);
                    double eta = (ki > 0) ? el * (n_k - ki - 1.0) / (ki + 1.0) : 0;
                    std::printf("\r  %s: %d/%d (%.0f%%)  K=%-6d  elapsed %.0fs  ETA ~%.0fs   ",
                                op_name, ki+1, n_k, 100.0*(ki+1)/n_k, k, el, eta);
                    std::fflush(stdout);
                    std::fflush(csv_k);
                }
            }
            double total_op = elapsed_s(t_op);
            std::printf("\r  %s: %d/%d done  (%.0fs = %.1fmin)                              \n",
                        op_name, n_k, n_k, total_op, total_op / 60.0);
        };

        // Run all 3 ops
        run_dense_sweep(0, "add",
            kern_add<aXp::fp128>,       kern_add<baseline::double_double>,
            kern_add<float>,            kern_add<double>,
            d_fp_ba, d_dd_ba, d_f_ba, d_d_ba);

        run_dense_sweep(1, "sub",
            kern_sub<aXp::fp128>,       kern_sub<baseline::double_double>,
            kern_sub<float>,            kern_sub<double>,
            d_fp_ba, d_dd_ba, d_f_ba, d_d_ba);

        run_dense_sweep(2, "mul",
            kern_mul<aXp::fp128>,       kern_mul<baseline::double_double>,
            kern_mul<float>,            kern_mul<double>,
            d_fp_bm, d_dd_bm, d_f_bm, d_d_bm);

        // ---- Summary analysis ----
        std::printf("\n  +----------+-----------------+--------------+------------------+\n");
        std::printf("  | Op       | Plateau ratio   | Transition K*| Peak ratio       |\n");
        std::printf("  +----------+-----------------+--------------+------------------+\n");
        for (int oi = 0; oi < 3; ++oi) {
            OpStats st = analyze_ratios(op_ks[oi], op_ratios[oi]);
            std::printf("  | %-8s | %5.1fx +/- %-5.1f | K ~ %-8d| %5.1fx @ K=%-5d |\n",
                        op_names[oi], st.plateau_mean, st.plateau_sd,
                        st.transition_k, st.max_ratio, st.max_ratio_k);
        }
        std::printf("  +----------+-----------------+--------------+------------------+\n");

        // Write summary to CSV as comment header
        std::fprintf(csv_k, "# Summary: plateau computed from last 50%% of K points\n");
        for (int oi = 0; oi < 3; ++oi) {
            OpStats st = analyze_ratios(op_ks[oi], op_ratios[oi]);
            std::fprintf(csv_k, "# %s: plateau=%.2f+/-%.2f  transition_k=%d  peak=%.2f@K=%d\n",
                         op_names[oi], st.plateau_mean, st.plateau_sd,
                         st.transition_k, st.max_ratio, st.max_ratio_k);
        }
    }

    // ================================================================
    //  EXPERIMENT 2 — GRID SWEEP (fixed K = 100)
    // ================================================================
    {
        const int k = GRID_SWEEP_K;

        std::printf("\nEXPERIMENT 2: GRID SWEEP  (K = %d fixed)\n\n", k);

        auto run_grid_sweep = [&](const char* op_name,
                                  auto kern_fp, auto kern_dd,
                                  auto kern_f, auto kern_d,
                                  auto* d_fp_b, auto* d_dd_b,
                                  auto* d_f_b, auto* d_d_b) {

            std::printf("  --- %s ---\n", op_name);
            std::printf("  %10s | %12s %7s | %12s %7s | %12s %7s | %12s %7s | %8s\n",
                        "N",
                        "float Mops", "+/-%",
                        "double Mops", "+/-%",
                        "DD Mops",     "+/-%",
                        "fp128 Mops",  "+/-%",
                        "fp128/DD");
            std::printf("  -----------+----------------------+----------------------+"
                        "----------------------+----------------------+----------\n");

            for (int ni = 0; ni < N_N; ++ni) {
                int n = N_VALUES[ni];
                int grid = (n + BLOCK - 1) / BLOCK;
                long long total_ops = static_cast<long long>(n) * k;

                auto s_f  = measure([&]{ kern_f<<<grid,BLOCK>>>(d_f_a,  d_f_b,  d_f_r,  n, k); });
                auto s_d  = measure([&]{ kern_d<<<grid,BLOCK>>>(d_d_a,  d_d_b,  d_d_r,  n, k); });
                auto s_dd = measure([&]{ kern_dd<<<grid,BLOCK>>>(d_dd_a, d_dd_b, d_dd_r, n, k); });
                auto s_fp = measure([&]{ kern_fp<<<grid,BLOCK>>>(d_fp_a, d_fp_b, d_fp_r, n, k); });

                double m_f  = mops(total_ops, s_f.mean);
                double m_d  = mops(total_ops, s_d.mean);
                double m_dd = mops(total_ops, s_dd.mean);
                double m_fp = mops(total_ops, s_fp.mean);
                double ratio = (m_dd > 0) ? (m_fp / m_dd) : 0;

                std::printf("  %10d | %10.0f %6.1f%% | %10.0f %6.1f%% | %10.0f %6.1f%% | %10.0f %6.1f%% | %7.1fx\n",
                            n,
                            m_f,  100.0 * s_f.stddev  / s_f.mean,
                            m_d,  100.0 * s_d.stddev  / s_d.mean,
                            m_dd, 100.0 * s_dd.stddev / s_dd.mean,
                            m_fp, 100.0 * s_fp.stddev / s_fp.mean,
                            ratio);

                std::fprintf(csv_grid, "%s,%d,float,%.6f,%.6f,%.1f,\n",
                             op_name, n, s_f.mean, s_f.stddev, m_f);
                std::fprintf(csv_grid, "%s,%d,double,%.6f,%.6f,%.1f,\n",
                             op_name, n, s_d.mean, s_d.stddev, m_d);
                std::fprintf(csv_grid, "%s,%d,DD,%.6f,%.6f,%.1f,\n",
                             op_name, n, s_dd.mean, s_dd.stddev, m_dd);
                std::fprintf(csv_grid, "%s,%d,fp128,%.6f,%.6f,%.1f,%.2f\n",
                             op_name, n, s_fp.mean, s_fp.stddev, m_fp, ratio);
            }
            std::printf("\n");
        };

        run_grid_sweep("add",
                       kern_add<aXp::fp128>,  kern_add<baseline::double_double>,
                       kern_add<float>,       kern_add<double>,
                       d_fp_ba, d_dd_ba, d_f_ba, d_d_ba);

        run_grid_sweep("sub",
                       kern_sub<aXp::fp128>,  kern_sub<baseline::double_double>,
                       kern_sub<float>,       kern_sub<double>,
                       d_fp_ba, d_dd_ba, d_f_ba, d_d_ba);

        run_grid_sweep("mul",
                       kern_mul<aXp::fp128>,  kern_mul<baseline::double_double>,
                       kern_mul<float>,       kern_mul<double>,
                       d_fp_bm, d_dd_bm, d_f_bm, d_d_bm);
    }

    // ================================================================
    // FINAL SUMMARY
    // ================================================================
    double total_s = elapsed_s(t_total);
    std::printf("================================================================\n");
    std::printf("  DONE  Total runtime: %.0fs (%.1f min)\n", total_s, total_s / 60.0);
    std::printf("  OUTPUT FILES:\n");
    std::printf("    gpu_k_sweep.csv    - %d data points (K sweep)\n", n_k * 3 * 4);
    std::printf("    gpu_grid_sweep.csv - %d data points (grid sweep)\n", N_N * 3 * 4);
    std::printf("  PLOT:\n");
    std::printf("    python3 tmp/plot_gpu_scaling.py  (from project root)\n");
    std::printf("================================================================\n");

    std::fclose(csv_k);
    std::fclose(csv_grid);

    // Cleanup
    cudaFree(d_fp_a);  cudaFree(d_fp_ba);  cudaFree(d_fp_bm);  cudaFree(d_fp_r);
    cudaFree(d_dd_a);  cudaFree(d_dd_ba);  cudaFree(d_dd_bm);  cudaFree(d_dd_r);
    cudaFree(d_f_a);   cudaFree(d_f_ba);   cudaFree(d_f_bm);   cudaFree(d_f_r);
    cudaFree(d_d_a);   cudaFree(d_d_ba);   cudaFree(d_d_bm);   cudaFree(d_d_r);
    delete[] h_fp_a;   delete[] h_fp_ba;  delete[] h_fp_bm;
    delete[] h_dd_a;   delete[] h_dd_ba;  delete[] h_dd_bm;
    delete[] h_f_a;    delete[] h_f_ba;   delete[] h_f_bm;
    delete[] h_d_a;    delete[] h_d_ba;   delete[] h_d_bm;

    return 0;
}
