// SPDX-License-Identifier: MIT
// aXp — GPU Precision Distribution Analysis
//
// PURPOSE:
//   Measures HOW fp128 behaves across different operation scales and
//   operand complexities on GPU. Reports precision distribution
//   (correct bits histogram) to reveal:
//     1. How many bits fp128 actually delivers per operation.
//     2. Whether precision degrades under chained arithmetic.
//     3. Distribution shape: are results clustered near 96-bit or spread?
//     4. How operand complexity (trivial vs hard) affects GPU precision.
//
// METHODOLOGY:
//   - Allocate arrays of fp128 with tiered operand complexity.
//   - Run GPU kernels: single op, 10-chain, 100-chain, 1000-chain.
//   - Copy results to host, compare against MPFR 512-bit ground truth.
//   - Also compare GPU fp128 vs CPU fp128 to detect GPU-specific drift.
//   - Report: histogram of correct bits, min/avg/max, % catastrophic.

#include "aXp/core/types.hpp"
#include "aXp/math/functions128.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <algorithm>
#include <limits>
#include <mpfr.h>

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
// Config
// =========================================================================
static constexpr int N     = 65536;     // threads per kernel
static constexpr int BLOCK = 256;
static constexpr int GRID  = N / BLOCK;

// Chain depths to test
static constexpr int K_VALUES[] = { 1, 10, 100, 1000 };
static constexpr int N_K = sizeof(K_VALUES) / sizeof(K_VALUES[0]);

// =========================================================================
// Host: multi-limb operand generation
// =========================================================================
static aXp::fp128 make_trivial(float v) {
    return aXp::fp128(v);
}

static aXp::fp128 make_multi(std::mt19937& rng, float base) {
    aXp::fp128 result(static_cast<double>(base));
    std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
    for (int i = 1; i < 4; ++i) {
        result.limbs[i] += noise(rng) * std::abs(result.limbs[0]) *
            std::pow(std::numeric_limits<float>::epsilon(), static_cast<float>(i));
    }
    result.renormalize();
    return result;
}

static aXp::fp128 make_hard(std::mt19937& rng) {
    auto a = make_multi(rng, std::uniform_real_distribution<float>(-1e5f, 1e5f)(rng));
    auto b = make_multi(rng, std::uniform_real_distribution<float>(-1e5f, 1e5f)(rng));
    auto result = a * b + make_multi(rng, std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng));
    result.renormalize();
    return result;
}

// =========================================================================
// GPU kernels: chained arithmetic with runtime K
// =========================================================================
__global__ void chain_add(const aXp::fp128* __restrict__ a,
                          const aXp::fp128* __restrict__ b,
                          aXp::fp128* __restrict__ out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    aXp::fp128 acc = a[i], step = b[i];
    #pragma unroll 1
    for (int j = 0; j < k; ++j) acc = acc + step;
    out[i] = acc;
}

__global__ void chain_mul(const aXp::fp128* __restrict__ a,
                          const aXp::fp128* __restrict__ b,
                          aXp::fp128* __restrict__ out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    aXp::fp128 acc = a[i], factor = b[i];
    #pragma unroll 1
    for (int j = 0; j < k; ++j) acc = acc * factor;
    out[i] = acc;
}

__global__ void chain_mixed(const aXp::fp128* __restrict__ a,
                            const aXp::fp128* __restrict__ b,
                            aXp::fp128* __restrict__ out, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    aXp::fp128 acc = a[i], operand = b[i];
    #pragma unroll 1
    for (int j = 0; j < k; ++j) {
        if (j % 3 == 0) acc = acc + operand;
        else if (j % 3 == 1) acc = acc - operand;
        else acc = acc * operand;
    }
    out[i] = acc;
}

// =========================================================================
// Precision measurement (host-side)
// =========================================================================

/// Compute correct bits between GPU result and CPU reference.
/// Returns -log2(|gpu - cpu| / |cpu|), capped at 999 for exact matches.
static double correct_bits(const aXp::fp128& gpu, const aXp::fp128& cpu) {
    double gv = 0, cv = 0;
    for (int i = 3; i >= 0; --i) {
        gv += static_cast<double>(gpu.limbs[i]);
        cv += static_cast<double>(cpu.limbs[i]);
    }
    if (cv == 0.0 && gv == 0.0) return 999.0;
    if (cv == 0.0) return 0.0;
    double rel = std::abs((gv - cv) / cv);
    if (rel == 0.0) return 999.0;
    return -std::log2(rel);
}

struct DistStats {
    double min_bits = 999.0;
    double max_bits = 0.0;
    double sum_bits = 0.0;
    int count = 0;
    int exact = 0;       // 0 error
    int catastrophic = 0; // < 80 bits (lost >16 of 96 bits)
    int histogram[10] = {}; // [0]:<10b, [1]:10-20, ..., [8]:80-90, [9]:90+

    void add(double bits) {
        ++count;
        if (bits >= 500.0) { ++exact; bits = 96.0; }
        min_bits = std::min(min_bits, bits);
        max_bits = std::max(max_bits, bits);
        sum_bits += bits;
        if (bits < 80.0) ++catastrophic;

        int bucket = static_cast<int>(bits / 10.0);
        bucket = std::clamp(bucket, 0, 9);
        ++histogram[bucket];
    }

    void print(const char* label) const {
        double avg = count > 0 ? sum_bits / count : 0.0;
        std::printf("    %-30s  n=%d  min=%.1f  avg=%.1f  max=%.1f  exact=%d  catastrophic=%d\n",
                    label, count, min_bits, avg, max_bits, exact, catastrophic);

        // Histogram
        std::printf("      bits distribution: ");
        const char* labels[] = {"<10","10-20","20-30","30-40","40-50",
                                "50-60","60-70","70-80","80-90","90+"};
        for (int i = 0; i < 10; ++i) {
            if (histogram[i] > 0)
                std::printf("[%s]=%d ", labels[i], histogram[i]);
        }
        std::printf("\n");
    }
};

// =========================================================================
// MPFR ground truth (host-side precision oracle)
// =========================================================================
static constexpr int MPFR_PREC  = 512;
static constexpr int N_VALIDATE = 4096;  // MPFR-validate this many per config

enum ChainOp { CHAIN_ADD, CHAIN_MUL, CHAIN_MIXED };

/// Convert fp128 (sum of 4 non-overlapping floats) to MPFR.
/// float -> double is exact; MPFR addition at 512 bits is exact for these magnitudes.
static void fp128_to_mpfr(mpfr_t dest, const aXp::fp128& src) {
    mpfr_set_d(dest, 0.0, MPFR_RNDN);
    mpfr_t tmp;
    mpfr_init2(tmp, MPFR_PREC);
    for (int i = 3; i >= 0; --i) {
        mpfr_set_d(tmp, static_cast<double>(src.limbs[i]), MPFR_RNDN);
        mpfr_add(dest, dest, tmp, MPFR_RNDN);
    }
    mpfr_clear(tmp);
}

/// Correct bits = -log2(|fp128_result - mpfr_truth| / |mpfr_truth|).
static double correct_bits_vs_mpfr(const aXp::fp128& result, mpfr_t truth) {
    mpfr_t r, diff, abs_t;
    mpfr_init2(r, MPFR_PREC);
    mpfr_init2(diff, MPFR_PREC);
    mpfr_init2(abs_t, MPFR_PREC);

    fp128_to_mpfr(r, result);
    mpfr_sub(diff, r, truth, MPFR_RNDN);

    if (mpfr_zero_p(truth)) {
        double d = mpfr_zero_p(diff) ? 999.0 : 0.0;
        mpfr_clear(r); mpfr_clear(diff); mpfr_clear(abs_t);
        return d;
    }

    mpfr_abs(diff, diff, MPFR_RNDN);
    mpfr_abs(abs_t, truth, MPFR_RNDN);
    mpfr_div(diff, diff, abs_t, MPFR_RNDN);

    if (mpfr_zero_p(diff)) {
        mpfr_clear(r); mpfr_clear(diff); mpfr_clear(abs_t);
        return 999.0;
    }

    double rel = mpfr_get_d(diff, MPFR_RNDN);
    mpfr_clear(r); mpfr_clear(diff); mpfr_clear(abs_t);
    if (rel <= 0.0) return 999.0;
    return -std::log2(rel);
}

/// Replay arithmetic chain at MPFR precision (ground truth oracle).
static void replay_chain_mpfr(mpfr_t result,
                               const aXp::fp128& a, const aXp::fp128& b,
                               int k, ChainOp op)
{
    mpfr_t acc, step;
    mpfr_init2(acc, MPFR_PREC);
    mpfr_init2(step, MPFR_PREC);
    fp128_to_mpfr(acc, a);
    fp128_to_mpfr(step, b);

    for (int j = 0; j < k; ++j) {
        switch (op) {
        case CHAIN_ADD:   mpfr_add(acc, acc, step, MPFR_RNDN); break;
        case CHAIN_MUL:   mpfr_mul(acc, acc, step, MPFR_RNDN); break;
        case CHAIN_MIXED:
            if (j % 3 == 0)      mpfr_add(acc, acc, step, MPFR_RNDN);
            else if (j % 3 == 1) mpfr_sub(acc, acc, step, MPFR_RNDN);
            else                  mpfr_mul(acc, acc, step, MPFR_RNDN);
            break;
        }
    }
    mpfr_set(result, acc, MPFR_RNDN);
    mpfr_clear(acc);
    mpfr_clear(step);
}

/// Replay arithmetic chain with fp128 on host (for GPU-vs-CPU comparison).
static aXp::fp128 replay_chain_fp128(const aXp::fp128& a, const aXp::fp128& b,
                                      int k, ChainOp op)
{
    aXp::fp128 acc = a;
    for (int j = 0; j < k; ++j) {
        switch (op) {
        case CHAIN_ADD:   acc = acc + b; break;
        case CHAIN_MUL:   acc = acc * b; break;
        case CHAIN_MIXED:
            if (j % 3 == 0)      acc = acc + b;
            else if (j % 3 == 1) acc = acc - b;
            else                  acc = acc * b;
            break;
        }
    }
    return acc;
}

// =========================================================================
// Run one distribution analysis (MPFR ground truth)
// =========================================================================
template<typename KernelFn>
static void analyze_distribution(const char* name,
                                 KernelFn kern_fn,
                                 ChainOp op_type,
                                 aXp::fp128* h_a, aXp::fp128* h_b,
                                 aXp::fp128* h_out,
                                 aXp::fp128* d_a, aXp::fp128* d_b,
                                 aXp::fp128* d_out)
{
    std::printf("  ── %s (MPFR %d-bit, %d samples) ──\n",
                name, MPFR_PREC, N_VALIDATE);

    // Upload operands
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));

    for (int ki = 0; ki < N_K; ++ki) {
        int k = K_VALUES[ki];

        // GPU compute (full N threads for realistic GPU behavior)
        kern_fn(d_a, d_b, d_out, N, k);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));

        // Validate subset against MPFR ground truth
        DistStats gpu_vs_mpfr, cpu_vs_mpfr, gpu_vs_cpu;
        mpfr_t truth;
        mpfr_init2(truth, MPFR_PREC);

        int nv = std::min(N, N_VALIDATE);
        for (int i = 0; i < nv; ++i) {
            // Ground truth: replay chain in MPFR at 512 bits
            replay_chain_mpfr(truth, h_a[i], h_b[i], k, op_type);

            // GPU fp128 result vs MPFR
            double gb = correct_bits_vs_mpfr(h_out[i], truth);
            gpu_vs_mpfr.add(gb);

            // CPU fp128 chain (same arithmetic, host-side) vs MPFR
            aXp::fp128 cpu_result = replay_chain_fp128(h_a[i], h_b[i], k, op_type);
            double cb = correct_bits_vs_mpfr(cpu_result, truth);
            cpu_vs_mpfr.add(cb);

            // GPU vs CPU fp128 (bit-level agreement)
            double gc = correct_bits(h_out[i], cpu_result);
            gpu_vs_cpu.add(gc);
        }
        mpfr_clear(truth);

        char label[80];
        std::snprintf(label, sizeof(label), "K=%-4d GPU vs MPFR", k);
        gpu_vs_mpfr.print(label);
        std::snprintf(label, sizeof(label), "K=%-4d CPU vs MPFR", k);
        cpu_vs_mpfr.print(label);
        std::snprintf(label, sizeof(label), "K=%-4d GPU vs CPU ", k);
        gpu_vs_cpu.print(label);
    }
    std::printf("\n");
}

// =========================================================================
// GPU vs CPU bit-exactness per tier
// =========================================================================
static void analyze_gpu_vs_cpu(const char* tier_name,
                               aXp::fp128* h_a, aXp::fp128* h_b,
                               aXp::fp128* h_out,
                               aXp::fp128* d_a, aXp::fp128* d_b,
                               aXp::fp128* d_out)
{
    std::printf("  ── GPU vs CPU: %s operands ──\n", tier_name);

    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));

    // Single-op add
    chain_add<<<GRID, BLOCK>>>(d_a, d_b, d_out, N, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));

    int mismatches = 0;
    double max_err = 0;
    DistStats bits_stats;

    for (int i = 0; i < N; ++i) {
        aXp::fp128 cpu_result = h_a[i] + h_b[i];
        double cb = correct_bits(h_out[i], cpu_result);
        bits_stats.add(cb);
        if (!(h_out[i] == cpu_result)) ++mismatches;

        double gv = h_out[i].to_double(), cv = cpu_result.to_double();
        double denom = std::max(std::abs(gv), std::abs(cv));
        if (denom > 0) {
            double err = std::abs(gv - cv) / denom;
            max_err = std::max(max_err, err);
        }
    }

    std::printf("    add: bit-mismatches=%d/%d  max_rel_err=%.2e\n", mismatches, N, max_err);
    bits_stats.print("add precision");

    // Single-op mul
    chain_mul<<<GRID, BLOCK>>>(d_a, d_b, d_out, N, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));

    mismatches = 0; max_err = 0;
    DistStats mul_stats;

    for (int i = 0; i < N; ++i) {
        aXp::fp128 cpu_result = h_a[i] * h_b[i];
        double cb = correct_bits(h_out[i], cpu_result);
        mul_stats.add(cb);
        if (!(h_out[i] == cpu_result)) ++mismatches;

        double gv = h_out[i].to_double(), cv = cpu_result.to_double();
        double denom = std::max(std::abs(gv), std::abs(cv));
        if (denom > 0) {
            double err = std::abs(gv - cv) / denom;
            max_err = std::max(max_err, err);
        }
    }

    std::printf("    mul: bit-mismatches=%d/%d  max_rel_err=%.2e\n", mismatches, N, max_err);
    mul_stats.print("mul precision");
    std::printf("\n");
}

// =========================================================================
// Main
// =========================================================================
int main()
{
    // Device info
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    std::printf("================================================================\n");
    std::printf("aXp — GPU Precision Distribution Analysis\n");
    std::printf("================================================================\n");
    std::printf("  Device: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("  Threads: %d  |  Block: %d  |  Grid: %d\n", N, BLOCK, GRID);
    std::printf("  Chain depths: ");
    for (int i = 0; i < N_K; ++i) std::printf("%d%s", K_VALUES[i], i < N_K-1 ? ", " : "\n");
    std::printf("================================================================\n\n");

    // ── Allocate ──────────────────────────────────────────────────────
    auto* h_a      = new aXp::fp128[N];
    auto* h_b      = new aXp::fp128[N];
    auto* h_out    = new aXp::fp128[N];

    aXp::fp128 *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a,   N * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_b,   N * sizeof(aXp::fp128)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(aXp::fp128)));

    std::mt19937 rng(42);

    // ================================================================
    // PART 1: GPU vs CPU PRECISION PER OPERAND TIER
    // ================================================================
    std::printf("━━━━━━━━━━━ PART 1: GPU vs CPU PRECISION (per tier) ━━━━━━━━━━━\n\n");

    // Tier 1: Trivial operands (from_float, 1 active limb)
    {
        std::uniform_real_distribution<float> dist(-1e5f, 1e5f);
        for (int i = 0; i < N; ++i) {
            h_a[i] = make_trivial(dist(rng));
            h_b[i] = make_trivial(dist(rng) * 1e-5f);
        }
        analyze_gpu_vs_cpu("Tier 1 (trivial)", h_a, h_b, h_out, d_a, d_b, d_out);
    }

    // Tier 2: Multi-limb operands (2-4 active limbs)
    {
        std::uniform_real_distribution<float> dist(-1e5f, 1e5f);
        for (int i = 0; i < N; ++i) {
            h_a[i] = make_multi(rng, dist(rng));
            h_b[i] = make_multi(rng, dist(rng) * 1e-5f);
        }
        analyze_gpu_vs_cpu("Tier 2 (multi-limb)", h_a, h_b, h_out, d_a, d_b, d_out);
    }

    // Tier 3: Hard operands (products of multi-limb, all 4 limbs active)
    {
        for (int i = 0; i < N; ++i) {
            h_a[i] = make_hard(rng);
            // b: small multi-limb step (for add chains that don't overflow)
            h_b[i] = make_multi(rng,
                std::uniform_real_distribution<float>(-1e-3f, 1e-3f)(rng));
        }
        analyze_gpu_vs_cpu("Tier 3 (hard)", h_a, h_b, h_out, d_a, d_b, d_out);
    }

    // ================================================================
    // PART 2: PRECISION vs CHAIN DEPTH (MPFR ground truth)
    // ================================================================
    std::printf("━━━━━━━━━━━ PART 2: PRECISION vs CHAIN DEPTH (MPFR) ━━━━━━━━━━━\n\n");

    // Multi-limb operands, add chain
    {
        std::uniform_real_distribution<float> dist(-1e3f, 1e3f);
        for (int i = 0; i < N; ++i) {
            h_a[i] = make_multi(rng, dist(rng));
            h_b[i] = make_multi(rng,
                std::uniform_real_distribution<float>(-1e-5f, 1e-5f)(rng));
        }
        analyze_distribution("Add chain (multi-limb)",
            [](aXp::fp128* da, aXp::fp128* db, aXp::fp128* dout, int n, int k) {
                chain_add<<<GRID, BLOCK>>>(da, db, dout, n, k);
            },
            CHAIN_ADD,
            h_a, h_b, h_out, d_a, d_b, d_out);
    }

    // Multi-limb operands, mul chain (factor near 1.0)
    {
        std::uniform_real_distribution<float> dist(-1e3f, 1e3f);
        for (int i = 0; i < N; ++i) {
            h_a[i] = make_multi(rng, dist(rng));
            // Factor near 1.0 to prevent overflow/underflow
            float f = 1.0f + std::uniform_real_distribution<float>(-1e-6f, 1e-6f)(rng);
            h_b[i] = make_multi(rng, f);
        }
        analyze_distribution("Mul chain (near-1 factor)",
            [](aXp::fp128* da, aXp::fp128* db, aXp::fp128* dout, int n, int k) {
                chain_mul<<<GRID, BLOCK>>>(da, db, dout, n, k);
            },
            CHAIN_MUL,
            h_a, h_b, h_out, d_a, d_b, d_out);
    }

    // Mixed op chain
    {
        std::uniform_real_distribution<float> dist(-1e3f, 1e3f);
        for (int i = 0; i < N; ++i) {
            h_a[i] = make_multi(rng, dist(rng));
            h_b[i] = make_multi(rng,
                std::uniform_real_distribution<float>(0.99f, 1.01f)(rng));
        }
        analyze_distribution("Mixed chain (add/sub/mul)",
            [](aXp::fp128* da, aXp::fp128* db, aXp::fp128* dout, int n, int k) {
                chain_mixed<<<GRID, BLOCK>>>(da, db, dout, n, k);
            },
            CHAIN_MIXED,
            h_a, h_b, h_out, d_a, d_b, d_out);
    }

    // ================================================================
    // PART 3: OPERAND COMPLEXITY PROFILE
    // ================================================================
    std::printf("━━━━━━━━━━━ PART 3: OPERAND COMPLEXITY PROFILE ━━━━━━━━━━━\n\n");

    // Profile how many active limbs each tier actually produces
    auto profile_tier = [](const char* name, aXp::fp128* arr, int n) {
        int limb_hist[5] = {};
        for (int i = 0; i < n; ++i) {
            int active = 0;
            for (int j = 0; j < 4; ++j)
                if (arr[i].limbs[j] != 0.0f) ++active;
            ++limb_hist[active];
        }
        std::printf("    %-20s  ", name);
        for (int j = 0; j <= 4; ++j)
            if (limb_hist[j] > 0)
                std::printf("%d-limb: %d (%.0f%%)  ", j,
                           limb_hist[j], 100.0 * limb_hist[j] / n);
        std::printf("\n");
    };

    // Generate fresh arrays for profiling
    std::uniform_real_distribution<float> dist(-1e5f, 1e5f);
    for (int i = 0; i < N; ++i) h_a[i] = make_trivial(dist(rng));
    profile_tier("Trivial (from_float)", h_a, N);

    for (int i = 0; i < N; ++i) h_a[i] = make_multi(rng, dist(rng));
    profile_tier("Multi-limb (noise)", h_a, N);

    for (int i = 0; i < N; ++i) h_a[i] = make_hard(rng);
    profile_tier("Hard (products)", h_a, N);

    // After K=100 add chain
    for (int i = 0; i < N; ++i) {
        h_a[i] = make_multi(rng, dist(rng));
        h_b[i] = make_multi(rng,
            std::uniform_real_distribution<float>(-1e-3f, 1e-3f)(rng));
    }
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(aXp::fp128), cudaMemcpyHostToDevice));
    chain_add<<<GRID, BLOCK>>>(d_a, d_b, d_out, N, 100);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));
    profile_tier("After K=100 add chain", h_out, N);

    chain_add<<<GRID, BLOCK>>>(d_a, d_b, d_out, N, 1000);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(aXp::fp128), cudaMemcpyDeviceToHost));
    profile_tier("After K=1000 add chain", h_out, N);

    std::printf("\n");

    // ================================================================
    // SUMMARY
    // ================================================================
    std::printf("================================================================\n");
    std::printf("  ANALYSIS NOTES\n");
    std::printf("================================================================\n");
    std::printf("  fp128 theoretical max: ~96 bits (4 x 24-bit float mantissa)\n");
    std::printf("  Part 1: GPU vs CPU — tests nvcc/g++ FP behavioral parity.\n");
    std::printf("  Part 2: fp128 vs MPFR %d-bit — measures actual correct bits.\n", MPFR_PREC);
    std::printf("    Expected: ~96 bits for K=1, gradually less for larger K.\n");
    std::printf("    (Each EFT op loses up to ~1 ULP; after K ops: ~96-log2(K) bits)\n");
    std::printf("    Correct bits = -log2(|fp128 - MPFR| / |MPFR|)\n");
    std::printf("  Part 3: Limb activity profile — confirms operand diversity.\n");
    std::printf("  catastrophic = <80 correct bits (>16 bits lost).\n");
    std::printf("================================================================\n");

    // Cleanup
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    delete[] h_a; delete[] h_b; delete[] h_out;

    return 0;
}
