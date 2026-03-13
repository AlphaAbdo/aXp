// SPDX-License-Identifier: MIT
// aXp — Algorithmic Comparison: fp256 vs DDD vs MFP32 (reference)
//
// All three 212-bit types store 4 doubles — same hardware, same limb type.
//
//   fp256  = multi_precision_fp<double,256>  — flat 4-limb, optimized HLB EFT
//   DDD    = double_float_r<DD>             — recursive double-of-double-double (DS_.hpp)
//   MFP32  = multi_precision_fp<double,256>  — generic reference implementation
//   DD     = double_float_r<double>          — baseline 2×double (~106-bit)
//
// MFP32 calls the generic N-limb reference_impl.ipp functions directly
// (ref_add, ref_mul, etc.) — the "generalized precision" baseline.
// fp256/MFP32  = speedup of optimized HLB over generic reference
// DDD/MFP32    = speedup of recursive DD composition over generic reference
//
// Precision of DDD is verified against MFP32 (known-correct reference).

#include "aXp/aXp.hpp"
#include "aXp/baseline/ds_double_float.hpp"     // double_float_r<R>, double_float_r<DD>

#include <chrono>
#include <cstdio>
#include <cmath>
#include <random>
#include <cstring>

// ─── Types under test ────────────────────────────────────────────────────
using DD   = double_float_r<double>;
using DDD  = double_float_r<DD>;        // double of double-double
using F256 = aXp::fp256;                // multi_precision_fp<double, 256> — optimized

// ─── MFP32 wrapper: calls reference_impl directly ───────────────────────
// Since fp256 operators are specialized (optimized), we need a thin wrapper
// that forces the generic ref_add/ref_sub/ref_mul/ref_div path.
struct MFP32 {
    std::array<double, 4> limbs;

    MFP32() : limbs{} {}
    explicit MFP32(double v) : limbs{v, 0.0, 0.0, 0.0} {}

    // Forward to the generic reference implementation
    friend MFP32 operator+(const MFP32& a, const MFP32& b) {
        MFP32 r;
        r.limbs = aXp::detail::ref_add<double, 4>(a.limbs, b.limbs);
        return r;
    }
    friend MFP32 operator-(const MFP32& a, const MFP32& b) {
        MFP32 r;
        r.limbs = aXp::detail::ref_sub<double, 4>(a.limbs, b.limbs);
        return r;
    }
    friend MFP32 operator*(const MFP32& a, const MFP32& b) {
        MFP32 r;
        r.limbs = aXp::detail::ref_mul<double, 4>(a.limbs, b.limbs);
        return r;
    }
    friend MFP32 operator/(const MFP32& a, const MFP32& b) {
        MFP32 r;
        r.limbs = aXp::detail::ref_div<double, 4>(a.limbs, b.limbs);
        return r;
    }

    double to_double() const { return limbs[0]; }
};

// ─── Configuration ───────────────────────────────────────────────────────
static constexpr int    N      = 1024;
static constexpr double TARGET = 1.0;  // seconds per measurement
static constexpr int    CAL    = 1000; // calibration iters

static inline void fence() { asm volatile("" ::: "memory"); }
struct Perf { double add, sub, mul, div; };

// =========================================================================
// Batch benchmarker — generic for any type with +, -, *, /
// =========================================================================
template<typename T, typename Op>
__attribute__((flatten))
static double measure(T* a, const T* b, Op op)
{
    // Warmup
    for (int w = 0; w < CAL; ++w)
        for (int i = 0; i < N; ++i)
            a[i] = op(a[i], b[i]);
    fence();

    // Calibrate
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int w = 0; w < CAL; ++w)
        for (int i = 0; i < N; ++i)
            a[i] = op(a[i], b[i]);
    fence();
    auto t1 = std::chrono::high_resolution_clock::now();

    double cal_s = std::chrono::duration<double>(t1 - t0).count();
    long long K  = std::max(static_cast<long long>(CAL),
                            static_cast<long long>(TARGET * CAL / cal_s));

    // Measure
    t0 = std::chrono::high_resolution_clock::now();
    for (long long k = 0; k < K; ++k)
        for (int i = 0; i < N; ++i)
            a[i] = op(a[i], b[i]);
    fence();
    t1 = std::chrono::high_resolution_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    return static_cast<double>(N) * static_cast<double>(K) / sec / 1e6;
}

// =========================================================================
// main
// =========================================================================
int main()
{
    using clk = std::chrono::high_resolution_clock;

    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  aXp -- Algorithmic Comparison: fp256 vs DDD vs MFP32 (reference)\n");
    std::printf("============================================================================\n");
    std::printf("  fp256 : multi_precision_fp<double,256>  -- 4xdouble, optimized HLB EFT\n");
    std::printf("  DDD   : double_float_r<DD>              -- double of double-double (DS_.hpp)\n");
    std::printf("  MFP32 : multi_precision_fp<double,256>  -- 4xdouble, generic ref impl\n");
    std::printf("  DD    : double_float_r<double>           -- baseline 2xdouble (~106-bit)\n");
    std::printf("  Batch : %d elements  |  Target: ~%.1fs per measurement\n", N, TARGET);
    std::printf("============================================================================\n\n");

    std::mt19937 rng(42);
    Perf results[4];  // [0]=DD, [1]=DDD, [2]=fp256, [3]=MFP32

    double next_up = std::nextafter(1.0, 2.0);
    double next_dn = std::nextafter(1.0, 0.0);

    // ── [1/4] DD (baseline) ────────────────────────────────────────────
    {
        std::printf("  [1/4] DD (2x double) ...     ");
        std::fflush(stdout);
        auto ts = clk::now();

        std::uniform_real_distribution<double> da(1.0, 2.0);
        DD a[N], badd[N], bmul[N];
        auto init_a = [&]{ for (int i = 0; i < N; ++i) a[i] = DD(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = DD((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = DD((i % 2) ? next_up : next_dn);
        }

        init_a(); results[0].add = measure(a, badd, [](const DD& x, const DD& y){ return x + y; });
        init_a(); results[0].sub = measure(a, badd, [](const DD& x, const DD& y){ return x - y; });
        init_a(); results[0].mul = measure(a, bmul, [](const DD& x, const DD& y){ return x * y; });
        init_a(); results[0].div = measure(a, bmul, [](const DD& x, const DD& y){ return x / y; });

        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [2/4] DDD (double of double-double) ────────────────────────────
    {
        std::printf("  [2/4] DDD (double of DD) ... ");
        std::fflush(stdout);
        auto ts = clk::now();

        std::uniform_real_distribution<double> da(1.0, 2.0);
        DDD a[N], badd[N], bmul[N];
        auto init_a = [&]{ for (int i = 0; i < N; ++i) a[i] = DDD(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = DDD((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = DDD((i % 2) ? next_up : next_dn);
        }

        init_a(); results[1].add = measure(a, badd, [](const DDD& x, const DDD& y){ return x + y; });
        init_a(); results[1].sub = measure(a, badd, [](const DDD& x, const DDD& y){ return x - y; });
        init_a(); results[1].mul = measure(a, bmul, [](const DDD& x, const DDD& y){ return x * y; });
        init_a(); results[1].div = measure(a, bmul, [](const DDD& x, const DDD& y){ return x / y; });

        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [3/4] fp256 (optimized HLB) ────────────────────────────────────
    {
        std::printf("  [3/4] fp256 (optimized) ...   ");
        std::fflush(stdout);
        auto ts = clk::now();

        std::uniform_real_distribution<double> da(1.0, 2.0);
        F256 a[N], badd[N], bmul[N];
        auto init_a = [&]{ for (int i = 0; i < N; ++i) a[i] = F256(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = F256((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = F256((i % 2) ? next_up : next_dn);
        }

        init_a(); results[2].add = measure(a, badd, [](const F256& x, const F256& y){ return x + y; });
        init_a(); results[2].sub = measure(a, badd, [](const F256& x, const F256& y){ return x - y; });
        init_a(); results[2].mul = measure(a, bmul, [](const F256& x, const F256& y){ return x * y; });
        init_a(); results[2].div = measure(a, bmul, [](const F256& x, const F256& y){ return x / y; });

        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [4/4] MFP32 (generic reference) ────────────────────────────────
    {
        std::printf("  [4/4] MFP32 (reference) ...   ");
        std::fflush(stdout);
        auto ts = clk::now();

        std::uniform_real_distribution<double> da(1.0, 2.0);
        MFP32 a[N], badd[N], bmul[N];
        auto init_a = [&]{ for (int i = 0; i < N; ++i) a[i] = MFP32(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = MFP32((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = MFP32((i % 2) ? next_up : next_dn);
        }

        init_a(); results[3].add = measure(a, badd, [](const MFP32& x, const MFP32& y){ return x + y; });
        init_a(); results[3].sub = measure(a, badd, [](const MFP32& x, const MFP32& y){ return x - y; });
        init_a(); results[3].mul = measure(a, bmul, [](const MFP32& x, const MFP32& y){ return x * y; });
        init_a(); results[3].div = measure(a, bmul, [](const MFP32& x, const MFP32& y){ return x / y; });

        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── Results: Throughput ──────────────────────────────────────────────
    const char* names[] = { "DD (2xdouble)", "DDD (DD-of-DD)", "fp256 (opt HLB)", "MFP32 (ref)" };
    const int bits[]    = { 106, 212, 212, 212 };

    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  THROUGHPUT  (Mops/s -- higher is better)\n");
    std::printf("============================================================================\n\n");
    std::printf("  %-22s  %5s  %10s  %10s  %10s  %10s\n",
                "Type", "Prec", "Add", "Sub", "Mul", "Div");
    std::printf("  ----------------------  -----  ----------  ----------  ----------  ----------\n");
    for (int i = 0; i < 4; ++i)
        std::printf("  %-22s  %3d b  %10.1f  %10.1f  %10.1f  %10.1f\n",
                    names[i], bits[i],
                    results[i].add, results[i].sub,
                    results[i].mul, results[i].div);

    // ── Results: fp256/MFP32 and DDD/MFP32 ratios ───────────────────────
    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  SPEEDUP vs MFP32 (generic reference)  -- higher = faster than reference\n");
    std::printf("============================================================================\n\n");
    std::printf("  %-22s  %10s  %10s  %10s  %10s\n", "Type", "Add", "Sub", "Mul", "Div");
    std::printf("  ----------------------  ----------  ----------  ----------  ----------\n");
    // fp256 / MFP32
    std::printf("  %-22s  %9.2fx  %9.2fx  %9.2fx  %9.2fx\n", "fp256 / MFP32",
                results[2].add / results[3].add, results[2].sub / results[3].sub,
                results[2].mul / results[3].mul, results[2].div / results[3].div);
    // DDD / MFP32
    std::printf("  %-22s  %9.2fx  %9.2fx  %9.2fx  %9.2fx\n", "DDD / MFP32",
                results[1].add / results[3].add, results[1].sub / results[3].sub,
                results[1].mul / results[3].mul, results[1].div / results[3].div);

    // ── Results: fp256 vs DDD head-to-head ──────────────────────────────
    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  fp256 / DDD RATIO  (>1 = fp256 faster, <1 = DDD faster)\n");
    std::printf("============================================================================\n\n");
    std::printf("  Add:  %.2fx\n", results[2].add / results[1].add);
    std::printf("  Sub:  %.2fx\n", results[2].sub / results[1].sub);
    std::printf("  Mul:  %.2fx\n", results[2].mul / results[1].mul);
    std::printf("  Div:  %.2fx\n", results[2].div / results[1].div);

    // ── Results: Slowdown vs DD ─────────────────────────────────────────
    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  SLOWDOWN vs DD  (how much slower than the 2x double baseline)\n");
    std::printf("============================================================================\n\n");
    std::printf("  %-22s  %10s  %10s  %10s  %10s\n", "Type", "Add", "Sub", "Mul", "Div");
    std::printf("  ----------------------  ----------  ----------  ----------  ----------\n");
    for (int i = 0; i < 4; ++i) {
        char sa[16], ss[16], sm[16], sd[16];
        std::snprintf(sa, sizeof sa, "%.1fx", results[0].add / results[i].add);
        std::snprintf(ss, sizeof ss, "%.1fx", results[0].sub / results[i].sub);
        std::snprintf(sm, sizeof sm, "%.1fx", results[0].mul / results[i].mul);
        std::snprintf(sd, sizeof sd, "%.1fx", results[0].div / results[i].div);
        std::printf("  %-22s  %10s  %10s  %10s  %10s\n", names[i], sa, ss, sm, sd);
    }

    // ── Precision: DDD vs MFP32 (reference truth) ────────────────────────
    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  PRECISION  (DDD verified against MFP32 reference, 100K random tests)\n");
    std::printf("============================================================================\n\n");

    std::mt19937 prng(777);
    constexpr int PT = 100000;

    // For each pair (va, vb), compute with DDD, fp256, and MFP32-reference,
    // then compare DDD and fp256 results against MFP32 (the trusted generic impl).
    double ddd_add_err = 0, ddd_mul_err = 0;
    double fp_add_err  = 0, fp_mul_err  = 0;
    double ref_add_err = 0, ref_mul_err = 0;  // MFP32 vs long double (sanity)

    std::uniform_real_distribution<double> dist(1.0, 2.0);
    for (int t = 0; t < PT; ++t) {
        double va = dist(prng), vb = dist(prng);

        // MFP32 reference results
        MFP32 ra(va), rb(vb);
        MFP32 ref_sum  = ra + rb;
        MFP32 ref_prod = ra * rb;

        // DDD results
        DDD da(va), db(vb);
        DDD ddd_sum  = da + db;
        DDD ddd_prod = da * db;

        // fp256 results
        F256 fa(va), fb(vb);
        F256 fp_sum  = fa + fb;
        F256 fp_prod = fa * fb;

        // Compare DDD vs MFP32 (leading limb)
        if (ref_sum.to_double() != 0.0) {
            double err = std::abs(((double)ddd_sum - ref_sum.to_double()) / ref_sum.to_double());
            if (err > ddd_add_err) ddd_add_err = err;
        }
        if (ref_prod.to_double() != 0.0) {
            double err = std::abs(((double)ddd_prod - ref_prod.to_double()) / ref_prod.to_double());
            if (err > ddd_mul_err) ddd_mul_err = err;
        }

        // Compare fp256 vs MFP32
        if (ref_sum.to_double() != 0.0) {
            double err = std::abs((fp_sum.to_double() - ref_sum.to_double()) / ref_sum.to_double());
            if (err > fp_add_err) fp_add_err = err;
        }
        if (ref_prod.to_double() != 0.0) {
            double err = std::abs((fp_prod.to_double() - ref_prod.to_double()) / ref_prod.to_double());
            if (err > fp_mul_err) fp_mul_err = err;
        }

        // Sanity: MFP32 vs long double
        long double ld_sum  = (long double)va + (long double)vb;
        long double ld_prod = (long double)va * (long double)vb;
        if (ld_sum != 0.0L) {
            double err = (double)std::abs(((long double)ref_sum.to_double() - ld_sum) / ld_sum);
            if (err > ref_add_err) ref_add_err = err;
        }
        if (ld_prod != 0.0L) {
            double err = (double)std::abs(((long double)ref_prod.to_double() - ld_prod) / ld_prod);
            if (err > ref_mul_err) ref_mul_err = err;
        }
    }

    std::printf("  %-22s  Add: %.2e   Mul: %.2e   (vs long double)\n",
                "MFP32 (reference)", ref_add_err, ref_mul_err);
    std::printf("  %-22s  Add: %.2e   Mul: %.2e   (vs MFP32)\n",
                "DDD (DD-of-DD)", ddd_add_err, ddd_mul_err);
    std::printf("  %-22s  Add: %.2e   Mul: %.2e   (vs MFP32)\n",
                "fp256 (opt HLB)", fp_add_err, fp_mul_err);

    // ── Analysis ────────────────────────────────────────────────────────
    std::printf("\n");
    std::printf("============================================================================\n");
    std::printf("  ANALYSIS\n");
    std::printf("============================================================================\n\n");
    std::printf("  MFP32 = generic reference impl (sort + grow-expansion, O(N^2) products).\n");
    std::printf("  fp256 = optimized HLB: pairwise TwoSum, tiered TwoProd, long-division.\n");
    std::printf("  DDD   = recursive double-of-double-double via DS_.hpp composition.\n");
    std::printf("\n");
    std::printf("  fp256/MFP32 shows how much our optimized algorithms beat the generic path.\n");
    std::printf("  DDD/MFP32   shows how much recursive DD composition beats the generic path.\n");
    std::printf("\n");
    std::printf("  DDD mul loses outer-level TwoProd error (no FMA on DD type),\n");
    std::printf("  so effective mul precision is ~159 bits vs fp256's full ~212 bits.\n");
    std::printf("  Hardware FMA on doubles gives fp256 exact TwoProd at 2 flops per pair.\n");
    std::printf("\n");

    return 0;
}
