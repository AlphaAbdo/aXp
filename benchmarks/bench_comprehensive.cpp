// SPDX-License-Identifier: MIT
// aXp — Unified CPU Performance Benchmark
//
// 8 types × 4 ops.  Auto-calibrated ~1s per datapoint.
//
//   float            24-bit   hardware scalar
//   double           53-bit   hardware scalar
//   DD  (2×dbl)     ~106-bit  double-double (DS_.hpp)
//   aXp fp128        ~96-bit  4×float,  optimized flat-limb EFT
//   aXp fp128v       ~96-bit  4×float,  8-wide AVX2 SIMD
//   aXp fp256       ~212-bit  4×double, optimized flat-limb EFT
//   aXp fp256v      ~212-bit  4×double, 4-wide AVX2 SIMD
//   DDD (DD²)       ~212-bit  double-of-DD recursive (DS_.hpp)

#include "aXp/aXp.hpp"
#include "aXp/baseline/ds_double_float.hpp"

#include <chrono>
#include <cstdio>
#include <cmath>
#include <random>
#include <array>

// ─── Type aliases ────────────────────────────────────────────────────────
using DD   = double_float_r<double>;
using DDD  = double_float_r<DD>;
using F128 = aXp::fp128;
using V128 = aXp::fp128v;
using F256 = aXp::fp256;
using V256 = aXp::fp256v;

// ─── Configuration ───────────────────────────────────────────────────────
static constexpr int    N       = 1024;   // batch (must be divisible by 8)
static constexpr double TARGET  = 1.0;    // ~1s per datapoint
static constexpr int    CAL     = 1000;   // calibration iters
static constexpr int    REPEATS = 5;      // measurement repetitions for σ

static inline void fence() { asm volatile("" ::: "memory"); }

// ─── Result storage ────────────────────────────────────────────────────────────────────
struct Stat { double mean, sigma; };
struct Perf { Stat add, sub, mul, div; };

static constexpr int NTYPES = 8;
enum Ty : int { FLOAT=0, DOUBLE, DD_T, FP128, FP128V, FP256, FP256V, DDD_T };

static const char* tname[NTYPES] = {
    "float", "double", "DD (2x dbl)",
    "aXp fp128", "aXp fp128v (x8)",
    "aXp fp256", "aXp fp256v (x4)",
    "DDD (DD-of-DD)"
};
static const int tbits[NTYPES]  = { 24, 53, 106, 96, 96, 212, 212, 212 };
static const int tbytes[NTYPES] = {  4,  8,  16, 16, 16,  32,  32,  32 };

// =========================================================================
// Scalar benchmark — auto-calibrated, returns mean ± σ (Mops/s)
// =========================================================================
template<typename T, typename Op>
__attribute__((flatten))
static Stat measure(T* a, const T* b, Op op)
{
    for (int w = 0; w < CAL; ++w)
        for (int i = 0; i < N; ++i)
            a[i] = op(a[i], b[i]);
    fence();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int w = 0; w < CAL; ++w)
        for (int i = 0; i < N; ++i)
            a[i] = op(a[i], b[i]);
    fence();
    auto t1 = std::chrono::high_resolution_clock::now();

    double cal_s = std::chrono::duration<double>(t1 - t0).count();
    long long K  = std::max(static_cast<long long>(CAL),
                            static_cast<long long>(TARGET * CAL / cal_s));

    double samples[REPEATS];
    for (int r = 0; r < REPEATS; ++r) {
        t0 = std::chrono::high_resolution_clock::now();
        for (long long k = 0; k < K; ++k)
            for (int i = 0; i < N; ++i)
                a[i] = op(a[i], b[i]);
        fence();
        t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        samples[r] = static_cast<double>(N) * static_cast<double>(K) / sec / 1e6;
    }

    double sum = 0, sum2 = 0;
    for (int r = 0; r < REPEATS; ++r) { sum += samples[r]; sum2 += samples[r]*samples[r]; }
    double mean = sum / REPEATS;
    double var  = (sum2 / REPEATS) - mean * mean;
    double sigma = std::sqrt(std::max(0.0, var));
    return {mean, sigma};
}

// =========================================================================
// SIMD fp128v benchmark  (load → compute → store per chunk)
// =========================================================================
template<typename Op>
__attribute__((flatten))
static Stat measure_v128(F128* a, const F128* b, Op op)
{
    constexpr int W = static_cast<int>(aXp::fp128v_width);
    constexpr int C = N / W;

    for (int w = 0; w < CAL; ++w)
        for (int c = 0; c < C; ++c) {
            auto va = V128::load(&a[c * W]);
            auto vb = V128::load(&b[c * W]);
            op(va, vb).store(&a[c * W]);
        }
    fence();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int w = 0; w < CAL; ++w)
        for (int c = 0; c < C; ++c) {
            auto va = V128::load(&a[c * W]);
            auto vb = V128::load(&b[c * W]);
            op(va, vb).store(&a[c * W]);
        }
    fence();
    auto t1 = std::chrono::high_resolution_clock::now();

    double cal_s = std::chrono::duration<double>(t1 - t0).count();
    long long K  = std::max(static_cast<long long>(CAL),
                            static_cast<long long>(TARGET * CAL / cal_s));

    double samples[REPEATS];
    for (int r = 0; r < REPEATS; ++r) {
        t0 = std::chrono::high_resolution_clock::now();
        for (long long k = 0; k < K; ++k)
            for (int c = 0; c < C; ++c) {
                auto va = V128::load(&a[c * W]);
                auto vb = V128::load(&b[c * W]);
                op(va, vb).store(&a[c * W]);
            }
        fence();
        t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        samples[r] = static_cast<double>(N) * static_cast<double>(K) / sec / 1e6;
    }

    double sum = 0, sum2 = 0;
    for (int r = 0; r < REPEATS; ++r) { sum += samples[r]; sum2 += samples[r]*samples[r]; }
    double mean = sum / REPEATS;
    double var  = (sum2 / REPEATS) - mean * mean;
    double sigma = std::sqrt(std::max(0.0, var));
    return {mean, sigma};
}

// =========================================================================
// SIMD fp256v benchmark  (load → compute → store per chunk)
// =========================================================================
template<typename Op>
__attribute__((flatten))
static Stat measure_v256(F256* a, const F256* b, Op op)
{
    constexpr int W = static_cast<int>(aXp::fp256v_width);
    constexpr int C = N / W;

    for (int w = 0; w < CAL; ++w)
        for (int c = 0; c < C; ++c) {
            auto va = V256::load(&a[c * W]);
            auto vb = V256::load(&b[c * W]);
            op(va, vb).store(&a[c * W]);
        }
    fence();

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int w = 0; w < CAL; ++w)
        for (int c = 0; c < C; ++c) {
            auto va = V256::load(&a[c * W]);
            auto vb = V256::load(&b[c * W]);
            op(va, vb).store(&a[c * W]);
        }
    fence();
    auto t1 = std::chrono::high_resolution_clock::now();

    double cal_s = std::chrono::duration<double>(t1 - t0).count();
    long long K  = std::max(static_cast<long long>(CAL),
                            static_cast<long long>(TARGET * CAL / cal_s));

    double samples[REPEATS];
    for (int r = 0; r < REPEATS; ++r) {
        t0 = std::chrono::high_resolution_clock::now();
        for (long long k = 0; k < K; ++k)
            for (int c = 0; c < C; ++c) {
                auto va = V256::load(&a[c * W]);
                auto vb = V256::load(&b[c * W]);
                op(va, vb).store(&a[c * W]);
            }
        fence();
        t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        samples[r] = static_cast<double>(N) * static_cast<double>(K) / sec / 1e6;
    }

    double sum = 0, sum2 = 0;
    for (int r = 0; r < REPEATS; ++r) { sum += samples[r]; sum2 += samples[r]*samples[r]; }
    double mean = sum / REPEATS;
    double var  = (sum2 / REPEATS) - mean * mean;
    double sigma = std::sqrt(std::max(0.0, var));
    return {mean, sigma};
}

// ─── Print helpers ───────────────────────────────────────────────────────
static void bar() {
    std::printf("  ============================================================================\n");
}

static void hdr(const char* title) {
    std::printf("\n");
    bar();
    std::printf("  %s\n", title);
    bar();
    std::printf("\n");
}

// =========================================================================
int main()
{
    using clk = std::chrono::high_resolution_clock;

    std::printf("\n");
    std::printf("  +============================================================================+\n");
    std::printf("  |              aXp -- Unified CPU Performance Benchmark                      |\n");
    std::printf("  +============================================================================+\n");
    std::printf("  Types : float  double  DD  fp128  fp128v(x%zu)  fp256  fp256v(x%zu)  DDD\n",
                aXp::fp128v_width, aXp::fp256v_width);
    std::printf("  Batch : %d elements   |   Target ~%.0fs per datapoint\n", N, TARGET);
    std::printf("  Flags : -O2 -march=native -ffp-contract=off -frounding-math\n");
    std::printf("  Reps  : %d repeats per datapoint (mean +/- sigma)\n", REPEATS);
    std::printf("  Est.  : ~%d s total (8 types x 4 ops x ~%ds x %d reps)\n\n",
                8*4*static_cast<int>(TARGET)*REPEATS, static_cast<int>(TARGET), REPEATS);

    std::mt19937 rng(42);
    Perf R[NTYPES];

    auto next_up_f = std::nextafterf(1.0f, 2.0f);
    auto next_dn_f = std::nextafterf(1.0f, 0.0f);
    auto next_up_d = std::nextafter(1.0, 2.0);
    auto next_dn_d = std::nextafter(1.0, 0.0);

    // ── [1/8] float ─────────────────────────────────────────────────────
    {
        std::printf("  [1/8] float ...            ");  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<float> da(1.0f, 2.0f);
        float a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = da(rng); };
        for (int i = 0; i < N; ++i) {
            badd[i] = (i % 2 ? 1.0f : -1.0f) * 1e-4f;
            bmul[i] = (i % 2) ? next_up_f : next_dn_f;
        }
        init(); R[FLOAT].add = measure(a, badd, [](float x, float y){ return x + y; });
        init(); R[FLOAT].sub = measure(a, badd, [](float x, float y){ return x - y; });
        init(); R[FLOAT].mul = measure(a, bmul, [](float x, float y){ return x * y; });
        init(); R[FLOAT].div = measure(a, bmul, [](float x, float y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [2/8] double ────────────────────────────────────────────────────
    {
        std::printf("  [2/8] double ...           ");  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<double> da(1.0, 2.0);
        double a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = da(rng); };
        for (int i = 0; i < N; ++i) {
            badd[i] = (i % 2 ? 1.0 : -1.0) * 1e-10;
            bmul[i] = (i % 2) ? next_up_d : next_dn_d;
        }
        init(); R[DOUBLE].add = measure(a, badd, [](double x, double y){ return x + y; });
        init(); R[DOUBLE].sub = measure(a, badd, [](double x, double y){ return x - y; });
        init(); R[DOUBLE].mul = measure(a, bmul, [](double x, double y){ return x * y; });
        init(); R[DOUBLE].div = measure(a, bmul, [](double x, double y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [3/8] DD ────────────────────────────────────────────────────────
    {
        std::printf("  [3/8] DD (2x double) ...   ");  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<double> da(1.0, 2.0);
        DD a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = DD(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = DD((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = DD((i % 2) ? next_up_d : next_dn_d);
        }
        init(); R[DD_T].add = measure(a, badd, [](const DD& x, const DD& y){ return x + y; });
        init(); R[DD_T].sub = measure(a, badd, [](const DD& x, const DD& y){ return x - y; });
        init(); R[DD_T].mul = measure(a, bmul, [](const DD& x, const DD& y){ return x * y; });
        init(); R[DD_T].div = measure(a, bmul, [](const DD& x, const DD& y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [4/8] fp128 scalar ──────────────────────────────────────────────
    {
        std::printf("  [4/8] aXp fp128 ...        ");  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<float> da(1.0f, 2.0f);
        F128 a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = F128(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = F128((i % 2 ? 1.0f : -1.0f) * 1e-4f);
            bmul[i] = F128((i % 2) ? next_up_f : next_dn_f);
        }
        init(); R[FP128].add = measure(a, badd, [](const F128& x, const F128& y){ return x + y; });
        init(); R[FP128].sub = measure(a, badd, [](const F128& x, const F128& y){ return x - y; });
        init(); R[FP128].mul = measure(a, bmul, [](const F128& x, const F128& y){ return x * y; });
        init(); R[FP128].div = measure(a, bmul, [](const F128& x, const F128& y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [5/8] fp128v SIMD ───────────────────────────────────────────────
    {
        std::printf("  [5/8] aXp fp128v (x%zu) ...  ", aXp::fp128v_width);  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<float> da(1.0f, 2.0f);
        F128 a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = F128(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = F128((i % 2 ? 1.0f : -1.0f) * 1e-4f);
            bmul[i] = F128((i % 2) ? next_up_f : next_dn_f);
        }
        init(); R[FP128V].add = measure_v128(a, badd, [](const V128& x, const V128& y){ return x + y; });
        init(); R[FP128V].sub = measure_v128(a, badd, [](const V128& x, const V128& y){ return x - y; });
        init(); R[FP128V].mul = measure_v128(a, bmul, [](const V128& x, const V128& y){ return x * y; });
        init(); R[FP128V].div = measure_v128(a, bmul, [](const V128& x, const V128& y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [6/8] fp256 scalar ──────────────────────────────────────────────
    {
        std::printf("  [6/8] aXp fp256 ...        ");  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<double> da(1.0, 2.0);
        F256 a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = F256(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = F256((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = F256((i % 2) ? next_up_d : next_dn_d);
        }
        init(); R[FP256].add = measure(a, badd, [](const F256& x, const F256& y){ return x + y; });
        init(); R[FP256].sub = measure(a, badd, [](const F256& x, const F256& y){ return x - y; });
        init(); R[FP256].mul = measure(a, bmul, [](const F256& x, const F256& y){ return x * y; });
        init(); R[FP256].div = measure(a, bmul, [](const F256& x, const F256& y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [7/8] fp256v SIMD ───────────────────────────────────────────────
    {
        std::printf("  [7/8] aXp fp256v (x%zu) ...  ", aXp::fp256v_width);  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<double> da(1.0, 2.0);
        F256 a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = F256(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = F256((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = F256((i % 2) ? next_up_d : next_dn_d);
        }
        init(); R[FP256V].add = measure_v256(a, badd, [](const V256& x, const V256& y){ return x + y; });
        init(); R[FP256V].sub = measure_v256(a, badd, [](const V256& x, const V256& y){ return x - y; });
        init(); R[FP256V].mul = measure_v256(a, bmul, [](const V256& x, const V256& y){ return x * y; });
        init(); R[FP256V].div = measure_v256(a, bmul, [](const V256& x, const V256& y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ── [8/8] DDD ───────────────────────────────────────────────────────
    {
        std::printf("  [8/8] DDD (DD-of-DD) ...   ");  std::fflush(stdout);
        auto ts = clk::now();
        std::uniform_real_distribution<double> da(1.0, 2.0);
        DDD a[N], badd[N], bmul[N];
        auto init = [&]{ for (int i = 0; i < N; ++i) a[i] = DDD(da(rng)); };
        for (int i = 0; i < N; ++i) {
            badd[i] = DDD((i % 2 ? 1.0 : -1.0) * 1e-10);
            bmul[i] = DDD((i % 2) ? next_up_d : next_dn_d);
        }
        init(); R[DDD_T].add = measure(a, badd, [](const DDD& x, const DDD& y){ return x + y; });
        init(); R[DDD_T].sub = measure(a, badd, [](const DDD& x, const DDD& y){ return x - y; });
        init(); R[DDD_T].mul = measure(a, bmul, [](const DDD& x, const DDD& y){ return x * y; });
        init(); R[DDD_T].div = measure(a, bmul, [](const DDD& x, const DDD& y){ return x / y; });
        std::printf("done  (%.1fs)\n", std::chrono::duration<double>(clk::now() - ts).count());
    }

    // ─── Derived helpers ─────────────────────────────────────────────────
    auto ns_per_op = [](double mops) -> double { return 1e3 / mops; };
    const char* ops[4] = { "Add", "Sub", "Mul", "Div" };

    auto get4 = [](const Perf& p) -> std::array<double,4> {
        return {{ p.add.mean, p.sub.mean, p.mul.mean, p.div.mean }};
    };
    auto get4s = [](const Perf& p) -> std::array<double,4> {
        return {{ p.add.sigma, p.sub.sigma, p.mul.sigma, p.div.sigma }};
    };

    // ====================================================================
    //  TABLE 1 — THROUGHPUT  (Mops/s ± σ)
    // ====================================================================
    hdr("TABLE 1 -- THROUGHPUT  (Mops/s +/- sigma, 5 repeats)");

    std::printf("  %-20s %4s  %16s %16s %16s %16s\n",
                "Type", "Bits", "Add", "Sub", "Mul", "Div");
    std::printf("  %-20s %4s  %16s %16s %16s %16s\n",
                "--------------------", "----",
                "----------------", "----------------", "----------------", "----------------");
    for (int i = 0; i < NTYPES; ++i) {
        auto m = get4(R[i]);
        auto s = get4s(R[i]);
        char ca[24], cs[24], cm[24], cd[24];
        std::snprintf(ca, 24, "%8.1f +/-%5.1f", m[0], s[0]);
        std::snprintf(cs, 24, "%8.1f +/-%5.1f", m[1], s[1]);
        std::snprintf(cm, 24, "%8.1f +/-%5.1f", m[2], s[2]);
        std::snprintf(cd, 24, "%8.1f +/-%5.1f", m[3], s[3]);
        std::printf("  %-20s %4d  %16s %16s %16s %16s\n",
                    tname[i], tbits[i], ca, cs, cm, cd);
    }

    // ====================================================================
    //  TABLE 1b — CV% (coefficient of variation)
    // ====================================================================
    hdr("TABLE 1b -- CV% (sigma/mean * 100, lower = more stable)");

    std::printf("  %-20s %4s  %8s %8s %8s %8s\n",
                "Type", "Bits", "Add", "Sub", "Mul", "Div");
    std::printf("  %-20s %4s  %8s %8s %8s %8s\n",
                "--------------------", "----",
                "--------", "--------", "--------", "--------");
    for (int i = 0; i < NTYPES; ++i) {
        auto m = get4(R[i]);
        auto s = get4s(R[i]);
        std::printf("  %-20s %4d  %7.2f%% %7.2f%% %7.2f%% %7.2f%%\n",
                    tname[i], tbits[i],
                    s[0]/m[0]*100, s[1]/m[1]*100, s[2]/m[2]*100, s[3]/m[3]*100);
    }

    // ====================================================================
    //  TABLE 2 — LATENCY  (ns/op ± σ)
    // ====================================================================
    hdr("TABLE 2 -- LATENCY  (ns/op +/- sigma -- lower is better)");

    std::printf("  %-20s %4s  %16s %16s %16s %16s\n",
                "Type", "Bits", "Add", "Sub", "Mul", "Div");
    std::printf("  %-20s %4s  %16s %16s %16s %16s\n",
                "--------------------", "----",
                "----------------", "----------------", "----------------", "----------------");
    for (int i = 0; i < NTYPES; ++i) {
        auto m = get4(R[i]);
        auto s = get4s(R[i]);
        // Propagate sigma through 1/x: sigma_ns = sigma_mops / mops^2 * 1e3
        char ca[24], cs[24], cm[24], cd[24];
        auto ns_s = [](double mean, double sig) -> std::pair<double,double> {
            double nm = 1e3 / mean;
            double ns = sig / (mean * mean) * 1e3;
            return {nm, ns};
        };
        auto [na, sa] = ns_s(m[0], s[0]);
        auto [nb, sb] = ns_s(m[1], s[1]);
        auto [nc, sc] = ns_s(m[2], s[2]);
        auto [nd, sd] = ns_s(m[3], s[3]);
        std::snprintf(ca, 24, "%7.2f +/-%5.2f", na, sa);
        std::snprintf(cs, 24, "%7.2f +/-%5.2f", nb, sb);
        std::snprintf(cm, 24, "%7.2f +/-%5.2f", nc, sc);
        std::snprintf(cd, 24, "%7.2f +/-%5.2f", nd, sd);
        std::printf("  %-20s %4d  %16s %16s %16s %16s\n",
                    tname[i], tbits[i], ca, cs, cm, cd);
    }

    // ====================================================================
    //  TABLE 3 — FLOAT-LIMB FAMILY  (cost vs float)
    // ====================================================================
    hdr("TABLE 3 -- FLOAT-LIMB FAMILY  (xN slowdown vs float -- lower is better)");

    {
        const int fam[] = { FLOAT, FP128, FP128V };
        std::printf("  %-20s %4s  %10s %10s %10s %10s\n",
                    "Type", "Bits", "Add", "Sub", "Mul", "Div");
        std::printf("  %-20s %4s  %10s %10s %10s %10s\n",
                    "--------------------", "----",
                    "----------", "----------", "----------", "----------");
        for (int idx : fam) {
            char sa[16], ss[16], sm[16], sd[16];
            std::snprintf(sa, 16, "%.1fx", R[FLOAT].add.mean / R[idx].add.mean);
            std::snprintf(ss, 16, "%.1fx", R[FLOAT].sub.mean / R[idx].sub.mean);
            std::snprintf(sm, 16, "%.1fx", R[FLOAT].mul.mean / R[idx].mul.mean);
            std::snprintf(sd, 16, "%.1fx", R[FLOAT].div.mean / R[idx].div.mean);
            std::printf("  %-20s %4d  %10s %10s %10s %10s\n",
                        tname[idx], tbits[idx], sa, ss, sm, sd);
        }
    }

    // ====================================================================
    //  TABLE 4 — DOUBLE-LIMB FAMILY  (cost vs double)
    // ====================================================================
    hdr("TABLE 4 -- DOUBLE-LIMB FAMILY  (xN slowdown vs double -- lower is better)");

    {
        const int fam[] = { DOUBLE, DD_T, FP256, FP256V, DDD_T };
        std::printf("  %-20s %4s  %10s %10s %10s %10s\n",
                    "Type", "Bits", "Add", "Sub", "Mul", "Div");
        std::printf("  %-20s %4s  %10s %10s %10s %10s\n",
                    "--------------------", "----",
                    "----------", "----------", "----------", "----------");
        for (int idx : fam) {
            char sa[16], ss[16], sm[16], sd[16];
            std::snprintf(sa, 16, "%.1fx", R[DOUBLE].add.mean / R[idx].add.mean);
            std::snprintf(ss, 16, "%.1fx", R[DOUBLE].sub.mean / R[idx].sub.mean);
            std::snprintf(sm, 16, "%.1fx", R[DOUBLE].mul.mean / R[idx].mul.mean);
            std::snprintf(sd, 16, "%.1fx", R[DOUBLE].div.mean / R[idx].div.mean);
            std::printf("  %-20s %4d  %10s %10s %10s %10s\n",
                        tname[idx], tbits[idx], sa, ss, sm, sd);
        }
    }

    // ====================================================================
    //  TABLE 5 — SIMD PANELS (fp128 + fp256)
    // ====================================================================
    hdr("TABLE 5 -- SIMD PANELS");

    auto print_simd_panel = [&](const char* title,
                                 int scalar_idx, int simd_idx, int W)
    {
        auto s = get4(R[scalar_idx]);
        auto v = get4(R[simd_idx]);
        std::printf("  --- %s (scalar vs %d-wide SIMD) ---\n\n", title, W);
        std::printf("  %-5s %10s %10s %9s %10s %12s\n",
                    "Op", "Scalar", "SIMD", "Speedup", "Per-Lane", "Efficiency");
        std::printf("  %-5s %10s %10s %9s %10s %12s\n",
                    "-----", "----------", "----------", "---------", "----------", "------------");
        for (int i = 0; i < 4; ++i) {
            double sp   = v[i] / s[i];
            double lane = v[i] / W;
            double eff  = sp / W * 100.0;
            std::printf("  %-5s %8.1f M %8.1f M %7.2fx  %8.1f M    %5.1f%%\n",
                        ops[i], s[i], v[i], sp, lane, eff);
        }
        std::printf("\n");
    };

    constexpr int W128 = static_cast<int>(aXp::fp128v_width);
    constexpr int W256 = static_cast<int>(aXp::fp256v_width);
    print_simd_panel("fp128", FP128, FP128V, W128);
    print_simd_panel("fp256", FP256, FP256V, W256);

    // ====================================================================
    //  TABLE 6 — HEAD-TO-HEAD DUELS
    // ====================================================================
    hdr("TABLE 6 -- HEAD-TO-HEAD DUELS");

    auto print_duel = [&](const char* title,
                          int idx_a, int idx_b,
                          const char* lab_a, const char* lab_b)
    {
        auto a = get4(R[idx_a]);
        auto b = get4(R[idx_b]);
        std::printf("  --- %s ---\n", title);
        std::printf("  %-5s %11s %11s %10s   Winner\n", "Op", lab_a, lab_b, "Ratio");
        std::printf("  %-5s %11s %11s %10s   ------\n",
                    "-----", "-----------", "-----------", "----------");
        for (int i = 0; i < 4; ++i) {
            double ratio = a[i] / b[i];
            const char* winner = ratio >= 1.0 ? lab_a : lab_b;
            std::printf("  %-5s %9.1f M %9.1f M %8.2fx   %s\n",
                        ops[i], a[i], b[i], ratio, winner);
        }
        std::printf("\n");
    };

    print_duel("fp256 vs DDD  (same 212-bit, flat HLB vs recursive DD)",
               FP256, DDD_T, "fp256", "DDD");

    print_duel("fp256v (SIMDx4) vs DDD (scalar)  -- can SIMD close the gap?",
               FP256V, DDD_T, "fp256v", "DDD");

    print_duel("fp256v (SIMDx4) vs fp256 (scalar)",
               FP256V, FP256, "fp256v", "fp256");

    // ====================================================================
    //  TABLE 7 — PRICE OF PRECISION  (multiply)
    // ====================================================================
    hdr("TABLE 7 -- PRICE OF PRECISION  (multiply latency)");

    std::printf("  %-20s %4s %6s %9s %9s %11s\n",
                "Type", "Bits", "Bytes", "ns/mul", "ns/bit", "Mops/byte");
    std::printf("  %-20s %4s %6s %9s %9s %11s\n",
                "--------------------", "----", "------",
                "---------", "---------", "-----------");
    for (int i = 0; i < NTYPES; ++i) {
        double nm = ns_per_op(R[i].mul.mean);
        double nb = nm / tbits[i];
        double mb = R[i].mul.mean / tbytes[i];
        std::printf("  %-20s %4d %6d %9.2f %9.4f %11.1f\n",
                    tname[i], tbits[i], tbytes[i], nm, nb, mb);
    }

    // ====================================================================
    //  TABLE 8 — KEY INSIGHTS
    // ====================================================================
    hdr("KEY INSIGHTS");

    std::printf("  SIMD uplift (vector / scalar):\n");
    std::printf("    fp128v/fp128 (8-wide):  Add %.1fx  Sub %.1fx  Mul %.1fx  Div %.1fx\n",
                R[FP128V].add.mean/R[FP128].add.mean, R[FP128V].sub.mean/R[FP128].sub.mean,
                R[FP128V].mul.mean/R[FP128].mul.mean, R[FP128V].div.mean/R[FP128].div.mean);
    std::printf("    fp256v/fp256 (4-wide):  Add %.1fx  Sub %.1fx  Mul %.1fx  Div %.1fx\n\n",
                R[FP256V].add.mean/R[FP256].add.mean, R[FP256V].sub.mean/R[FP256].sub.mean,
                R[FP256V].mul.mean/R[FP256].mul.mean, R[FP256V].div.mean/R[FP256].div.mean);

    std::printf("  aXp flat HLB vs recursive DD composition:\n");
    std::printf("    fp256/DDD   (212b scalar): Add %.2fx  Sub %.2fx  Mul %.2fx  Div %.2fx\n",
                R[FP256].add.mean/R[DDD_T].add.mean, R[FP256].sub.mean/R[DDD_T].sub.mean,
                R[FP256].mul.mean/R[DDD_T].mul.mean, R[FP256].div.mean/R[DDD_T].div.mean);
    std::printf("    fp256v/DDD  (212b SIMD vs scalar): Add %.2fx  Sub %.2fx  Mul %.2fx  Div %.2fx\n\n",
                R[FP256V].add.mean/R[DDD_T].add.mean, R[FP256V].sub.mean/R[DDD_T].sub.mean,
                R[FP256V].mul.mean/R[DDD_T].mul.mean, R[FP256V].div.mean/R[DDD_T].div.mean);

    double nm_f   = ns_per_op(R[FLOAT].mul.mean);
    double nm_d   = ns_per_op(R[DOUBLE].mul.mean);
    std::printf("  Precision cost (multiply ns relative to native type):\n");
    std::printf("    float  -> fp128:   %5.0fx   |   float  -> fp128v:  %5.0fx\n",
                ns_per_op(R[FP128].mul.mean) / nm_f, ns_per_op(R[FP128V].mul.mean) / nm_f);
    std::printf("    double -> fp256:   %5.0fx   |   double -> fp256v:  %5.0fx\n",
                ns_per_op(R[FP256].mul.mean) / nm_d, ns_per_op(R[FP256V].mul.mean) / nm_d);
    std::printf("    double -> DD:      %5.0fx   |   double -> DDD:     %5.0fx\n\n",
                ns_per_op(R[DD_T].mul.mean) / nm_d, ns_per_op(R[DDD_T].mul.mean) / nm_d);

    std::printf("  Notes:\n");
    std::printf("    - All measurements: %d repeats, mean +/- sigma reported.\n", REPEATS);
    std::printf("    - float/double benefit from compiler auto-vectorization (AVX2).\n");
    std::printf("    - fp128v = explicit 8-wide SIMD (float); fp256v = explicit 4-wide SIMD (double).\n");
    std::printf("    - DD/DDD: recursive composition (DS_.hpp).\n");
    std::printf("    - fp128/fp256: flat 4-limb optimized HLB EFT (aXp).\n\n");

    return 0;
}
