// SPDX-License-Identifier: MIT
// aXp — Precision & speed measurement for transcendental functions.
//
// Positive witness: MPFR (256-bit / 512-bit) for every single sample.
// Speed baseline: subtraction (with mixed-sign operands).
// Types: float, double, fp128, fp128v, fp256, fp256v.
//
// Reports:
//   - Correct bits: min, avg, max across random samples.
//   - Speed: wall-clock time relative to subtraction.

#include <mpfr.h>
#include "aXp/aXp.hpp"
#include "aXp/util/mpfr_bridge.hpp"

#include <cstdio>
#include <cmath>
#include <random>
#include <chrono>
#include <algorithm>
#include <cfloat>
#include <limits>
#include <cstring>

// =========================================================================
// Configuration
// =========================================================================
static constexpr unsigned SEED           = 2026;
static constexpr int      PREC_SAMPLES   = 100'000;   // for precision
static constexpr int      SPEED_ITERS    = 2'000'000;  // for timing
static constexpr int      WARMUP         = 200'000;
static constexpr int      MPFR_PREC      = 256;
static constexpr int      BATCH          = 1024;

// =========================================================================
// Timing helper
// =========================================================================
template<typename Func>
static double time_ns_per_op(Func&& fn, int iters) {
    for (int i = 0; i < WARMUP; ++i) fn(i);

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn(i);
    auto end   = std::chrono::high_resolution_clock::now();

    double ns = std::chrono::duration<double, std::nano>(end - start).count();
    return ns / iters;
}

// =========================================================================
// Precision stats container
// =========================================================================
struct PrecStats {
    double min_bits = 999.0;
    double max_bits = 0.0;
    double sum_bits = 0.0;
    double sum_sq   = 0.0;   // for standard deviation
    int    count    = 0;
    int    exact    = 0;  // samples with 0 error
    double cap      = 300.0; // cap for avg/sigma (set per type)

    void add(double bits) {
        if (bits >= 500.0) { ++exact; bits = cap; }
        double b = std::min(bits, cap);
        min_bits = std::min(min_bits, b);
        max_bits = std::max(max_bits, b);
        sum_bits += b;
        sum_sq   += b * b;
        ++count;
    }

    double avg() const { return count > 0 ? sum_bits / count : 0.0; }
    double sigma() const {
        if (count < 2) return 0.0;
        double mean = avg();
        double var = sum_sq / count - mean * mean;
        return std::sqrt(std::max(var, 0.0));
    }

    void print(const char* label) const {
        if (exact == count) {
            std::printf("  %-12s  exact (%d/%d)\n", label, exact, count);
        } else {
            std::printf("  %-12s  min=%5.1f  avg=%5.1f  max=%5.1f  sigma=%4.1f bits  (%d exact/%d)\n",
                        label, min_bits, avg(), max_bits, sigma(), exact, count);
        }
    }
};

// =========================================================================
// Speed result container
// =========================================================================
struct SpeedRow {
    char name[24];
    double ns_float;
    double ns_double;
    double ns_fp128;
};

// =========================================================================
// PART 1: PRECISION (MPFR witness)
// =========================================================================
static void measure_precision()
{
    std::printf("============================================================\n");
    std::printf("  PRECISION — MPFR %d-bit reference, %d random samples\n",
                MPFR_PREC, PREC_SAMPLES);
    std::printf("  Each type's MPFR reference is computed from its OWN input\n");
    std::printf("  (float→MPFR sin(float_x), not sin(double_x))\n");
    std::printf("  Bits capped at type's theoretical max (float=24, double=53, fp128=96, fp256=212)\n");
    std::printf("============================================================\n\n");

    std::mt19937 rng(SEED);
    // Mixed-sign distribution for argument reduction stress
    std::uniform_real_distribution<double> dist_trig(-20.0, 20.0);
    std::uniform_real_distribution<double> dist_exp(-80.0, 80.0);
    std::uniform_real_distribution<double> dist_log(1e-15, 1e15);
    std::uniform_real_distribution<double> dist_sqrt(0.0, 1e15);

    // MPFR temporaries
    mpfr_t mx, mref, mcomp;
    mpfr_init2(mx,   MPFR_PREC);
    mpfr_init2(mref,  MPFR_PREC);
    mpfr_init2(mcomp, MPFR_PREC);

    // ── sin ──────────────────────────────────────────────────────────
    auto measure_func = [&](const char* fname,
                             auto dist,
                             auto mpfr_fn,
                             auto float_fn,
                             auto double_fn,
                             auto fp128_fn)
    {
        // Per-type caps = theoretical mantissa bits of the type
        PrecStats ps_float, ps_double, ps_fp128, ps_fp128v, ps_fp256;
        ps_float.cap  = 24.0;   // float:  23-bit mantissa + 1 implicit
        ps_double.cap = 53.0;   // double: 52-bit mantissa + 1 implicit
        ps_fp128.cap  = 96.0;   // 4 × 24-bit limbs (theoretical max)
        ps_fp128v.cap = 96.0;
        ps_fp256.cap  = 212.0;  // 4 × 53-bit limbs (theoretical max)

        // Separate MPFR temps for per-type references
        mpfr_t mref_f, mref_d, mref_128, mref_256;
        mpfr_init2(mref_f,   MPFR_PREC);
        mpfr_init2(mref_d,   MPFR_PREC);
        mpfr_init2(mref_128, MPFR_PREC);
        mpfr_init2(mref_256, MPFR_PREC);

        for (int i = 0; i < PREC_SAMPLES; ++i) {
            double xd = dist(rng);

            // ── float: compute MPFR reference from the EXACT float input ──
            {
                float xf = static_cast<float>(xd);
                mpfr_set_flt(mx, xf, MPFR_RNDN);   // exact float → MPFR
                mpfr_fn(mref_f, mx, MPFR_RNDN);     // f(float_x) at 256-bit
                float rf = float_fn(xf);
                mpfr_set_flt(mcomp, rf, MPFR_RNDN);
                ps_float.add(aXp::audit::correct_bits_mpfr(mcomp, mref_f, MPFR_PREC));
            }

            // ── double: compute MPFR reference from the exact double input ──
            {
                mpfr_set_d(mx, xd, MPFR_RNDN);      // exact double → MPFR
                mpfr_fn(mref_d, mx, MPFR_RNDN);      // f(double_x) at 256-bit
                double rd = double_fn(xd);
                mpfr_set_d(mcomp, rd, MPFR_RNDN);
                ps_double.add(aXp::audit::correct_bits_mpfr(mcomp, mref_d, MPFR_PREC));
            }

            // ── fp128: compute MPFR reference from the exact fp128 input ──
            {
                aXp::fp128 xfp(xd);
                // Convert fp128 input to MPFR (exact representation of what fp128 sees)
                aXp::audit::to_mpfr(mx, xfp, MPFR_PREC);
                mpfr_fn(mref_128, mx, MPFR_RNDN);
                aXp::fp128 rfp = fp128_fn(xfp);
                aXp::audit::to_mpfr(mcomp, rfp, MPFR_PREC);
                ps_fp128.add(aXp::audit::correct_bits_mpfr(mcomp, mref_128, MPFR_PREC));
            }

            // ── fp128v: round-trip through SIMD, same reference as fp128 ──
            {
                aXp::fp128 xfp(xd);
                aXp::fp128v vbatch(xfp);
                aXp::fp128 extracted = vbatch.extract(0);
                // Reference from the extracted (post-SIMD-roundtrip) value
                aXp::audit::to_mpfr(mx, extracted, MPFR_PREC);
                mpfr_fn(mref_128, mx, MPFR_RNDN);
                aXp::fp128 rfp = fp128_fn(extracted);
                aXp::audit::to_mpfr(mcomp, rfp, MPFR_PREC);
                ps_fp128v.add(aXp::audit::correct_bits_mpfr(mcomp, mref_128, MPFR_PREC));
            }

            // ── fp256: compute MPFR reference from the exact fp256 input ──
            {
                aXp::fp256 xfp(xd);
                aXp::audit::to_mpfr(mx, xfp, MPFR_PREC);
                mpfr_fn(mref_256, mx, MPFR_RNDN);
                aXp::fp256 rfp;
                if (std::strcmp(fname, "sin") == 0) rfp = aXp::sin(xfp);
                else if (std::strcmp(fname, "cos") == 0) rfp = aXp::cos(xfp);
                else if (std::strcmp(fname, "exp") == 0) rfp = aXp::exp(xfp);
                else if (std::strcmp(fname, "log") == 0) rfp = aXp::log(xfp);
                else if (std::strcmp(fname, "sqrt") == 0) rfp = aXp::sqrt(xfp);
                else if (std::strcmp(fname, "tan") == 0) rfp = aXp::tan(xfp);
                else rfp = xfp;
                aXp::audit::to_mpfr(mcomp, rfp, MPFR_PREC);
                ps_fp256.add(aXp::audit::correct_bits_mpfr(mcomp, mref_256, MPFR_PREC));
            }
        }

        std::printf("  %-6s\n", fname);
        ps_float.print("float");
        ps_double.print("double");
        ps_fp128.print("fp128");
        ps_fp128v.print("fp128v");
        ps_fp256.print("fp256");
        std::printf("\n");

        mpfr_clear(mref_f);
        mpfr_clear(mref_d);
        mpfr_clear(mref_128);
        mpfr_clear(mref_256);
    };

    measure_func("sin", dist_trig,
                 mpfr_sin,
                 [](float x)  -> float  { return std::sin(x); },
                 [](double x) -> double { return std::sin(x); },
                 [](const aXp::fp128& x) -> aXp::fp128 { return aXp::sin(x); });

    measure_func("cos", dist_trig,
                 mpfr_cos,
                 [](float x)  -> float  { return std::cos(x); },
                 [](double x) -> double { return std::cos(x); },
                 [](const aXp::fp128& x) -> aXp::fp128 { return aXp::cos(x); });

    measure_func("exp", dist_exp,
                 mpfr_exp,
                 [](float x)  -> float  { return std::exp(x); },
                 [](double x) -> double { return std::exp(x); },
                 [](const aXp::fp128& x) -> aXp::fp128 { return aXp::exp(x); });

    // log needs positive inputs
    measure_func("log", dist_log,
                 mpfr_log,
                 [](float x)  -> float  { return std::log(x); },
                 [](double x) -> double { return std::log(x); },
                 [](const aXp::fp128& x) -> aXp::fp128 { return aXp::log(x); });

    // sqrt needs non-negative
    measure_func("sqrt", dist_sqrt,
                 mpfr_sqrt,
                 [](float x)  -> float  { return std::sqrt(x); },
                 [](double x) -> double { return std::sqrt(x); },
                 [](const aXp::fp128& x) -> aXp::fp128 { return aXp::sqrt(x); });

    // tan on a narrower range to avoid poles
    std::uniform_real_distribution<double> dist_tan(-1.5, 1.5);
    measure_func("tan", dist_tan,
                 mpfr_tan,
                 [](float x)  -> float  { return std::tan(x); },
                 [](double x) -> double { return std::tan(x); },
                 [](const aXp::fp128& x) -> aXp::fp128 { return aXp::tan(x); });

    mpfr_clear(mx);
    mpfr_clear(mref);
    mpfr_clear(mcomp);

    std::printf("  (theoretical max: float=24, double=53, fp128=96, fp128v=96, fp256=212 bits)\n\n");    std::printf("  NOTE: each type measured against its OWN MPFR reference (same input).\n");
    std::printf("        Reported bits are capped at type's theoretical maximum.\n");}

// =========================================================================
// PART 2: SPEED (relative to subtraction)
// =========================================================================
static void measure_speed()
{
    std::printf("============================================================\n");
    std::printf("  SPEED — %dM ops\n",
                SPEED_ITERS / 1'000'000);
    std::printf("  ×sub = cost relative to SAME-TYPE subtraction\n");
    std::printf("  Subtraction baseline uses MIXED-SIGN operands\n");
    std::printf("============================================================\n\n");

    std::mt19937 rng(SEED);
    std::uniform_real_distribution<double> dist(-1e6, 1e6);
    std::uniform_real_distribution<double> dist_pos(0.001, 1e6);
    std::uniform_real_distribution<double> dist_trig(-10.0, 10.0);
    std::uniform_real_distribution<double> dist_exp(-50.0, 50.0);

    // Pre-generate MIXED-SIGN operands
    float    fa[BATCH], fb[BATCH];
    double   da[BATCH], db[BATCH];
    aXp::fp128 qa[BATCH], qb[BATCH];
    aXp::fp256 qa256[BATCH], qb256[BATCH];
    // Trig/exp/log inputs
    float    f_trig[BATCH], f_exp[BATCH], f_pos[BATCH];
    double   d_trig[BATCH], d_exp[BATCH], d_pos[BATCH];
    aXp::fp128 q_trig[BATCH], q_exp[BATCH], q_pos[BATCH];
    aXp::fp256 q256_trig[BATCH], q256_exp[BATCH], q256_pos[BATCH];

    for (int i = 0; i < BATCH; ++i) {
        double va = dist(rng), vb = dist(rng);
        fa[i] = static_cast<float>(va);  fb[i] = static_cast<float>(vb);
        da[i] = va;                       db[i] = vb;
        qa[i] = aXp::fp128(va);          qb[i] = aXp::fp128(vb);
        qa256[i] = aXp::fp256(va);       qb256[i] = aXp::fp256(vb);

        double vt = dist_trig(rng), ve = dist_exp(rng), vp = dist_pos(rng);
        f_trig[i] = static_cast<float>(vt);
        f_exp[i]  = static_cast<float>(ve);
        f_pos[i]  = static_cast<float>(vp);
        d_trig[i] = vt;  d_exp[i] = ve;  d_pos[i] = vp;
        q_trig[i] = aXp::fp128(vt);
        q_exp[i]  = aXp::fp128(ve);
        q_pos[i]  = aXp::fp128(vp);
        q256_trig[i] = aXp::fp256(vt);
        q256_exp[i]  = aXp::fp256(ve);
        q256_pos[i]  = aXp::fp256(vp);
    }

    volatile float  fsink = 0.0f;
    volatile double dsink = 0.0;

    // ── Subtraction baselines ────────────────────────────────────────

    double sub_f = time_ns_per_op([&](int i) {
        float r = fa[i & (BATCH-1)] - fb[i & (BATCH-1)];
        fsink = r;
    }, SPEED_ITERS);

    double sub_d = time_ns_per_op([&](int i) {
        double r = da[i & (BATCH-1)] - db[i & (BATCH-1)];
        dsink = r;
    }, SPEED_ITERS);

    double sub_q = time_ns_per_op([&](int i) {
        aXp::fp128 r = qa[i & (BATCH-1)] - qb[i & (BATCH-1)];
        fsink = r.hi();
    }, SPEED_ITERS);

    // fp128v subtraction baseline (SIMD, per-element ns)
    constexpr int QVW = static_cast<int>(aXp::fp128v_width);
    double sub_qv_batch = time_ns_per_op([&](int i) {
        int base = (i % (BATCH / QVW)) * QVW;
        aXp::fp128v va = aXp::fp128v::load(&qa[base]);
        aXp::fp128v vb = aXp::fp128v::load(&qb[base]);
        aXp::fp128v vr = va - vb;
        fsink = vr.extract(0).hi();
    }, SPEED_ITERS);
    double sub_qv = sub_qv_batch / QVW;

    // fp256 subtraction baseline
    double sub_q256 = time_ns_per_op([&](int i) {
        aXp::fp256 r = qa256[i & (BATCH-1)] - qb256[i & (BATCH-1)];
        dsink = r.hi();
    }, SPEED_ITERS);

    // fp256v subtraction baseline (SIMD, per-element ns)
    constexpr int Q256VW = static_cast<int>(aXp::fp256v_width);
    double sub_q256v_batch = time_ns_per_op([&](int i) {
        int base = (i % (BATCH / Q256VW)) * Q256VW;
        aXp::fp256v va = aXp::fp256v::load(&qa256[base]);
        aXp::fp256v vb = aXp::fp256v::load(&qb256[base]);
        aXp::fp256v vr = va - vb;
        dsink = vr.extract(0).hi();
    }, SPEED_ITERS);
    double sub_q256v = sub_q256v_batch / Q256VW;

    std::printf("  Subtraction baselines (ns/op):\n");
    std::printf("    float: %.1f   double: %.1f   fp128: %.1f   fp128v: %.2f/elem   fp256: %.1f   fp256v: %.2f/elem\n\n",
                sub_f, sub_d, sub_q, sub_qv, sub_q256, sub_q256v);

    // ── Multiplication baselines ─────────────────────────────────────

    double mul_f = time_ns_per_op([&](int i) {
        float r = fa[i & (BATCH-1)] * fb[i & (BATCH-1)];
        fsink = r;
    }, SPEED_ITERS);

    double mul_d = time_ns_per_op([&](int i) {
        double r = da[i & (BATCH-1)] * db[i & (BATCH-1)];
        dsink = r;
    }, SPEED_ITERS);

    double mul_q = time_ns_per_op([&](int i) {
        aXp::fp128 r = qa[i & (BATCH-1)] * qb[i & (BATCH-1)];
        fsink = r.hi();
    }, SPEED_ITERS);

    // fp128v multiplication (SIMD, per-element ns)
    double mul_qv_batch = time_ns_per_op([&](int i) {
        int base = (i % (BATCH / QVW)) * QVW;
        aXp::fp128v va = aXp::fp128v::load(&qa[base]);
        aXp::fp128v vb = aXp::fp128v::load(&qb[base]);
        aXp::fp128v vr = va * vb;
        fsink = vr.extract(0).hi();
    }, SPEED_ITERS);
    double mul_qv = mul_qv_batch / QVW;

    // fp256 multiplication baseline
    double mul_q256 = time_ns_per_op([&](int i) {
        aXp::fp256 r = qa256[i & (BATCH-1)] * qb256[i & (BATCH-1)];
        dsink = r.hi();
    }, SPEED_ITERS);

    // fp256v multiplication baseline (SIMD, per-element ns)
    double mul_q256v_batch = time_ns_per_op([&](int i) {
        int base = (i % (BATCH / Q256VW)) * Q256VW;
        aXp::fp256v va = aXp::fp256v::load(&qa256[base]);
        aXp::fp256v vb = aXp::fp256v::load(&qb256[base]);
        aXp::fp256v vr = va * vb;
        dsink = vr.extract(0).hi();
    }, SPEED_ITERS);
    double mul_q256v = mul_q256v_batch / Q256VW;

    std::printf("  Multiplication baselines (ns/op):\n");
    std::printf("    float: %.1f   double: %.1f   fp128: %.1f   fp128v: %.2f/elem   fp256: %.1f   fp256v: %.2f/elem\n\n",
                mul_f, mul_d, mul_q, mul_qv, mul_q256, mul_q256v);

    // ── Measure each function ────────────────────────────────────────

    struct FuncRow {
        const char* name;
        double ns_f, ns_d, ns_q, ns_qv, ns_q256, ns_q256v;
    };

    auto mf = [&](const char* name,
                   auto f_fn, auto d_fn, auto q_fn, auto qv_fn,
                   auto q256_fn, auto q256v_fn,
                   float* f_in, double* d_in,
                   aXp::fp128* q_in, aXp::fp256* q256_in) -> FuncRow
    {
        double ns_f = time_ns_per_op([&](int i) {
            float r = f_fn(f_in[i & (BATCH-1)]);
            fsink = r;
        }, SPEED_ITERS);

        double ns_d = time_ns_per_op([&](int i) {
            double r = d_fn(d_in[i & (BATCH-1)]);
            dsink = r;
        }, SPEED_ITERS);

        double ns_q = time_ns_per_op([&](int i) {
            aXp::fp128 r = q_fn(q_in[i & (BATCH-1)]);
            fsink = r.hi();
        }, SPEED_ITERS);

        // fp128v SIMD-native math (per-element ns)
        double ns_qv_batch = time_ns_per_op([&](int i) {
            int base = (i % (BATCH / QVW)) * QVW;
            aXp::fp128v vin = aXp::fp128v::load(&q_in[base]);
            aXp::fp128v vr = qv_fn(vin);
            fsink = vr.extract(0).hi();
        }, SPEED_ITERS);
        double ns_qv = ns_qv_batch / QVW;

        // fp256 scalar math (fewer iters — much slower)
        constexpr int FP256_ITERS = 200'000;
        double ns_q256 = time_ns_per_op([&](int i) {
            aXp::fp256 r = q256_fn(q256_in[i & (BATCH-1)]);
            dsink = r.hi();
        }, FP256_ITERS);

        // fp256v SIMD-native math (per-element ns)
        double ns_q256v_batch = time_ns_per_op([&](int i) {
            int base = (i % (BATCH / Q256VW)) * Q256VW;
            aXp::fp256v vin = aXp::fp256v::load(&q256_in[base]);
            aXp::fp256v vr = q256v_fn(vin);
            dsink = vr.extract(0).hi();
        }, FP256_ITERS);
        double ns_q256v = ns_q256v_batch / Q256VW;

        return {name, ns_f, ns_d, ns_q, ns_qv, ns_q256, ns_q256v};
    };

    FuncRow rows[] = {
        {"sub", sub_f, sub_d, sub_q, sub_qv, sub_q256, sub_q256v},
        {"mul", mul_f, mul_d, mul_q, mul_qv, mul_q256, mul_q256v},

        mf("sin",
           [](float x)  -> float  { return std::sin(x); },
           [](double x) -> double { return std::sin(x); },
           [](const aXp::fp128& x) -> aXp::fp128 { return aXp::sin(x); },
           [](const aXp::fp128v& x) -> aXp::fp128v { return aXp::sin(x); },
           [](const aXp::fp256& x) -> aXp::fp256 { return aXp::sin(x); },
           [](const aXp::fp256v& x) -> aXp::fp256v { return aXp::sin(x); },
           f_trig, d_trig, q_trig, q256_trig),

        mf("cos",
           [](float x)  -> float  { return std::cos(x); },
           [](double x) -> double { return std::cos(x); },
           [](const aXp::fp128& x) -> aXp::fp128 { return aXp::cos(x); },
           [](const aXp::fp128v& x) -> aXp::fp128v { return aXp::cos(x); },
           [](const aXp::fp256& x) -> aXp::fp256 { return aXp::cos(x); },
           [](const aXp::fp256v& x) -> aXp::fp256v { return aXp::cos(x); },
           f_trig, d_trig, q_trig, q256_trig),

        mf("tan",
           [](float x)  -> float  { return std::tan(x); },
           [](double x) -> double { return std::tan(x); },
           [](const aXp::fp128& x) -> aXp::fp128 { return aXp::tan(x); },
           [](const aXp::fp128v& x) -> aXp::fp128v { return aXp::tan(x); },
           [](const aXp::fp256& x) -> aXp::fp256 { return aXp::tan(x); },
           [](const aXp::fp256v& x) -> aXp::fp256v { return aXp::tan(x); },
           f_trig, d_trig, q_trig, q256_trig),

        mf("exp",
           [](float x)  -> float  { return std::exp(x); },
           [](double x) -> double { return std::exp(x); },
           [](const aXp::fp128& x) -> aXp::fp128 { return aXp::exp(x); },
           [](const aXp::fp128v& x) -> aXp::fp128v { return aXp::exp(x); },
           [](const aXp::fp256& x) -> aXp::fp256 { return aXp::exp(x); },
           [](const aXp::fp256v& x) -> aXp::fp256v { return aXp::exp(x); },
           f_exp, d_exp, q_exp, q256_exp),

        mf("log",
           [](float x)  -> float  { return std::log(x); },
           [](double x) -> double { return std::log(x); },
           [](const aXp::fp128& x) -> aXp::fp128 { return aXp::log(x); },
           [](const aXp::fp128v& x) -> aXp::fp128v { return aXp::log(x); },
           [](const aXp::fp256& x) -> aXp::fp256 { return aXp::log(x); },
           [](const aXp::fp256v& x) -> aXp::fp256v { return aXp::log(x); },
           f_pos, d_pos, q_pos, q256_pos),

        mf("sqrt",
           [](float x)  -> float  { return std::sqrt(x); },
           [](double x) -> double { return std::sqrt(x); },
           [](const aXp::fp128& x) -> aXp::fp128 { return aXp::sqrt(x); },
           [](const aXp::fp128v& x) -> aXp::fp128v { return aXp::sqrt(x); },
           [](const aXp::fp256& x) -> aXp::fp256 { return aXp::sqrt(x); },
           [](const aXp::fp256v& x) -> aXp::fp256v { return aXp::sqrt(x); },
           f_pos, d_pos, q_pos, q256_pos),
    };

    // ── Print table ──────────────────────────────────────────────────

    // Build header strings with actual widths
    char hdr_qv[32], hdr_q256v[32];
    std::snprintf(hdr_qv, sizeof(hdr_qv), "fp128v (x%d)", QVW);
    std::snprintf(hdr_q256v, sizeof(hdr_q256v), "fp256v (x%d)", Q256VW);
    std::printf("  %-8s │ %10s │ %10s │ %11s │ %13s │ %11s │ %13s\n",
                "", "float", "double", "fp128", hdr_qv, "fp256", hdr_q256v);
    // Patch width into header manually
    std::printf("  %-8s │ %4s %5s │ %4s %5s │ %5s %5s │ %5s %5s Sp │ %5s %5s │ %5s %5s Sp\n",
                "func", "ns", "×sub", "ns", "×sub", "ns", "×sub",
                "ns/e", "×sub", "ns", "×sub", "ns/e", "×sub");
    std::printf("  ─────────┼────────────┼────────────┼─────────────┼───────────────┼─────────────┼───────────────\n");

    for (const auto& r : rows) {
        double sp_qv = (r.ns_q > 0 && r.ns_qv > 0) ? r.ns_q / r.ns_qv : 0;
        double sp_q256v = (r.ns_q256 > 0 && r.ns_q256v > 0) ? r.ns_q256 / r.ns_q256v : 0;
        std::printf("  %-8s │ %4.1f %4.1f× │ %4.1f %4.1f× │ %5.0f %5.1f× │ %5.1f %4.1f× %3.1f │ %5.0f %5.1f× │ %5.0f %4.1f× %3.1f\n",
                    r.name,
                    r.ns_f, r.ns_f / sub_f,
                    r.ns_d, r.ns_d / sub_d,
                    r.ns_q, r.ns_q / sub_q,
                    r.ns_qv, r.ns_qv / sub_qv, sp_qv,
                    r.ns_q256, r.ns_q256 / sub_q256,
                    r.ns_q256v, r.ns_q256v / sub_q256v, sp_q256v);
    }

    std::printf("\n  Legend: ns/e = nanoseconds per element, ×sub = cost vs same-type subtraction\n");
    std::printf("          Sp = speedup of SIMD-native vs scalar (scalar_ns / simd_ns_per_elem)\n");
    std::printf("          fp128v = %d-wide AVX2 float, fp256v = %d-wide AVX2 double\n", QVW, Q256VW);
    std::printf("          Math functions use SIMD-native Taylor/Newton kernels, not element-wise dispatch.\n");

    std::printf("\n");
    (void)fsink; (void)dsink;
}

// =========================================================================
int main()
{
    std::printf("\n");
    measure_precision();
    measure_speed();
    return 0;
}
