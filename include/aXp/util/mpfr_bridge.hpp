// SPDX-License-Identifier: MIT
/**
 * @file mpfr_bridge.hpp
 * @brief MPFR bridge & benchmark audit toolkit.
 *
 * This file is the *single source of truth* for everything that connects
 * aXp to MPFR and for auditing the fairness of benchmarks and tests.
 *
 * @section purpose Purpose
 *
 * When we benchmark `x + fp128(1.0f)` and declare victory, are we
 * measuring reality or an optimistically simple case?  Is the operand
 * `fp128(1.0f)` — a single non-zero limb, zero exponent spread, zero
 * renormalization cost — representative of operands our users will
 * actually encounter?
 *
 * This toolkit answers that question.
 *
 * @section contents Contents
 *
 * 1. **MPFR RAII wrapper** — `scoped_mpfr` so we stop leaking `mpfr_clear`.
 * 2. **Conversion** — generic `to_mpfr()` / `from_mpfr()` for any expansion.
 * 3. **Ground truth** — evaluate an operation at arbitrary precision.
 * 4. **Operand Complexity Analysis** — classify how "hard" an expansion is:
 *      - How many limbs are actually non-zero?
 *      - What's the exponent spread between the largest and smallest limb?
 *      - How much renormalization work does this operand cause?
 * 5. **Benchmark Bias Detection** — given a set of test operands, report
 *    whether the distribution is skewed (all-simple, all-hard, etc.).
 * 6. **Operation Cost Estimation** — predict whether a particular operation
 *    is cheap or expensive *before* running it, based on operand structure.
 *
 * @note This header requires `<mpfr.h>` to be included BEFORE it.
 *       If MPFR is not available, only the non-MPFR analysis tools compile.
 *
 * @par Example
 * @code
 *   #include <mpfr.h>
 *   #include "aXp/util/mpfr_bridge.hpp"
 *
 *   aXp::fp128 a = ...;
 *   auto profile = aXp::audit::operand_profile(a);
 *   std::printf("active limbs: %d, exponent spread: %.0f\n",
 *               profile.active_limbs, profile.exponent_spread);
 * @endcode
 */

#ifndef AXP_UTIL_MPFR_BRIDGE_HPP
#define AXP_UTIL_MPFR_BRIDGE_HPP

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <array>
#include <algorithm>
#include <numeric>
#include <limits>
#include <type_traits>

namespace aXp::audit {

// =========================================================================
// §0. Limb accessor — abstracts .limb (expansion<P>) vs .limbs (multi_precision_fp)
// =========================================================================

namespace detail {

template<typename T, typename = void>
struct has_limb_member : std::false_type {};

template<typename T>
struct has_limb_member<T, std::void_t<decltype(std::declval<const T&>().limb)>>
    : std::true_type {};

/// Returns a const reference to the limb array (works with .limb or .limbs).
template<typename Expansion>
constexpr auto& get_limbs(const Expansion& v) {
    if constexpr (has_limb_member<Expansion>::value)
        return v.limb;
    else
        return v.limbs;
}

/// Returns a mutable reference to the limb array.
template<typename Expansion>
constexpr auto& get_limbs_mut(Expansion& v) {
    if constexpr (has_limb_member<Expansion>::value)
        return v.limb;
    else
        return v.limbs;
}

/// Number of limbs in the expansion.
template<typename Expansion>
constexpr std::size_t limb_count() {
    if constexpr (has_limb_member<Expansion>::value)
        return std::tuple_size_v<std::remove_cvref_t<decltype(std::declval<Expansion>().limb)>>;
    else
        return std::tuple_size_v<std::remove_cvref_t<decltype(std::declval<Expansion>().limbs)>>;
}

} // namespace detail

// =========================================================================
// §1. Operand Complexity Analysis (no MPFR required)
// =========================================================================

/**
 * @brief Profile of a single expansion operand — how "complex" it is
 *        from an algorithmic cost perspective.
 *
 * A simple operand (e.g., `fp128(1.0f)`) has 1 active limb, zero spread,
 * and trivial renormalization.  A real-world operand after many operations
 * may have 4 active limbs with large exponent spread — causing full
 * TwoSum cascades and non-trivial cancellation.
 */
struct operand_profile {
    int    active_limbs    = 0;     ///< Number of non-zero limbs (0..N)
    double exponent_spread = 0.0;   ///< |max_exponent - min_exponent| across active limbs
    double max_magnitude   = 0.0;   ///< |largest limb|
    double min_magnitude   = 0.0;   ///< |smallest non-zero limb|
    bool   has_mixed_sign  = false; ///< True if some limbs are positive and some negative
    bool   is_canonical    = true;  ///< True if |limb[0]| >= |limb[1]| >= ... (properly sorted)
    double overlap_ratio   = 0.0;   ///< Fraction of adjacent limb pairs with overlapping bits
                                    ///< (indicates need for renormalization)

    /// Human-readable complexity class.
    enum class complexity { trivial, simple, moderate, hard, adversarial };

    [[nodiscard]] complexity classify() const {
        if (active_limbs <= 1) return complexity::trivial;
        if (active_limbs == 2 && exponent_spread < 30 && !has_mixed_sign)
            return complexity::simple;
        if (overlap_ratio > 0.5 || !is_canonical)
            return complexity::adversarial;
        if (has_mixed_sign && exponent_spread > 50)
            return complexity::hard;
        if (active_limbs >= 3 && exponent_spread > 20)
            return complexity::moderate;
        return complexity::simple;
    }

    [[nodiscard]] const char* classify_str() const {
        switch (classify()) {
            case complexity::trivial:      return "trivial";
            case complexity::simple:       return "simple";
            case complexity::moderate:     return "moderate";
            case complexity::hard:         return "hard";
            case complexity::adversarial:  return "adversarial";
        }
        return "unknown";
    }
};

/**
 * @brief Analyze the complexity of an expansion operand.
 *
 * Works with any type that has `.limb` or `.limbs` as a std::array-like member
 * (multi_precision_fp, expansion<P>, etc.)
 *
 * @tparam Expansion  Type with `.limb[i]` or `.limbs[i]` access.
 */
template<typename Expansion>
operand_profile profile_operand(const Expansion& v) {
    operand_profile p;
    constexpr std::size_t N = detail::limb_count<Expansion>();
    auto& limbs = detail::get_limbs(v);

    // Gather magnitudes of active limbs
    std::array<double, 16> mags{};  // enough for any reasonable N
    int n_active = 0;
    bool has_pos = false, has_neg = false;

    for (std::size_t i = 0; i < N; ++i) {
        double val = static_cast<double>(limbs[i]);
        if (val != 0.0) {
            mags[n_active++] = std::abs(val);
            if (val > 0) has_pos = true;
            if (val < 0) has_neg = true;
        }
    }

    p.active_limbs   = n_active;
    p.has_mixed_sign = has_pos && has_neg;

    if (n_active == 0) return p;

    // Sort magnitudes descending
    std::sort(mags.begin(), mags.begin() + n_active, std::greater<double>{});
    p.max_magnitude = mags[0];
    p.min_magnitude = mags[n_active - 1];

    // Exponent spread
    auto get_exp = [](double x) -> double {
        if (x == 0.0) return 0.0;
        return std::floor(std::log2(std::abs(x)));
    };
    p.exponent_spread = get_exp(p.max_magnitude) - get_exp(p.min_magnitude);

    // Canonical order check: |limb[0]| >= |limb[1]| >= ...
    p.is_canonical = true;
    for (std::size_t i = 0; i + 1 < N; ++i) {
        if (std::abs(static_cast<double>(limbs[i])) <
            std::abs(static_cast<double>(limbs[i + 1])) - 1e-300) {
            p.is_canonical = false;
            break;
        }
    }

    // Overlap ratio: for adjacent active limbs, check if their floating-point
    // representations overlap (the error term of limb[i] overlaps with limb[i+1]).
    // Overlap = their exponent gap is smaller than the mantissa width.
    int overlaps = 0;
    int pairs    = 0;
    for (std::size_t i = 0; i + 1 < N; ++i) {
        double a = std::abs(static_cast<double>(limbs[i]));
        double b = std::abs(static_cast<double>(limbs[i + 1]));
        if (a == 0.0 || b == 0.0) continue;

        ++pairs;
        double exp_gap = get_exp(a) - get_exp(b);
        // For float: 24-bit mantissa; for double: 53-bit mantissa
        double mantissa_bits = (sizeof(limbs[0]) <= 4) ? 24.0 : 53.0;
        if (exp_gap < mantissa_bits) ++overlaps;
    }
    p.overlap_ratio = (pairs > 0) ? static_cast<double>(overlaps) / pairs : 0.0;

    return p;
}

// =========================================================================
// §2. Operation Cost Estimation (no MPFR required)
// =========================================================================

/**
 * @brief Predicted cost class for a binary operation.
 *
 * Estimates whether `a op b` will be cheap or expensive based on
 * the structural properties of the operands — WITHOUT running the op.
 *
 * @par Why this matters
 * If your benchmark tests `x + fp128(1.0f)` (trivial RHS), the addition
 * shortcircuits: only 1 non-zero limb enters the merge-sort, the grow-
 * expansion cascade touches 4 TwoSum calls.  But `x + y` where both have
 * 4 active limbs with interleaved magnitudes requires 8-way merge + full
 * cascade — measurably slower.
 *
 * If a benchmark only uses trivial operands, its timing results are
 * *optimistic* and don't represent real workloads.
 */
struct operation_cost {
    enum class level { trivial, cheap, moderate, expensive };

    level  predicted_cost    = level::moderate;
    int    merge_inputs      = 0;    ///< Total non-zero limbs entering merge (addition)
    bool   cancellation_risk = false;///< Near-equal magnitudes with opposite signs
    bool   magnitude_gap     = false;///< Operands differ by > 50 exponent bits — small one might vanish
    double exponent_overlap  = 0.0;  ///< How much the operand ranges overlap (0=disjoint, 1=same range)

    [[nodiscard]] const char* level_str() const {
        switch (predicted_cost) {
            case level::trivial:   return "trivial";
            case level::cheap:     return "cheap";
            case level::moderate:  return "moderate";
            case level::expensive: return "expensive";
        }
        return "unknown";
    }
};

/**
 * @brief Estimate the cost of `a + b` (or `a - b`) based on operand profiles.
 */
inline operation_cost estimate_add_cost(const operand_profile& pa,
                                        const operand_profile& pb) {
    operation_cost c;
    c.merge_inputs = pa.active_limbs + pb.active_limbs;

    // Cancellation risk: both operands have similar magnitude, mixed signs
    if (pa.max_magnitude > 0 && pb.max_magnitude > 0) {
        double ratio = pa.max_magnitude / pb.max_magnitude;
        if (ratio > 0.5 && ratio < 2.0) {
            c.cancellation_risk = true;  // near-equal magnitudes → cancellation
        }

        auto get_exp = [](double x) -> double {
            return std::floor(std::log2(std::abs(x)));
        };
        double gap = std::abs(get_exp(pa.max_magnitude) - get_exp(pb.max_magnitude));
        c.magnitude_gap = (gap > 50.0);

        // Exponent overlap between the two operand ranges
        double a_lo = get_exp(pa.min_magnitude), a_hi = get_exp(pa.max_magnitude);
        double b_lo = get_exp(pb.min_magnitude), b_hi = get_exp(pb.max_magnitude);
        double overlap_lo = std::max(a_lo, b_lo);
        double overlap_hi = std::min(a_hi, b_hi);
        double total_range = std::max(a_hi, b_hi) - std::min(a_lo, b_lo);
        c.exponent_overlap = (total_range > 0)
            ? std::max(0.0, overlap_hi - overlap_lo) / total_range : 0.0;
    }

    // Predict cost
    if (c.merge_inputs <= 2 && !c.cancellation_risk)
        c.predicted_cost = operation_cost::level::trivial;
    else if (c.merge_inputs <= 4 && !c.cancellation_risk)
        c.predicted_cost = operation_cost::level::cheap;
    else if (c.cancellation_risk || c.merge_inputs >= 7)
        c.predicted_cost = operation_cost::level::expensive;
    else
        c.predicted_cost = operation_cost::level::moderate;

    return c;
}

/**
 * @brief Estimate the cost of `a * b` based on operand profiles.
 *
 * Multiplication generates N² partial products, so active limb count
 * dominates.  But magnitude spread matters too — TwoProd error terms
 * with huge exponent differences can underflow to zero.
 */
inline operation_cost estimate_mul_cost(const operand_profile& pa,
                                        const operand_profile& pb) {
    operation_cost c;
    c.merge_inputs = pa.active_limbs * pb.active_limbs;  // partial products

    if (c.merge_inputs <= 1)
        c.predicted_cost = operation_cost::level::trivial;
    else if (c.merge_inputs <= 4)
        c.predicted_cost = operation_cost::level::cheap;
    else if (c.merge_inputs <= 9)
        c.predicted_cost = operation_cost::level::moderate;
    else
        c.predicted_cost = operation_cost::level::expensive;

    return c;
}

// =========================================================================
// §3. Benchmark Bias Detection (no MPFR required)
// =========================================================================

/**
 * @brief Summary of a benchmark's operand distribution.
 *
 * After profiling all operands in a benchmark, this tells you whether
 * the test set is representative or accidentally biased.
 */
struct bias_report {
    int total_operands = 0;
    int trivial_count  = 0;
    int simple_count   = 0;
    int moderate_count = 0;
    int hard_count     = 0;
    int adversarial_count = 0;

    double avg_active_limbs    = 0.0;
    double avg_exponent_spread = 0.0;
    int    max_active_limbs    = 0;
    double max_exponent_spread = 0.0;
    int    mixed_sign_count    = 0;
    int    non_canonical_count = 0;

    /// Fraction of trivial+simple operands — higher = more biased toward easy.
    [[nodiscard]] double easy_fraction() const {
        return (total_operands > 0)
            ? static_cast<double>(trivial_count + simple_count) / total_operands
            : 0.0;
    }

    /// Is this distribution suspiciously easy?
    [[nodiscard]] bool is_biased_easy() const {
        return easy_fraction() > 0.8 && total_operands >= 10;
    }

    /// Is this distribution suspiciously hard (adversarial fuzzing)?
    [[nodiscard]] bool is_biased_hard() const {
        return (total_operands > 0) &&
               (static_cast<double>(hard_count + adversarial_count) / total_operands > 0.8);
    }

    void print(const char* label = "Benchmark") const {
        std::printf("\n=== Bias Report: %s ===\n", label);
        std::printf("  Total operands:     %d\n", total_operands);
        std::printf("  Distribution:       trivial=%d  simple=%d  moderate=%d  "
                    "hard=%d  adversarial=%d\n",
                    trivial_count, simple_count, moderate_count,
                    hard_count, adversarial_count);
        std::printf("  Easy fraction:      %.1f%%\n", easy_fraction() * 100.0);
        std::printf("  Avg active limbs:   %.2f\n", avg_active_limbs);
        std::printf("  Avg exponent spread:%.1f bits\n", avg_exponent_spread);
        std::printf("  Mixed sign:         %d (%.1f%%)\n",
                    mixed_sign_count,
                    total_operands > 0 ? 100.0 * mixed_sign_count / total_operands : 0.0);
        std::printf("  Non-canonical:      %d\n", non_canonical_count);
        if (is_biased_easy())
            std::printf("  *** WARNING: >80%% trivial/simple — results may be optimistic ***\n");
        if (is_biased_hard())
            std::printf("  *** WARNING: >80%% hard/adversarial — results may be pessimistic ***\n");
    }
};

/**
 * @brief Accumulate operand profiles into a bias report.
 *
 * @code
 *   aXp::audit::bias_reporter reporter;
 *   for (auto& x : test_operands)
 *       reporter.add(x);
 *   reporter.report().print("my_benchmark");
 * @endcode
 */
struct bias_reporter {
    bias_report r;
    double sum_active  = 0.0;
    double sum_spread  = 0.0;

    template<typename Expansion>
    void add(const Expansion& v) {
        auto p = profile_operand(v);
        add_profile(p);
    }

    void add_profile(const operand_profile& p) {
        ++r.total_operands;
        sum_active += p.active_limbs;
        sum_spread += p.exponent_spread;
        r.max_active_limbs    = std::max(r.max_active_limbs, p.active_limbs);
        r.max_exponent_spread = std::max(r.max_exponent_spread, p.exponent_spread);
        if (p.has_mixed_sign) ++r.mixed_sign_count;
        if (!p.is_canonical)  ++r.non_canonical_count;

        switch (p.classify()) {
            case operand_profile::complexity::trivial:     ++r.trivial_count; break;
            case operand_profile::complexity::simple:      ++r.simple_count; break;
            case operand_profile::complexity::moderate:     ++r.moderate_count; break;
            case operand_profile::complexity::hard:         ++r.hard_count; break;
            case operand_profile::complexity::adversarial:  ++r.adversarial_count; break;
        }
    }

    [[nodiscard]] bias_report report() const {
        bias_report out = r;
        if (r.total_operands > 0) {
            out.avg_active_limbs    = sum_active / r.total_operands;
            out.avg_exponent_spread = sum_spread / r.total_operands;
        }
        return out;
    }
};

// =========================================================================
// §4. Operand Generators — create operands of known complexity
// =========================================================================

/**
 * @brief Generate a "trivial" operand: only limb[0] is non-zero.
 *
 * This is what `fp128(1.0f)` or `fp128(3.14f)` gives you.
 * Benchmarks using only these operands are testing the BEST case.
 */
template<typename Expansion>
Expansion make_trivial(double value) {
    Expansion v{};
    auto& limbs = detail::get_limbs_mut(v);
    using T = std::remove_reference_t<decltype(limbs[0])>;
    limbs[0] = static_cast<T>(value);
    return v;
}

/**
 * @brief Generate a "hard" operand: all 4 limbs active, with large
 *        exponent spread and mixed signs.
 *
 * This is what you get after many chained operations (e.g.,
 * `5e8 - 3e-10 + 1.7e3 - 4.2e-7`).  If your benchmark never tests
 * this kind of operand, your timing results are optimistic.
 */
template<typename Expansion>
Expansion make_hard(double base = 1.0) {
    Expansion v{};
    auto& limbs = detail::get_limbs_mut(v);
    using T = std::remove_reference_t<decltype(limbs[0])>;

    // 4 active limbs with large exponent spread and mixed signs
    limbs[0] = static_cast<T>(base * 5.0e8);
    limbs[1] = static_cast<T>(base * -3.0e-2);
    limbs[2] = static_cast<T>(base * 1.7e-10);
    limbs[3] = static_cast<T>(base * -4.2e-18);
    return v;
}

/**
 * @brief Generate a "cancellation" pair: two operands that nearly cancel
 *        when added, destroying most significant bits.
 *
 * This is the WORST case for addition — the result has almost no
 * precision.  If your benchmark doesn't include this, you're missing
 * the scenario where EFT error terms matter most.
 */
template<typename Expansion>
std::pair<Expansion, Expansion> make_cancellation_pair(double value = 1.0) {
    Expansion a{}, b{};
    auto& la = detail::get_limbs_mut(a);
    auto& lb = detail::get_limbs_mut(b);
    using T = std::remove_reference_t<decltype(la[0])>;

    // a ≈ value, b ≈ -value + tiny perturbation → a + b ≈ tiny
    la[0] = static_cast<T>(value);
    la[1] = static_cast<T>(value * 1e-8);
    lb[0] = static_cast<T>(-value);
    lb[1] = static_cast<T>(value * 2e-8);  // the interesting part
    return {a, b};
}


// =========================================================================
// §5. MPFR Bridge — conversion & ground truth (requires <mpfr.h>)
// =========================================================================
#ifdef MPFR_VERSION

/**
 * @brief RAII wrapper for an `mpfr_t` variable.
 *
 * Prevents the chronic mpfr_clear leak that happens when you
 * have 20 mpfr_t variables and forget to clear one.
 */
struct scoped_mpfr {
    mpfr_t val;

    explicit scoped_mpfr(int prec = 256) { mpfr_init2(val, prec); }
    ~scoped_mpfr()                       { mpfr_clear(val); }

    // Implicit conversion to mpfr_ptr for seamless MPFR API use
    operator mpfr_ptr()             { return val; }
    operator mpfr_srcptr() const    { return val; }

    // Non-copyable, movable
    scoped_mpfr(const scoped_mpfr&) = delete;
    scoped_mpfr& operator=(const scoped_mpfr&) = delete;
    scoped_mpfr(scoped_mpfr&&) = default;
    scoped_mpfr& operator=(scoped_mpfr&&) = default;

    /// Set from double
    void set(double d, mpfr_rnd_t rnd = MPFR_RNDN) { mpfr_set_d(val, d, rnd); }

    /// Set from float
    void set(float f, mpfr_rnd_t rnd = MPFR_RNDN)  { mpfr_set_flt(val, f, rnd); }

    /// Get as double
    [[nodiscard]] double to_double(mpfr_rnd_t rnd = MPFR_RNDN) const {
        return mpfr_get_d(val, rnd);
    }
};

/**
 * @brief Convert any expansion type to MPFR (exact sum of limbs).
 *
 * Works with multi_precision_fp (.limbs), expansion<P> (.limb), or any
 * type with an array-like limb member.
 *
 * @param[out] out   Pre-initialized MPFR variable to store result.
 * @param[in]  v     The expansion to convert.
 * @param      prec  Working precision (bits).
 */
template<typename Expansion>
void to_mpfr(mpfr_t out, const Expansion& v, int prec = 256) {
    constexpr std::size_t N = detail::limb_count<Expansion>();
    auto& limbs = detail::get_limbs(v);
    using limb_t = std::remove_cvref_t<decltype(limbs[0])>;

    mpfr_set_d(out, 0.0, MPFR_RNDN);
    mpfr_t tmp;
    mpfr_init2(tmp, prec);
    for (std::size_t i = 0; i < N; ++i) {
        if constexpr (std::is_same_v<limb_t, float>) {
            mpfr_set_flt(tmp, limbs[i], MPFR_RNDN);
        } else {
            mpfr_set_d(tmp, limbs[i], MPFR_RNDN);
        }
        mpfr_add(out, out, tmp, MPFR_RNDN);
    }
    mpfr_clear(tmp);
}

/**
 * @brief Convenience: convert expansion → scoped_mpfr.
 */
template<typename Expansion>
scoped_mpfr to_mpfr(const Expansion& v, int prec = 256) {
    scoped_mpfr m(prec);
    to_mpfr(m.val, v, prec);
    return m;
}

/**
 * @brief Convert an MPFR value back into an expansion.
 *
 * Each limb is obtained by extracting the double/float nearest value,
 * subtracting it from the MPFR remainder, and repeating.
 * This produces a non-overlapping expansion if prec is sufficient.
 *
 * @tparam Expansion  Target expansion type.
 * @param  m          Source MPFR value.
 * @return The expansion approximating @p m.
 */
template<typename Expansion>
Expansion from_mpfr(mpfr_srcptr m, int prec = 256) {
    Expansion v{};
    constexpr std::size_t N = detail::limb_count<Expansion>();
    auto& limbs = detail::get_limbs_mut(v);
    using limb_t = std::remove_reference_t<decltype(limbs[0])>;

    mpfr_t rem;
    mpfr_init2(rem, prec);
    mpfr_set(rem, m, MPFR_RNDN);

    for (std::size_t i = 0; i < N; ++i) {
        if constexpr (std::is_same_v<limb_t, float>) {
            float f = mpfr_get_flt(rem, MPFR_RNDN);
            limbs[i] = f;
            mpfr_sub_d(rem, rem, static_cast<double>(f), MPFR_RNDN);
        } else {
            double d = mpfr_get_d(rem, MPFR_RNDN);
            limbs[i] = d;
            mpfr_sub_d(rem, rem, d, MPFR_RNDN);
        }
    }
    mpfr_clear(rem);
    return v;
}

/**
 * @brief Compute correct bits of precision between computed and reference MPFR values.
 *
 * @note This is the *canonical* implementation. All other correct_bits_mpfr
 *       functions (in bench_math.cpp, etc.) should be replaced by this one.
 */
inline double correct_bits_mpfr(mpfr_srcptr computed, mpfr_srcptr reference,
                                int work_prec = 256) {
    if (mpfr_zero_p(reference) && mpfr_zero_p(computed)) return 999.0;
    if (mpfr_zero_p(reference)) {
        double ae = std::abs(mpfr_get_d(computed, MPFR_RNDN));
        return (ae == 0.0) ? 999.0 : -std::log2(ae);
    }

    scoped_mpfr diff(work_prec), abs_ref(work_prec);
    mpfr_sub(diff, computed, reference, MPFR_RNDN);
    mpfr_abs(diff, diff, MPFR_RNDN);
    mpfr_abs(abs_ref, reference, MPFR_RNDN);

    if (mpfr_zero_p(diff)) return 999.0;

    mpfr_div(diff, diff, abs_ref, MPFR_RNDN);
    double rel = mpfr_get_d(diff, MPFR_RNDN);
    return (rel <= 0.0) ? 999.0 : -std::log2(rel);
}

/**
 * @brief One-shot: compute correct bits of an expansion vs MPFR ground truth.
 *
 * @param v         The aXp expansion to evaluate.
 * @param expected  The MPFR ground-truth value.
 * @param prec      Working precision for conversion.
 */
template<typename Expansion>
double correct_bits_vs_mpfr(const Expansion& v, mpfr_srcptr expected, int prec = 256) {
    scoped_mpfr computed(prec);
    to_mpfr(computed.val, v, prec);
    return correct_bits_mpfr(computed, expected, prec);
}

/**
 * @brief Full audit of one operation: profile operands, estimate cost,
 *        measure actual precision against MPFR.
 *
 * @code
 *   scoped_mpfr ref(256);
 *   mpfr_add(ref, ma, mb, MPFR_RNDN);  // ground truth
 *   auto audit = aXp::audit::audit_operation(a, b, result, ref);
 *   audit.print("fp128 addition");
 * @endcode
 */
template<typename Expansion>
struct operation_audit {
    operand_profile  lhs_profile;
    operand_profile  rhs_profile;
    operand_profile  result_profile;
    operation_cost   cost;
    double           correct_bits = 0.0;

    void print(const char* label = "operation") const {
        std::printf("\n--- Audit: %s ---\n", label);
        std::printf("  LHS:    %s  (limbs=%d, spread=%.0f)\n",
                    lhs_profile.classify_str(), lhs_profile.active_limbs,
                    lhs_profile.exponent_spread);
        std::printf("  RHS:    %s  (limbs=%d, spread=%.0f)\n",
                    rhs_profile.classify_str(), rhs_profile.active_limbs,
                    rhs_profile.exponent_spread);
        std::printf("  Cost:   %s  (merge=%d, cancel=%s)\n",
                    cost.level_str(), cost.merge_inputs,
                    cost.cancellation_risk ? "YES" : "no");
        std::printf("  Result: %s  (limbs=%d)\n",
                    result_profile.classify_str(), result_profile.active_limbs);
        std::printf("  Precision: %.1f correct bits\n", correct_bits);
    }
};

template<typename Expansion>
operation_audit<Expansion> audit_add(const Expansion& a, const Expansion& b,
                                     const Expansion& result,
                                     mpfr_srcptr expected, int prec = 256) {
    operation_audit<Expansion> aud;
    aud.lhs_profile    = profile_operand(a);
    aud.rhs_profile    = profile_operand(b);
    aud.result_profile = profile_operand(result);
    aud.cost           = estimate_add_cost(aud.lhs_profile, aud.rhs_profile);
    aud.correct_bits   = correct_bits_vs_mpfr(result, expected, prec);
    return aud;
}

template<typename Expansion>
operation_audit<Expansion> audit_mul(const Expansion& a, const Expansion& b,
                                     const Expansion& result,
                                     mpfr_srcptr expected, int prec = 256) {
    operation_audit<Expansion> aud;
    aud.lhs_profile    = profile_operand(a);
    aud.rhs_profile    = profile_operand(b);
    aud.result_profile = profile_operand(result);
    aud.cost           = estimate_mul_cost(aud.lhs_profile, aud.rhs_profile);
    aud.correct_bits   = correct_bits_vs_mpfr(result, expected, prec);
    return aud;
}

#endif // MPFR_VERSION

} // namespace aXp::audit

#endif // AXP_UTIL_MPFR_BRIDGE_HPP
