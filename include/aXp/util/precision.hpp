// SPDX-License-Identifier: MIT
/**
 * @file precision.hpp
 * @brief Precision measurement utilities — single source of truth.
 *
 * Provides functions to compute "correct bits of precision" by comparing
 * a computed value against a reference (typically MPFR).
 *
 * @note This header is MPFR-optional. If MPFR is available, include
 *       @c <mpfr.h> before this header to enable the MPFR overloads.
 */

#ifndef AXP_UTIL_PRECISION_HPP
#define AXP_UTIL_PRECISION_HPP

#include <cmath>
#include <algorithm>

namespace aXp::util {

// =========================================================================
/**
 * @brief Compute correct bits of precision between two double values.
 *
 * @param computed   The value produced by the function under test.
 * @param reference  The "exact" reference value.
 * @return Number of correct bits = −log₂(|relative error|).
 *         Returns 999.0 if the result is exact (or both are zero).
 */
// =========================================================================
inline double correct_bits(double computed, double reference) {
    if (reference == 0.0 && computed == 0.0) return 999.0;
    if (reference == 0.0) {
        double ae = std::abs(computed);
        return (ae == 0.0) ? 999.0 : -std::log2(ae);
    }
    double rel = std::abs((computed - reference) / reference);
    return (rel <= 0.0) ? 999.0 : -std::log2(rel);
}

// =========================================================================
/**
 * @brief Online statistics accumulator for precision measurements.
 *
 * Tracks min, max, sum, and count for computing summary statistics
 * over many samples.
 */
// =========================================================================
struct precision_stats {
    double min_bits = 999.0;
    double max_bits = 0.0;
    double sum_bits = 0.0;
    int    count    = 0;

    void add(double bits) {
        if (bits < 999.0) {  // Ignore exact matches in statistics
            min_bits = std::min(min_bits, bits);
            max_bits = std::max(max_bits, bits);
        }
        sum_bits += std::min(bits, 999.0);
        ++count;
    }

    [[nodiscard]] double avg() const {
        return (count > 0) ? sum_bits / count : 0.0;
    }
};

// =========================================================================
// MPFR-dependent overloads (available only if <mpfr.h> was included)
// =========================================================================
#ifdef MPFR_VERSION

/**
 * @brief Compute correct bits by comparing two MPFR values.
 *
 * @param computed   MPFR value of the computed result.
 * @param reference  MPFR value of the exact reference.
 * @param work_prec  Precision for intermediate MPFR calculations (default: 256).
 * @return Number of correct bits.
 */
inline double correct_bits_mpfr(const mpfr_t computed, const mpfr_t reference,
                                int work_prec = 256) {
    if (mpfr_zero_p(reference) && mpfr_zero_p(computed)) return 999.0;
    if (mpfr_zero_p(reference)) {
        double ae = std::abs(mpfr_get_d(computed, MPFR_RNDN));
        return (ae == 0.0) ? 999.0 : -std::log2(ae);
    }

    mpfr_t diff, abs_ref;
    mpfr_init2(diff, work_prec);
    mpfr_init2(abs_ref, work_prec);

    mpfr_sub(diff, computed, reference, MPFR_RNDN);
    mpfr_abs(diff, diff, MPFR_RNDN);
    mpfr_abs(abs_ref, reference, MPFR_RNDN);

    if (mpfr_zero_p(diff)) {
        mpfr_clear(diff); mpfr_clear(abs_ref);
        return 999.0;
    }

    mpfr_div(diff, diff, abs_ref, MPFR_RNDN);
    double rel = mpfr_get_d(diff, MPFR_RNDN);
    mpfr_clear(diff);
    mpfr_clear(abs_ref);

    return (rel <= 0.0) ? 999.0 : -std::log2(rel);
}

/**
 * @brief Convert an fp128 (4×float expansion) to MPFR.
 */
template<typename Expansion>
inline void expansion_to_mpfr(mpfr_t out, const Expansion& v, int prec = 256) {
    mpfr_set_d(out, 0.0, MPFR_RNDN);
    mpfr_t tmp;
    mpfr_init2(tmp, prec);
    for (std::size_t i = 0; i < v.limb.size(); ++i) {
        if constexpr (std::is_same_v<typename std::remove_cv_t<
                          decltype(v.limb[0])>, float>) {
            mpfr_set_flt(tmp, v.limb[i], MPFR_RNDN);
        } else {
            mpfr_set_d(tmp, v.limb[i], MPFR_RNDN);
        }
        mpfr_add(out, out, tmp, MPFR_RNDN);
    }
    mpfr_clear(tmp);
}

#endif // MPFR_VERSION

} // namespace aXp::util

#endif // AXP_UTIL_PRECISION_HPP
