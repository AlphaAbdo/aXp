// SPDX-License-Identifier: MIT
/**
 * @file simd_eft_double.hpp
 * @brief Transformations sans erreur (EFT) vectorisées pour @c double
 *        via @c std::experimental::simd.
 *
 * Homologue double-précision de @c simd_eft.hpp.
 * Fournit TwoSum, FastTwoSum, TwoProd opérant sur des vecteurs SIMD
 * de @c double.
 *
 * Sur AVX2    : W = 4  voies (@c __m256d).
 * Sur AVX-512 : W = 8  voies (@c __m512d).
 *
 * @note Fichier CPU uniquement — pas de support CUDA.
 */

#ifndef AXP_SIMD_EFT_DOUBLE_HPP
#define AXP_SIMD_EFT_DOUBLE_HPP

#include <experimental/simd>
#include <cmath>
#include <utility>

namespace aXp {
namespace simd_eft_d {

namespace stdx = std::experimental;

// =========================================================================
/**
 * @brief Type SIMD double — largeur native de l'architecture cible.
 *
 *   - AVX2    : @c native_simd\<double\> = 4 voies (@c __m256d).
 *   - AVX-512 : @c native_simd\<double\> = 8 voies (@c __m512d).
 *   - SSE     : @c native_simd\<double\> = 2 voies (@c __m128d).
 */
// =========================================================================
using doublev = stdx::native_simd<double>;

/** Type de masque associé au vecteur SIMD double. */
using dmaskv  = doublev::mask_type;

/** Nombre de valeurs @c fp256 traitées simultanément. */
inline constexpr std::size_t width = doublev::size();

// =========================================================================
/**
 * @brief Valeur absolue vectorisée — sans branchement.
 */
// =========================================================================
[[nodiscard]]
inline auto vabs(doublev x) noexcept -> doublev { return stdx::abs(x); }

// =========================================================================
/**
 * @brief TwoSum vectorisé pour double — addition sans erreur, W voies.
 *
 * @par Coût  6 instructions FP64 empaquetées.
 */
// =========================================================================
[[nodiscard]]
inline auto TwoSum(doublev a, doublev b) noexcept -> std::pair<doublev, doublev>
{
    doublev s = a + b;
    doublev v = s - a;
    doublev e = (a - (s - v)) + (b - v);
    return {s, e};
}

// =========================================================================
/**
 * @brief FastTwoSum vectorisé pour double.
 *
 * @pre @f$ |a[i]| \geq |b[i]| @f$ pour toutes les voies.
 * @par Coût  3 instructions FP64 empaquetées.
 */
// =========================================================================
[[nodiscard]]
inline auto FastTwoSum(doublev a, doublev b) noexcept -> std::pair<doublev, doublev>
{
    doublev s = a + b;
    doublev e = b - (s - a);
    return {s, e};
}

// =========================================================================
/**
 * @brief Addition ordonnée vectorisée pour double.
 */
// =========================================================================
[[nodiscard]]
inline auto ordered_add(doublev a, doublev b) noexcept -> std::pair<doublev, doublev>
{
    dmaskv need_swap = vabs(a) < vabs(b);
    doublev tmp = a;
    stdx::where(need_swap, a) = b;
    stdx::where(need_swap, b) = tmp;
    return FastTwoSum(a, b);
}

// =========================================================================
/**
 * @brief TwoProd vectorisé pour double — multiplication sans erreur via FMA.
 *
 * @c std::fma(double, double, double) se compile en @c vfmadd/vfmsub
 * avec @c -march=native -mfma.
 *
 * @par Coût  2 instructions FP64 empaquetées (1 vmulpd + 1 vfmaddpd).
 */
// =========================================================================
[[nodiscard]]
inline auto TwoProd(doublev a, doublev b) noexcept -> std::pair<doublev, doublev>
{
    doublev p = a * b;
    doublev neg_p = -p;
    doublev e = doublev([&](auto i) { return std::fma(a[i], b[i], neg_p[i]); });
    return {p, e};
}

} // namespace simd_eft_d
} // namespace aXp

#endif // AXP_SIMD_EFT_DOUBLE_HPP
