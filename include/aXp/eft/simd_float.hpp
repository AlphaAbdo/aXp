// SPDX-License-Identifier: MIT
/**
 * @file simd_eft.hpp
 * @brief Transformations sans erreur (EFT) vectorisées via @c std::experimental::simd.
 *
 * Fournit les mêmes primitives EFT que @c eft.hpp (TwoSum, FastTwoSum,
 * TwoProd) mais opérant sur des vecteurs SIMD simultanément.
 *
 * Sur AVX2 cela donne 8×float par instruction ; sur AVX-512, 16×float.
 *
 * @par Principe clé
 *   Les EFT sont data-parallèles : la même séquence +, −, × s'applique
 *   indépendamment à chaque voie.  @c std::experimental::simd mappe ces
 *   opérations sur les instructions empaquetées AVX2 (@c vaddps, @c vsubps,
 *   @c vmulps, @c vfmsubps) — ×8 de débit sans aucun changement algorithmique.
 *
 * @note Fichier CPU uniquement — pas de support CUDA.
 */

#ifndef AXP_SIMD_EFT_HPP
#define AXP_SIMD_EFT_HPP

#include <experimental/simd>
#include <cmath>
#include <utility>

namespace aXp {
namespace simd_eft {

namespace stdx = std::experimental;

// =========================================================================
/**
 * @brief Type SIMD float — largeur native de l'architecture cible.
 *
 *   - AVX2    : @c native_simd\<float\> = 8 voies (@c __m256).
 *   - AVX-512 : @c native_simd\<float\> = 16 voies (@c __m512).
 *   - SSE     : @c native_simd\<float\> = 4 voies (@c __m128).
 */
// =========================================================================
using floatv = stdx::native_simd<float>;

/** Type de masque associé au vecteur SIMD. */
using maskv  = floatv::mask_type;

/** Nombre de valeurs @c fp128 traitées simultanément. */
inline constexpr std::size_t width = floatv::size();

// =========================================================================
/**
 * @brief Valeur absolue vectorisée — sans branchement.
 *
 * @param x  Vecteur d'entrée.
 * @return   @c |x| (se compile en @c vandnps + masque de signe).
 */
// =========================================================================
[[nodiscard]]
inline auto vabs(floatv x) noexcept -> floatv { return stdx::abs(x); }

// =========================================================================
/**
 * @brief TwoSum vectorisé — addition sans erreur, W voies.
 *
 * Pour chaque voie @a i :
 *   @f$ a[i] + b[i] = s[i] + e[i] @f$ exactement (arrondi fidèle).
 *
 * @param a  Premier opérande vectoriel.
 * @param b  Second opérande vectoriel.
 * @return   Paire (somme, erreur).
 *
 * @par Coût  6 instructions FP32 empaquetées (= 6 instr. AVX2 × W valeurs).
 * @par Référence  Knuth / Møller.
 */
// =========================================================================
[[nodiscard]]
inline auto TwoSum(floatv a, floatv b) noexcept -> std::pair<floatv, floatv>
{
    floatv s = a + b;
    floatv v = s - a;
    floatv e = (a - (s - v)) + (b - v);
    return {s, e};
}

// =========================================================================
/**
 * @brief FastTwoSum vectorisé — addition sans erreur, W voies.
 *
 * @pre @f$ |a[i]| \geq |b[i]| @f$ pour **toutes** les voies @a i.
 *
 * @param a  Opérande de plus grande magnitude.
 * @param b  Opérande de plus petite magnitude.
 * @return   Paire (somme, erreur).
 *
 * @par Coût  3 instructions FP32 empaquetées.
 */
// =========================================================================
[[nodiscard]]
inline auto FastTwoSum(floatv a, floatv b) noexcept -> std::pair<floatv, floatv>
{
    floatv s = a + b;
    floatv e = b - (s - a);
    return {s, e};
}

// =========================================================================
/**
 * @brief Addition ordonnée vectorisée — permutation conditionnelle puis
 *        FastTwoSum.
 *
 * Utilise @c vblendvps (1 cycle) pour la permutation — sans branchement,
 * sans divergence de voies.
 *
 * @param a  Premier opérande (magnitude quelconque).
 * @param b  Second opérande (magnitude quelconque).
 * @return   Paire (somme, erreur) avec invariant de magnitude respecté.
 */
// =========================================================================
[[nodiscard]]
inline auto ordered_add(floatv a, floatv b) noexcept -> std::pair<floatv, floatv>
{
    maskv need_swap = vabs(a) < vabs(b);
    floatv tmp = a;
    stdx::where(need_swap, a) = b;
    stdx::where(need_swap, b) = tmp;
    return FastTwoSum(a, b);
}

// =========================================================================
/**
 * @brief TwoProd vectorisé — multiplication sans erreur via FMA, W voies.
 *
 * Pour chaque voie :
 *   @f$ a[i] \times b[i] = p[i] + e[i] @f$ exactement.
 *
 * @c std::fma(a, b, −p) se compile en @c vfmsubps (FMA empaquetée) avec
 * @c -march=native.  L'option @c -ffp-contract=off n'empêche **pas**
 * les appels explicites à @c std::fma.
 *
 * @param a  Premier facteur vectoriel.
 * @param b  Second facteur vectoriel.
 * @return   Paire (produit, erreur).
 *
 * @par Coût  2 instructions FP32 empaquetées (1 vmulps + 1 vfmsubps).
 *
 * @note L'appel élément-par-élément via le constructeur lambda de
 *       @c floatv est un contournement de l'absence de @c std::fma
 *       vectorisé dans la norme @c \<experimental/simd\>.  GCC ≥ 11
 *       vectorise ce pattern en une seule instruction @c vfmaddps.
 */
// =========================================================================
[[nodiscard]]
inline auto TwoProd(floatv a, floatv b) noexcept -> std::pair<floatv, floatv>
{
    floatv p = a * b;
    // FMA élément-par-élément ; GCC vectorise en un seul vfmsubps
    floatv neg_p = -p;
    floatv e = floatv([&](auto i) { return std::fma(a[i], b[i], neg_p[i]); });
    return {p, e};
}

} // namespace simd_eft
} // namespace aXp

#endif // AXP_SIMD_EFT_HPP
