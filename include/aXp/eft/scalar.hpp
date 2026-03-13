// SPDX-License-Identifier: MIT
/**
 * @file eft.hpp
 * @brief Primitives de Transformation sans Erreur (EFT) pour l'arithmétique
 *        multi-précision flottante.
 *
 * Ce fichier implémente les briques de base EFT utilisées par toute la
 * bibliothèque aXp :
 *   - @c TwoSum  — addition sans erreur (Knuth/Møller), coût : 6 flops.
 *   - @c FastTwoSum — addition sans erreur avec précondition |a| ≥ |b|,
 *     coût : 3 flops.
 *   - @c Split — décomposition d'un flottant en parties haute/basse (Dekker).
 *   - @c TwoProd — multiplication sans erreur, avec ou sans FMA matériel.
 *   - @c ordered_add — tri par magnitude puis FastTwoSum.
 *
 * @par Références
 *   - [1] T.J. Dekker, « A floating-point technique for extending the
 *         available precision », Numerische Mathematik 18, 1971.
 *   - [2] D.E. Knuth, « The Art of Computer Programming », Vol 2, §4.2.2.
 *   - [3] J.-M. Muller et al., « Handbook of Floating-Point Arithmetic »,
 *         Birkhäuser, 2e édition, 2018.
 *   - [4] T. Ogita, S.M. Rump, S. Oishi, « Accurate Sum and Dot Product »,
 *         SIAM J. Sci. Comput., 2005.
 *
 * @author  aXp — Bibliothèque multi-précision flottante
 * @version 0.1.0
 */

#ifndef AXP_EFT_HPP
#define AXP_EFT_HPP

#include "../core/traits.hpp"
#include <cmath>
#include <utility>

namespace aXp {
namespace eft {

// =========================================================================
/**
 * @brief Addition sans erreur (algorithme de Knuth/Møller).
 *
 * Étant donnés @p a, @p b ∈ F, calcule @p s, @p e ∈ F tels que :
 * @f[  a + b = s + e \quad \text{(exactement)}  @f]
 * avec @f$ s = \mathrm{fl}(a + b) @f$.
 *
 * @tparam T  Type flottant IEEE-754 (float, double).
 * @param  a  Premier opérande.
 * @param  b  Second opérande.
 * @return    Paire (somme arrondie, erreur d'arrondi).
 *
 * @par Complexité  6 flops. Aucune précondition sur les magnitudes.
 * @par Référence   [2] Knuth (1969), [3] §4.3.
 */
// =========================================================================
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto TwoSum(T a, T b) noexcept -> std::pair<T, T>
{
    T s = a + b;
    T v = s - a;
    T e = (a - (s - v)) + (b - v);
    return {s, e};
}

// =========================================================================
/**
 * @brief Addition sans erreur avec précondition de magnitude.
 *
 * @pre |a| ≥ |b| — l'appelant **doit** garantir cette condition.
 *
 * Étant donnés @p a, @p b ∈ F avec |a| ≥ |b|, calcule @p s, @p e ∈ F
 * tels que : @f$ a + b = s + e @f$ (exactement).
 *
 * @tparam T  Type flottant IEEE-754.
 * @param  a  Opérande de plus grande magnitude.
 * @param  b  Opérande de plus petite magnitude.
 * @return    Paire (somme arrondie, erreur d'arrondi).
 *
 * @par Complexité  3 flops. Plus rapide que TwoSum mais exige un tri.
 * @par Référence   [1] Dekker (1971), [3] §4.3.
 */
// =========================================================================
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto FastTwoSum(T a, T b) noexcept -> std::pair<T, T>
{
    T s = a + b;
    T e = b - (s - a);
    return {s, e};
}

// =========================================================================
/**
 * @brief Décomposition d'un flottant en parties haute et basse (Dekker).
 *
 * Décompose @p a en @p a_hi + @p a_lo où chaque partie possède au plus
 * ⌈p/2⌉ bits significatifs, de sorte que @p a_hi × b_hi soit exact dans F.
 *
 * La constante de séparation est : @f$ 2^{\lceil p/2 \rceil} + 1 @f$
 *   - float  (p=24) : ⌈24/2⌉ = 12, facteur = 2^12 + 1 = 4097.
 *   - double (p=53) : ⌈53/2⌉ = 27, facteur = 2^27 + 1 = 134217729.
 *
 * @tparam T  Type flottant IEEE-754.
 * @param  a  Valeur à décomposer.
 * @return    Paire (partie haute, partie basse).
 *
 * @par Référence  [1] Dekker (1971), [3] §4.4.
 */
// =========================================================================
namespace detail {

/** @brief Calcul compile-time du facteur de séparation de Dekker. */
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE consteval
auto split_factor() noexcept -> T
{
    constexpr int p = std::numeric_limits<T>::digits;         // 24 ou 53
    constexpr int s = (p + 1) / 2;                            // 12 ou 27
    return static_cast<T>(1 << s) + static_cast<T>(1);
}

} // namespace detail

template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto Split(T a) noexcept -> std::pair<T, T>
{
    constexpr T factor = detail::split_factor<T>();
    T c  = factor * a;
    T hi = c - (c - a);
    T lo = a - hi;
    return {hi, lo};
}

// =========================================================================
/**
 * @brief Multiplication sans erreur **sans** FMA matériel.
 *
 * Étant donnés @p a, @p b ∈ F, calcule @p p, @p e ∈ F tels que :
 * @f$ a \times b = p + e @f$ (exactement).
 * Utilise la décomposition de Dekker (@c Split).
 *
 * @tparam T  Type flottant IEEE-754.
 * @param  a  Premier facteur.
 * @param  b  Second facteur.
 * @return    Paire (produit arrondi, erreur d'arrondi).
 *
 * @par Complexité  17 flops.
 * @par Référence   [1] Dekker (1971), [3] §4.4.
 */
// =========================================================================
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto TwoProd_NoFMA(T a, T b) noexcept -> std::pair<T, T>
{
    T p = a * b;
    auto [a_hi, a_lo] = Split(a);
    auto [b_hi, b_lo] = Split(b);
    T e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    return {p, e};
}

// =========================================================================
/**
 * @brief Multiplication sans erreur **avec** FMA matériel.
 *
 * Utilise l'instruction fused multiply-add pour extraire l'erreur exacte
 * en 2 flops : @f$ e = \mathrm{fma}(a, b, -p) @f$.
 *
 * @tparam T  Type flottant IEEE-754.
 * @param  a  Premier facteur.
 * @param  b  Second facteur.
 * @return    Paire (produit arrondi, erreur d'arrondi).
 *
 * @par Complexité  2 flops.
 * @par Référence   [3] §4.4, Algorithm 3.
 */
// =========================================================================
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto TwoProd_FMA(T a, T b) noexcept -> std::pair<T, T>;

/** @cond SPECIALIZATIONS */

/** Spécialisation float — utilise @c __fmaf_rn sur GPU, @c std::fma sur CPU. */
template<>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto TwoProd_FMA<float>(float a, float b) noexcept -> std::pair<float, float>
{
    float p = a * b;
#ifdef __CUDA_ARCH__
    float e = __fmaf_rn(a, b, -p);
#else
    float e = std::fma(a, b, -p);
#endif
    return {p, e};
}

/** Spécialisation double — utilise @c __fma_rn sur GPU, @c std::fma sur CPU. */
template<>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto TwoProd_FMA<double>(double a, double b) noexcept -> std::pair<double, double>
{
    double p = a * b;
#ifdef __CUDA_ARCH__
    double e = __fma_rn(a, b, -p);
#else
    double e = std::fma(a, b, -p);
#endif
    return {p, e};
}

/** @endcond */

// =========================================================================
/**
 * @brief Point d'entrée unifié pour la multiplication sans erreur.
 *
 * Appelle @c TwoProd_FMA si le FMA matériel est disponible
 * (@c AXP_HAS_FMA == 1), sinon @c TwoProd_NoFMA (17 flops via Split).
 *
 * @tparam T  Type flottant IEEE-754.
 * @param  a  Premier facteur.
 * @param  b  Second facteur.
 * @return    Paire (produit arrondi, erreur d'arrondi).
 */
// =========================================================================
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto TwoProd(T a, T b) noexcept -> std::pair<T, T>
{
#if AXP_HAS_FMA
    return TwoProd_FMA(a, b);
#else
    return TwoProd_NoFMA(a, b);
#endif
}

// =========================================================================
/**
 * @brief Addition ordonnée : trie par magnitude puis appelle FastTwoSum.
 *
 * Échange conditionnellement @p a et @p b pour garantir |a| ≥ |b|,
 * puis délègue à @c FastTwoSum.
 *
 * @note Contient une branche (comparaison de magnitude). Pour du code
 *       SIMD sans branche, voir @c simd_eft::ordered_add.
 *
 * @tparam T  Type flottant IEEE-754.
 * @param  a  Premier opérande.
 * @param  b  Second opérande.
 * @return    Paire (somme arrondie, erreur d'arrondi).
 */
// =========================================================================
template<typename T>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto ordered_add(T a, T b) noexcept -> std::pair<T, T>
{
    if (std::abs(a) < std::abs(b)) {
        T tmp = a; a = b; b = tmp;
    }
    return FastTwoSum(a, b);
}

} // namespace eft
} // namespace aXp

#endif // AXP_EFT_HPP
