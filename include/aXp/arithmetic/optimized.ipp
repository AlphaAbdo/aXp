// SPDX-License-Identifier: MIT
/**
 * @file optimized_impl.ipp
 * @brief Algorithmes optimisés d'expansion 4-limbs — template sur Policy.
 *
 * Algorithmes 4-limbs unifiés, paramétrés par la politique
 * arithmétique (cf. @c arith_policy.hpp).  Sert les chemins scalaires
 * (@c ScalarPolicy\<float\>, @c ScalarPolicy\<double\>) et SIMD
 * (@c SimdFloatPolicy) à partir du même code source.
 *
 * Les fonctions @c renorm4, @c add4, @c sub4, @c mul4, @c scalar_mul4,
 * @c div4 sont identiques quelle que soit la politique — seuls les
 * types et les primitives EFT changent.
 *
 * @tparam Policy  Politique fournissant
 *   @c element_type, @c TwoSum, @c FastTwoSum, @c TwoProd, @c is_finite.
 *
 * @par Algorithmes
 *   - Addition : 3 étages de TwoSum + renorm4.  ~30 flops.
 *   - Multiplication : accumulation en 4 niveaux (0–3).  ~193 flops.
 *   - Division : division longue itérative (4 étapes).  ~680 flops.
 *   - Renorm : 2 passes (bottom-up + top-down).
 *
 * @par Références
 *   - [1] Hida, Li, Bailey, « Quad-Double Arithmetic », 2000.
 *   - [2] Joldes, Muller, Popescu, « Tight and Rigorous Error Bounds », 2017.
 *   - [3] Dekker, « A floating-point technique for extending precision », 1971.
 */

#ifndef AXP_OPTIMIZED_IMPL_IPP
#define AXP_OPTIMIZED_IMPL_IPP

#include <array>
#include <type_traits>

namespace aXp {
namespace opt {

// =========================================================================
/**
 * @brief Garde : teste si les limbs contiennent des valeurs non-finies.
 *
 * @tparam Policy  Politique arithmétique.
 * @param a  Première expansion 4-limbs.
 * @param b  Seconde expansion 4-limbs.
 * @return   @c true si au moins un limb est ±∞ ou NaN.
 */
// =========================================================================
template<typename Policy>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto needs_fallback(const std::array<typename Policy::element_type, 4>& a,
                    const std::array<typename Policy::element_type, 4>& b) noexcept -> bool
{
    for (std::size_t i = 0; i < 4; ++i) {
        if (!Policy::is_finite(a[i]) || !Policy::is_finite(b[i]))
            return true;
    }
    return false;
}

// =========================================================================
/**
 * @brief Renormalize spécialisée 4-limbs.
 *
 * Algorithme en deux passes (Hida-Li-Bailey [1]) :
 *   - **Pass bottom-up** : cascade TwoSum de limbs[3] → limbs[0].
 *   - **Pass top-down** : cascade FastTwoSum de limbs[0] → limbs[3].
 *
 * @tparam Policy  Politique arithmétique.
 * @param[in,out] a  Limbe 0 (plus grande magnitude).
 * @param[in,out] b  Limbe 1.
 * @param[in,out] c  Limbe 2.
 * @param[in,out] d  Limbe 3 (plus petite magnitude).
 */
// =========================================================================
template<typename Policy>
AXP_HOST_DEVICE constexpr
void renorm4(typename Policy::element_type& a,
             typename Policy::element_type& b,
             typename Policy::element_type& c,
             typename Policy::element_type& d) noexcept
{
    using E = typename Policy::element_type;
    // Pass bottom-up
    auto [s3, e3] = Policy::TwoSum(c, d);
    auto [s2, e2] = Policy::TwoSum(b, s3);
    auto [s1, e1] = Policy::TwoSum(a, s2);

    a = s1;  b = e1;  c = e2;  d = e3;

    // Pass top-down
    auto [t0, f0] = Policy::FastTwoSum(a, b);
    auto [t1, f1] = Policy::FastTwoSum(f0, c);
    auto [t2, f2] = Policy::FastTwoSum(f1, d);

    a = t0;  b = t1;  c = t2;  d = f2;
}

// =========================================================================
/**
 * @brief Addition optimisée 4-limbs + 4-limbs.
 *
 * Stratégie en 3 étages :
 *   1. TwoSum par paire sur les limbs correspondantes.
 *   2. Propagation de premier niveau des erreurs.
 *   3. Propagation de second niveau, puis renormalisation.
 *
 * @tparam Policy  Politique arithmétique.
 * @param a  Première expansion.
 * @param b  Seconde expansion.
 * @return   Somme renormalisée.
 *
 * @par Coût  ~30 flops + renorm4.
 */
// =========================================================================
template<typename Policy>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto add4(const std::array<typename Policy::element_type, 4>& a,
          const std::array<typename Policy::element_type, 4>& b) noexcept
    -> std::array<typename Policy::element_type, 4>
{
    using E = typename Policy::element_type;

    // Étage 1 : TwoSum par paire
    auto [s0, e0] = Policy::TwoSum(a[0], b[0]);
    auto [s1, e1] = Policy::TwoSum(a[1], b[1]);
    auto [s2, e2] = Policy::TwoSum(a[2], b[2]);
    auto [s3, e3] = Policy::TwoSum(a[3], b[3]);

    // Étage 2 : propagation 1er niveau
    auto [t1, f1]   = Policy::TwoSum(s1, e0);
    auto [t2a, f2a] = Policy::TwoSum(s2, e1);
    E t3a = s3 + e2;

    // Étage 3 : propagation 2nd niveau
    auto [u2, g2] = Policy::TwoSum(t2a, f1);
    E u3 = t3a + f2a + g2 + e3;

    // Renormalize
    E r0 = s0, r1 = t1, r2 = u2, r3 = u3;
    renorm4<Policy>(r0, r1, r2, r3);

    return {r0, r1, r2, r3};
}

// =========================================================================
/**
 * @brief Soustraction optimisée :  a − b = a + (−b).
 *
 * @tparam Policy  Politique arithmétique.
 * @param a  Première expansion.
 * @param b  Seconde expansion.
 * @return   Différence renormalisée.
 */
// =========================================================================
template<typename Policy>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto sub4(const std::array<typename Policy::element_type, 4>& a,
          const std::array<typename Policy::element_type, 4>& b) noexcept
    -> std::array<typename Policy::element_type, 4>
{
    std::array<typename Policy::element_type, 4> neg_b = {-b[0], -b[1], -b[2], -b[3]};
    return add4<Policy>(a, neg_b);
}

// =========================================================================
/**
 * @brief Multiplication optimisée 4-limbs × 4-limbs.
 *
 * Accumulation en niveaux avec propagation exacte des erreurs :
 *   - **Niveau 0** : @f$ a_0 b_0 @f$ → (p0, e0) via TwoProd.
 *   - **Niveau 1** : @f$ a_0 b_1 + a_1 b_0 + e_0 @f$.
 *   - **Niveau 2** : @f$ a_0 b_2 + a_1 b_1 + a_2 b_0 @f$ + erreurs.
 *   - **Niveau 3** : somme simple des termes résiduels.
 *
 * @tparam Policy  Politique arithmétique.
 * @param a  Facteur gauche.
 * @param b  Facteur droit.
 * @return   Produit renormalisé.
 *
 * @par Coût  6 TwoProd + 8 TwoSum + 4 mul + ~12 add + renorm4 ≈ 193 flops.
 */
// =========================================================================
template<typename Policy>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto mul4(const std::array<typename Policy::element_type, 4>& a,
          const std::array<typename Policy::element_type, 4>& b) noexcept
    -> std::array<typename Policy::element_type, 4>
{
    using E = typename Policy::element_type;

    // --- Niveau 0 ---
    auto [p0, e0] = Policy::TwoProd(a[0], b[0]);

    // --- Niveau 1 ---
    auto [p01, e01] = Policy::TwoProd(a[0], b[1]);
    auto [p10, e10] = Policy::TwoProd(a[1], b[0]);

    auto [s1a, f1a] = Policy::TwoSum(p01, p10);
    auto [s1b, f1b] = Policy::TwoSum(s1a, e0);

    // --- Niveau 2 (7 termes : 3 produits + 4 erreurs) ---
    auto [p02, e02] = Policy::TwoProd(a[0], b[2]);
    auto [p11, e11] = Policy::TwoProd(a[1], b[1]);
    auto [p20, e20] = Policy::TwoProd(a[2], b[0]);

    auto [s2a, f2a] = Policy::TwoSum(p02, p11);
    auto [s2b, f2b] = Policy::TwoSum(s2a, p20);
    auto [s2c, f2c] = Policy::TwoSum(s2b, f1a);
    auto [s2d, f2d] = Policy::TwoSum(s2c, f1b);
    auto [s2e, f2e] = Policy::TwoSum(s2d, e01);
    auto [s2f, f2f] = Policy::TwoSum(s2e, e10);

    // --- Niveau 3 (somme simple — erreurs au-delà de la précision) ---
    E q3 = a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0]
         + f2a + f2b + f2c + f2d + f2e + f2f
         + e02 + e11 + e20;

    // Assemblage et renormalisation
    E r0 = p0, r1 = s1b, r2 = s2f, r3 = q3;
    renorm4<Policy>(r0, r1, r2, r3);

    return {r0, r1, r2, r3};
}

// =========================================================================
/**
 * @brief Multiplication scalaire × expansion 4-limbs.
 *
 * Beaucoup moins coûteux que @c mul4 complet — seulement N produits
 * croisés au lieu de N².
 *
 * @tparam Policy  Politique arithmétique.
 * @param s  Scalaire du type de base.
 * @param b  Expansion 4-limbs.
 * @return   Produit renormalisé s × b.
 *
 * @par Coût  3 TwoProd + 1 mul + 3 TwoSum + 3 add + renorm4 ≈ 100 flops.
 */
// =========================================================================
template<typename Policy>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto scalar_mul4(typename Policy::element_type s,
                 const std::array<typename Policy::element_type, 4>& b) noexcept
    -> std::array<typename Policy::element_type, 4>
{
    using E = typename Policy::element_type;

    auto [p0, e0] = Policy::TwoProd(s, b[0]);
    auto [p1, e1] = Policy::TwoProd(s, b[1]);
    auto [p2, e2] = Policy::TwoProd(s, b[2]);
    E p3 = s * b[3];

    auto [t1, f1]   = Policy::TwoSum(p1, e0);
    auto [t2a, f2a] = Policy::TwoSum(p2, e1);
    auto [t2b, f2b] = Policy::TwoSum(t2a, f1);
    E t3 = p3 + e2 + f2a + f2b;

    E r0 = p0, r1 = t1, r2 = t2b, r3 = t3;
    renorm4<Policy>(r0, r1, r2, r3);
    return {r0, r1, r2, r3};
}

// =========================================================================
/**
 * @brief Division optimisée : division longue avec @c scalar_mul4.
 *
 * @par Algorithme (Hida-Li-Bailey [1], §5)
 *   Pour i = 0 .. 3 :
 *     1. @f$ q[i] \leftarrow r[0] / b[0] @f$  (quotient approché).
 *     2. @f$ r \leftarrow r - \mathrm{scalar\_mul4}(q[i], b) @f$.
 *   Puis renormaliser q.
 *
 * @tparam Policy  Politique arithmétique.
 * @param a  Dividende.
 * @param b  Diviseur.
 * @return   Quotient renormalisé.
 *
 * @par Coût  4 × (1 div + scalar_mul4 + sub4) + renorm4 ≈ 680 flops.
 * @pre @c b[0] ≠ 0.
 */
// =========================================================================
template<typename Policy>
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto div4(const std::array<typename Policy::element_type, 4>& a,
          const std::array<typename Policy::element_type, 4>& b) noexcept
    -> std::array<typename Policy::element_type, 4>
{
    using E = typename Policy::element_type;

    // b == 0 → ±∞ ou NaN
    // Note: for SIMD, zero-check is done per-lane by IEEE semantics
    // so we only guard scalar case
    if constexpr (std::is_floating_point_v<E>) {
        if (b[0] == E(0)) {
            if (a[0] == E(0)) {
                E nan = E(0) / E(0);
                return {nan, Policy::zero(), Policy::zero(), Policy::zero()};
            }
            E inf = a[0] / E(0);
            return {inf, Policy::zero(), Policy::zero(), Policy::zero()};
        }
    }

    std::array<E, 4> q{};
    std::array<E, 4> r = a;

    for (int i = 0; i < 4; ++i) {
        q[i] = r[0] / b[0];
        auto prod = scalar_mul4<Policy>(q[i], b);
        r = sub4<Policy>(r, prod);
    }

    renorm4<Policy>(q[0], q[1], q[2], q[3]);
    return q;
}

} // namespace opt
} // namespace aXp

#endif // AXP_OPTIMIZED_IMPL_IPP
