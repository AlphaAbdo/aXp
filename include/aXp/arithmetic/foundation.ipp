// SPDX-License-Identifier: MIT
/**
 * @file foundation.ipp
 * @brief Foundation arithmetic — generic N-limb correctness-first implementation.
 *
 * This is the *foundation* of the entire aXp library: the canonical,
 * maximally-precise, arbitrary-N expansion arithmetic.  Every optimized
 * path (HLB, SIMD, GPU) is validated against these algorithms.
 *
 * Included from @c multi_precision_fp.hpp and @c core/expansion.hpp.
 * When N == 4, the operators use the optimized path (@c optimized.ipp)
 * instead of these generic functions.
 *
 * @par Méthodologie
 *   - **Addition / Soustraction** : fusion de deux expansions à N limbs
 *     triées par magnitude, puis cascade TwoSum (grow-expansion).
 *   - **Multiplication** : convolution des paires de limbs via TwoProd,
 *     tri par magnitude, accumulation TwoSum.
 *   - **Division** : division longue itérative — à chaque itération on
 *     calcule un quotient approché, on met à jour le reste par
 *     multiplication-soustraction.
 *
 * @par Références
 *   - [1] Shewchuk, « Adaptive Precision Floating-Point Arithmetic », 1997.
 *   - [2] Priest, « On Properties of Floating Point Arithmetics », 1992.
 *   - [3] Hida-Li-Bailey, « Quad-Double Arithmetic », 2000.
 */

#ifndef AXP_FOUNDATION_IPP
#define AXP_FOUNDATION_IPP

// Included from multi_precision_fp.hpp / expansion.hpp — do not include directly.

namespace aXp {
namespace detail {

// =========================================================================
/**
 * @brief Addition de référence : fusion de deux expansions N-limbs.
 *
 * @par Algorithme
 *   1. Copier les 2N limbs dans un buffer de travail.
 *   2. Trier par magnitude décroissante (insertion sort — M petit).
 *   3. Accumuler par cascade TwoSum (grow-expansion) → N limbs résultat.
 *   4. Renormalize (2 passes : bottom-up + top-down).
 *
 * @tparam Limb  Type flottant IEEE-754 (@c float, @c double).
 * @tparam N     Nombre de limbs dans chaque opérande.
 * @param  a     Première expansion.
 * @param  b     Seconde expansion.
 * @return Somme renormalisée a + b.
 */
// =========================================================================
template<typename Limb, std::size_t N>
AXP_HOST_DEVICE constexpr
auto ref_add(const std::array<Limb, N>& a,
             const std::array<Limb, N>& b) noexcept
    -> std::array<Limb, N>
{
    // --- Étape 1 : fusion des 2N composantes ---
    constexpr std::size_t M = 2 * N;
    Limb work[M];
    for (std::size_t i = 0; i < N; ++i) {
        work[i]     = a[i];
        work[N + i] = b[i];
    }

    // --- Étape 2 : tri par magnitude décroissante (insertion sort) ---
    for (std::size_t i = 1; i < M; ++i) {
        Limb key     = work[i];
        Limb key_abs = std::abs(key);
        std::size_t j = i;
        while (j > 0 && std::abs(work[j - 1]) < key_abs) {
            work[j] = work[j - 1];
            --j;
        }
        work[j] = key;
    }

    // --- Étape 3 : accumulation grow-expansion via TwoSum ---
    std::array<Limb, N> result{};
    result[0] = work[0];

    for (std::size_t k = 1; k < M; ++k) {
        Limb carry = work[k];
        for (std::size_t i = 0; i < N; ++i) {
            auto [s, e] = eft::TwoSum(result[i], carry);
            result[i] = s;
            carry = e;
        }
        // Débordement vers ±∞ : propager proprement
        if (!std::isfinite(result[0])) {
            for (std::size_t i = 1; i < N; ++i) result[i] = Limb(0);
            return result;
        }
        // carry est tronqué (au-delà de la précision N-limbs)
    }

    // --- Étape 4 : renormalize 2 passes ---
    // Pass bottom-up : TwoSum cascade
    for (std::size_t i = N - 1; i > 0; --i) {
        auto [s, e] = eft::TwoSum(result[i - 1], result[i]);
        result[i - 1] = s;
        result[i]     = e;
    }
    // Pass top-down : FastTwoSum cascade
    for (std::size_t i = 0; i + 1 < N; ++i) {
        auto [s, e] = eft::FastTwoSum(result[i], result[i + 1]);
        result[i]     = s;
        result[i + 1] = e;
    }

    return result;
}

// =========================================================================
/**
 * @brief Soustraction de référence :  a − b  =  a + (−b).
 *
 * @tparam Limb  Type flottant IEEE-754.
 * @tparam N     Nombre de limbs.
 * @param  a     Expansion gauche.
 * @param  b     Expansion droite.
 * @return Différence renormalisée a − b.
 */
// =========================================================================
template<typename Limb, std::size_t N>
AXP_HOST_DEVICE constexpr
auto ref_sub(const std::array<Limb, N>& a,
             const std::array<Limb, N>& b) noexcept
    -> std::array<Limb, N>
{
    std::array<Limb, N> neg_b;
    for (std::size_t i = 0; i < N; ++i)
        neg_b[i] = -b[i];
    return ref_add(a, neg_b);
}

// =========================================================================
/**
 * @brief Multiplication de référence : convolution N × N.
 *
 * @par Algorithme
 *   1. Calculer tous les produits partiels @f$ a[i] \times b[j] @f$ via
 *      TwoProd → jusqu'à @f$ 2N^2 @f$ termes.
 *   2. Trier les termes par magnitude décroissante.
 *   3. Accumuler dans N limbs par cascade TwoSum.
 *   4. Renormalize (2 passes).
 *
 * @tparam Limb  Type flottant IEEE-754.
 * @tparam N     Nombre de limbs.
 * @param  a     Facteur gauche.
 * @param  b     Facteur droit.
 * @return Produit renormalisé a × b.
 *
 * @par Complexité
 *   @f$ O(N^2) @f$ appels à TwoProd + tri + accumulation.
 *
 * @par Référence  [3] Hida-Li-Bailey §3 (généralisé).
 */
// =========================================================================
template<typename Limb, std::size_t N>
AXP_HOST_DEVICE constexpr
auto ref_mul(const std::array<Limb, N>& a,
             const std::array<Limb, N>& b) noexcept
    -> std::array<Limb, N>
{
    constexpr std::size_t MAX_TERMS = N * N * 2;
    Limb terms[MAX_TERMS];
    std::size_t term_count = 0;

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            if (i + j < 2 * N) {
                auto [p, e] = eft::TwoProd(a[i], b[j]);
                terms[term_count++] = p;
                if (i + j + 1 < 2 * N) {
                    terms[term_count++] = e;
                }
            }
        }
    }

    // Tri par magnitude décroissante (insertion sort)
    for (std::size_t i = 1; i < term_count; ++i) {
        Limb key     = terms[i];
        Limb key_abs = std::abs(key);
        std::size_t j = i;
        while (j > 0 && std::abs(terms[j - 1]) < key_abs) {
            terms[j] = terms[j - 1];
            --j;
        }
        terms[j] = key;
    }

    // Accumulation dans N limbs
    std::array<Limb, N> result{};
    result[0] = terms[0];

    for (std::size_t k = 1; k < term_count; ++k) {
        Limb carry = terms[k];
        for (std::size_t i = 0; i < N; ++i) {
            auto [s, e] = eft::TwoSum(result[i], carry);
            result[i] = s;
            carry = e;
        }
    }

    // Renormalize 2 passes
    for (std::size_t i = N - 1; i > 0; --i) {
        auto [s, e] = eft::TwoSum(result[i - 1], result[i]);
        result[i - 1] = s;
        result[i]     = e;
    }
    for (std::size_t i = 0; i + 1 < N; ++i) {
        auto [s, e] = eft::FastTwoSum(result[i], result[i + 1]);
        result[i]     = s;
        result[i + 1] = e;
    }

    return result;
}

// =========================================================================
/**
 * @brief Division de référence : division longue itérative.
 *
 * @par Algorithme  (Hida-Li-Bailey §5)
 *   Pour i = 0 .. N−1 :
 *     1. @f$ q[i] \leftarrow r[0] / b[0] @f$  (quotient approximatif)
 *     2. @f$ r \leftarrow r - q[i] \cdot b @f$  (mise à jour du reste)
 *   Puis renormaliser q.
 *
 * Chaque itération capture un limb entier (~24 bits pour float,
 * ~53 bits pour double).  Après N itérations on atteint la précision
 * totale de l'expansion.
 *
 * @tparam Limb  Type flottant IEEE-754.
 * @tparam N     Nombre de limbs.
 * @param  a     Dividende.
 * @param  b     Diviseur.
 * @return Quotient renormalisé a ÷ b.
 *
 * @pre @c b[0] ≠ 0 (sinon retourne NaN ou ±∞ selon le cas).
 */
// =========================================================================
template<typename Limb, std::size_t N>
AXP_HOST_DEVICE constexpr
auto ref_div(const std::array<Limb, N>& a,
             const std::array<Limb, N>& b) noexcept
    -> std::array<Limb, N>
{
    // Gestion division par zéro
    if (b[0] == Limb(0)) {
        std::array<Limb, N> result{};
        if (a[0] == Limb(0)) {
            result[0] = Limb(0) / Limb(0);  // 0/0 → NaN
        } else {
            result[0] = a[0] / Limb(0);     // x/0 → ±∞
        }
        return result;
    }

    std::array<Limb, N> q{};     // limbs du quotient
    std::array<Limb, N> r = a;   // remainder courant

    for (std::size_t i = 0; i < N; ++i) {
        q[i] = r[0] / b[0];

        // Calcul q[i] × b
        std::array<Limb, N> qb{};
        qb[0] = q[i];
        for (std::size_t j = 1; j < N; ++j) qb[j] = Limb(0);

        std::array<Limb, N> prod = ref_mul(qb, b);

        // r = r − prod
        r = ref_sub(r, prod);
    }

    // Renormalize du quotient (2 passes)
    for (std::size_t i = N - 1; i > 0; --i) {
        auto [s, e] = eft::TwoSum(q[i - 1], q[i]);
        q[i - 1] = s;
        q[i]     = e;
    }
    for (std::size_t i = 0; i + 1 < N; ++i) {
        auto [s, e] = eft::FastTwoSum(q[i], q[i + 1]);
        q[i]     = s;
        q[i + 1] = e;
    }

    return q;
}

} // namespace detail
} // namespace aXp

#endif // AXP_FOUNDATION_IPP
