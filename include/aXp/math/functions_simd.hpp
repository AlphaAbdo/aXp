// SPDX-License-Identifier: MIT
/**
 * @file math_simd.hpp
 * @brief Fonctions mathématiques SIMD-natives pour @c fp128v et @c fp256v.
 *
 * Implémente sqrt, exp, log, sin, cos et tan en utilisant directement
 * l'arithmétique vectorisée fp128v/fp256v, au lieu du dispatch
 * élément-par-élément de la version précédente.
 *
 * @par Stratégie SIMD-native
 *   La réduction d'argument (Cody-Waite, extraction de seed) reste
 *   scalaire par voie — chaque voie peut avoir un quadrant ou un
 *   exposant différent. Mais le **cœur de calcul** (séries de Taylor,
 *   itérations de Newton, élévations au carré) s'exécute entièrement
 *   en arithmétique fp128v/fp256v, exploitant le parallélisme SIMD
 *   (8 voies float AVX2 / 4 voies double AVX2).
 *
 * @par Gains attendus
 *   - Le cœur de calcul représente ~90 % du coût total de chaque
 *     fonction transcendante.
 *   - Speedup théorique pour fp128v : jusqu'à 8× sur le cœur → ~5–7×
 *     global (la réduction d'argument reste scalaire).
 *   - Speedup théorique pour fp256v : jusqu'à 4× sur le cœur → ~2.5–3.5×
 *     global.
 *
 * @par Précision
 *   Les fonctions utilisent les mêmes algorithmes que les versions
 *   scalaires (math.hpp, math256.hpp). La précision est équivalente
 *   (~93–96 bits pour fp128v, ~200–212 bits pour fp256v). De légères
 *   différences d'arrondi peuvent exister par rapport au chemin scalaire
 *   en raison de l'ordre d'évaluation des EFT vectorisés, mais restent
 *   bien en dessous du seuil de précision.
 *
 * @par Architecture
 *   @verbatim
 *   ┌─────────── sin(fp128v x) ───────────┐
 *   │  Per-lane (scalaire) :               │
 *   │    Cody-Waite → j, r                 │───→  ~10 % du coût
 *   │  Pack r_i → fp128v r_packed          │
 *   │                                      │
 *   │  SIMD-native (fp128v arithmétique) : │
 *   │    sincos_reduced_v(r_packed)        │───→  ~90 % du coût
 *   │      ├── Taylor 7 termes (fp128v)    │      (8 voies ×)
 *   │      ├── sqrt_v (Newton fp128v)      │
 *   │      └── 4 double-angle (fp128v)     │
 *   │                                      │
 *   │  Per-lane : quadrant correction      │───→  ~1 % du coût
 *   └─────────────────────────────────────┘
 *   @endverbatim
 *
 * @note Header-only, CPU uniquement.
 *
 * @author  aXp — Bibliothèque multi-précision flottante
 * @version 0.2.0
 */

#ifndef AXP_MATH_SIMD_HPP
#define AXP_MATH_SIMD_HPP

#include "functions128.hpp"
#include "functions256.hpp"
#include "../core/types.hpp"

namespace aXp {

// =========================================================================
// Helpers internes SIMD-natifs
// =========================================================================
namespace math_simd_detail {

// ─────────────────────────────────────────────────────────────────
// Renormalisation vectorisée
// ─────────────────────────────────────────────────────────────────

/**
 * @brief Renormalisation vectorisée fp128v — Hida-Li-Bailey deux passes.
 *
 * Utilise les primitives TwoSum/FastTwoSum vectorisées de simd_eft.hpp.
 */
inline void renormalize_v(fp128v& v) noexcept
{
    for (int i = 3; i > 0; --i) {
        auto [s, e] = simd_eft::TwoSum(v.limb[i - 1], v.limb[i]);
        v.limb[i - 1] = s;
        v.limb[i]     = e;
    }
    for (int i = 0; i < 3; ++i) {
        auto [s, e] = simd_eft::FastTwoSum(v.limb[i], v.limb[i + 1]);
        v.limb[i]     = s;
        v.limb[i + 1] = e;
    }
}

/**
 * @brief Renormalisation vectorisée fp256v.
 */
inline void renormalize_v(fp256v& v) noexcept
{
    for (int i = 3; i > 0; --i) {
        auto [s, e] = simd_eft_d::TwoSum(v.limb[i - 1], v.limb[i]);
        v.limb[i - 1] = s;
        v.limb[i]     = e;
    }
    for (int i = 0; i < 3; ++i) {
        auto [s, e] = simd_eft_d::FastTwoSum(v.limb[i], v.limb[i + 1]);
        v.limb[i]     = s;
        v.limb[i + 1] = e;
    }
}

// ─────────────────────────────────────────────────────────────────
// Division par petit entier — SIMD-native
// ─────────────────────────────────────────────────────────────────

/**
 * @brief Division fp128v par un petit entier — limb-par-limb avec FMA.
 *
 * Même algorithme que math_detail::div_small, mais opère sur les
 * W voies simultanément. Le diviseur est identique pour toutes les voies.
 *
 * @param x  Dividende fp128v.
 * @param n  Diviseur entier (|n| ≤ 2^{24}).
 * @return   x/n (~96 bits par voie).
 */
[[nodiscard]]
inline auto div_small_v(const fp128v& x, int n) noexcept -> fp128v
{
    using floatv = fp128v::floatv;
    float fn = static_cast<float>(n);
    floatv fnv(fn);

    floatv q0 = x.limb[0] / fnv;
    floatv r0 = floatv([&](auto i) {
        return std::fma(-float(q0[i]), fn, float(x.limb[0][i]));
    });

    floatv t1 = r0 + x.limb[1];
    floatv q1 = t1 / fnv;
    floatv r1 = floatv([&](auto i) {
        return std::fma(-float(q1[i]), fn, float(t1[i]));
    });

    floatv t2 = r1 + x.limb[2];
    floatv q2 = t2 / fnv;
    floatv r2 = floatv([&](auto i) {
        return std::fma(-float(q2[i]), fn, float(t2[i]));
    });

    floatv t3 = r2 + x.limb[3];
    floatv q3 = t3 / fnv;

    fp128v result(q0, q1, q2, q3);
    renormalize_v(result);
    return result;
}

/**
 * @brief Division fp256v par un petit entier — limb-par-limb avec FMA.
 */
[[nodiscard]]
inline auto div_small_v(const fp256v& x, int n) noexcept -> fp256v
{
    using doublev = fp256v::doublev;
    double dn = static_cast<double>(n);
    doublev dnv(dn);

    doublev q0 = x.limb[0] / dnv;
    doublev r0 = doublev([&](auto i) {
        return std::fma(-double(q0[i]), dn, double(x.limb[0][i]));
    });

    doublev t1 = r0 + x.limb[1];
    doublev q1 = t1 / dnv;
    doublev r1 = doublev([&](auto i) {
        return std::fma(-double(q1[i]), dn, double(t1[i]));
    });

    doublev t2 = r1 + x.limb[2];
    doublev q2 = t2 / dnv;
    doublev r2 = doublev([&](auto i) {
        return std::fma(-double(q2[i]), dn, double(t2[i]));
    });

    doublev t3 = r2 + x.limb[3];
    doublev q3 = t3 / dnv;

    fp256v result(q0, q1, q2, q3);
    renormalize_v(result);
    return result;
}

// ─────────────────────────────────────────────────────────────────
// Mise à l'échelle exacte — SIMD
// ─────────────────────────────────────────────────────────────────

/**
 * @brief @f$ x \cdot 2^k @f$ pour fp128v — même k pour toutes les voies.
 */
[[nodiscard]]
inline auto ldexp_v(const fp128v& x, int k) noexcept -> fp128v
{
    using floatv = fp128v::floatv;
    float scale = std::ldexp(1.0f, k);
    floatv sv(scale);
    return fp128v(x.limb[0] * sv, x.limb[1] * sv,
                  x.limb[2] * sv, x.limb[3] * sv);
}

/**
 * @brief @f$ x \cdot 2^k @f$ pour fp256v — même k pour toutes les voies.
 */
[[nodiscard]]
inline auto ldexp_v(const fp256v& x, int k) noexcept -> fp256v
{
    using doublev = fp256v::doublev;
    double scale = std::ldexp(1.0, k);
    doublev sv(scale);
    return fp256v(x.limb[0] * sv, x.limb[1] * sv,
                  x.limb[2] * sv, x.limb[3] * sv);
}

/**
 * @brief @f$ x_i \cdot 2^{k_i} @f$ pour fp128v — k distinct par voie.
 */
[[nodiscard]]
inline auto ldexp_per_lane(const fp128v& x,
                           const std::array<int, fp128v_width>& k) noexcept -> fp128v
{
    using floatv = fp128v::floatv;
    namespace stdx = std::experimental;
    constexpr auto W = fp128v_width;
    alignas(64) float scales[W];
    for (std::size_t i = 0; i < W; ++i)
        scales[i] = std::ldexp(1.0f, k[i]);
    floatv sv;
    sv.copy_from(scales, stdx::element_aligned);
    return fp128v(x.limb[0] * sv, x.limb[1] * sv,
                  x.limb[2] * sv, x.limb[3] * sv);
}

/**
 * @brief @f$ x_i \cdot 2^{k_i} @f$ pour fp256v — k distinct par voie.
 */
[[nodiscard]]
inline auto ldexp_per_lane(const fp256v& x,
                           const std::array<int, fp256v_width>& k) noexcept -> fp256v
{
    using doublev = fp256v::doublev;
    namespace stdx = std::experimental;
    constexpr auto W = fp256v_width;
    alignas(64) double scales[W];
    for (std::size_t i = 0; i < W; ++i)
        scales[i] = std::ldexp(1.0, k[i]);
    doublev sv;
    sv.copy_from(scales, stdx::element_aligned);
    return fp256v(x.limb[0] * sv, x.limb[1] * sv,
                  x.limb[2] * sv, x.limb[3] * sv);
}

// ─────────────────────────────────────────────────────────────────
// Racine carrée interne — SIMD-native
// ─────────────────────────────────────────────────────────────────

/**
 * @brief Racine carrée interne fp128v pour arguments strictement positifs.
 *
 * Graine double-précision par voie, puis Newton-Héron en SIMD.
 */
[[nodiscard]]
inline auto sqrt_positive_v(const fp128v& x) noexcept -> fp128v
{
    constexpr auto W = fp128v_width;

    // Graine par voie : std::sqrt(to_double())
    fp128v y;
    for (std::size_t i = 0; i < W; ++i) {
        fp128 lane = x.extract(i);
        y.insert(i, fp128(std::sqrt(lane.to_double())));
    }

    // Newton SIMD : y = (y + x/y) * 0.5
    fp128v half(fp128(0.5f));
    y = (y + x / y) * half;

    return y;
}

/**
 * @brief Racine carrée interne fp256v — 2 itérations Newton.
 */
[[nodiscard]]
inline auto sqrt_positive_v(const fp256v& x) noexcept -> fp256v
{
    constexpr auto W = fp256v_width;

    fp256v y;
    for (std::size_t i = 0; i < W; ++i) {
        fp256 lane = x.extract(i);
        y.insert(i, fp256(std::sqrt(lane.to_double())));
    }

    fp256v half(fp256(0.5));
    y = (y + x / y) * half;
    y = (y + x / y) * half;  // 2e itération : 53 → 106 → 212 bits

    return y;
}

// ─────────────────────────────────────────────────────────────────
// sincos_reduced SIMD — sous-réduction + Taylor sin + reconstruction √
// ─────────────────────────────────────────────────────────────────

/** @brief Paire sin/cos vectorisée fp128v. */
struct SinCosPairV_128 {
    fp128v sin_val;
    fp128v cos_val;
};

/** @brief Paire sin/cos vectorisée fp256v. */
struct SinCosPairV_256 {
    fp256v sin_val;
    fp256v cos_val;
};

/**
 * @brief sincos_reduced vectorisé pour fp128v.
 *
 * @par Algorithme (identique au scalaire math.hpp, mais en SIMD)
 *   1. Sous-réduction : @f$ t = r / 2^4 @f$.
 *   2. Taylor sin(t), 7 termes — fp128v arithmétique.
 *   3. @f$ \cos(t) = \sqrt{1 - \sin^2(t)} @f$ — fp128v.
 *   4. 4 pas de double-angle avec reconstruction @f$ \sqrt{} @f$ — fp128v.
 *
 * @param r  Arguments réduits (|r_i| ≤ π/4, un par voie).
 */
[[nodiscard]]
inline auto sincos_reduced_v(const fp128v& r) noexcept -> SinCosPairV_128
{
    constexpr int K = 4;
    fp128v t = ldexp_v(r, -K);

    // ── sin(t) : Taylor 7 termes, SIMD ──
    fp128v t2     = t * t;
    fp128v neg_t2 = -t2;
    fp128v s      = t;
    {
        fp128v term = t;
        for (int k = 1; k <= 7; ++k) {
            int denom = (2 * k) * (2 * k + 1);
            term = div_small_v(term * neg_t2, denom);
            s    = s + term;
        }
    }

    // ── cos(t) = √(1 − sin²(t)) ──
    fp128v one(fp128(1.0f));
    fp128v c = sqrt_positive_v(one - s * s);

    // ── 4 pas de double-angle avec √ ──
    for (int i = 0; i < K; ++i) {
        fp128v new_s = ldexp_v(s * c, 1);
        c = sqrt_positive_v(one - new_s * new_s);
        s = new_s;
    }

    return {s, c};
}

/**
 * @brief sincos_reduced vectorisé pour fp256v.
 *
 * K = 5 sous-réduction, 13 termes Taylor (identique à math256.hpp).
 */
[[nodiscard]]
inline auto sincos_reduced_v(const fp256v& r) noexcept -> SinCosPairV_256
{
    constexpr int K = 5;
    fp256v t = ldexp_v(r, -K);

    fp256v t2     = t * t;
    fp256v neg_t2 = -t2;
    fp256v s      = t;
    {
        fp256v term = t;
        for (int k = 1; k <= 13; ++k) {
            int denom = (2 * k) * (2 * k + 1);
            term = div_small_v(term * neg_t2, denom);
            s    = s + term;
        }
    }

    fp256v one(fp256(1.0));
    fp256v c = sqrt_positive_v(one - s * s);

    for (int i = 0; i < K; ++i) {
        fp256v new_s = ldexp_v(s * c, 1);
        c = sqrt_positive_v(one - new_s * new_s);
        s = new_s;
    }

    return {s, c};
}

} // namespace math_simd_detail

// =========================================================================
// fp128v — API publique SIMD-native
// =========================================================================

/**
 * @brief Racine carrée SIMD-native fp128v.
 *
 * Graine par voie (std::sqrt double), itération de Newton en arithmétique
 * fp128v (8 voies simultanées sur AVX2).
 *
 * @param x  Vecteur de W valeurs fp128.
 * @return   @f$ \sqrt{x_i} @f$ par voie (~96 bits).
 */
[[nodiscard]]
inline auto sqrt(const fp128v& x) noexcept -> fp128v
{
    constexpr auto W = fp128v_width;

    // Graine par voie — gestion des cas spéciaux
    fp128v y;
    for (std::size_t i = 0; i < W; ++i) {
        fp128 lane = x.extract(i);
        if (lane.is_zero() || lane.is_nan() || lane.is_inf()) {
            y.insert(i, aXp::sqrt(lane));  // scalaire : gère les cas limites
        } else if (lane.hi() < 0.0f) {
            y.insert(i, fp128(0.0f / 0.0f));
        } else {
            y.insert(i, fp128(std::sqrt(lane.to_double())));
        }
    }

    // Newton-Héron SIMD : y = (y + x/y) * 0.5
    fp128v half(fp128(0.5f));
    y = (y + x / y) * half;

    return y;
}

/**
 * @brief Exponentielle SIMD-native fp128v.
 *
 * Réduction d'argument Cody-Waite par voie (scalaire), puis série de
 * Taylor (7 termes) et 10 élévations au carré en arithmétique fp128v.
 */
[[nodiscard]]
inline auto exp(const fp128v& x) noexcept -> fp128v
{
    constexpr auto W = fp128v_width;

    // ── Réduction d'argument par voie (scalaire) ──
    fp128v r_packed;
    std::array<int, W> k_arr{};
    std::array<int, W> special{};  // 0=normal, 1=nan, 2=zero, 3=overflow, 4=underflow

    for (std::size_t i = 0; i < W; ++i) {
        fp128 lane = x.extract(i);
        if (lane.is_nan()) {
            r_packed.insert(i, fp128(0.0f));
            k_arr[i] = 0; special[i] = 1;
            continue;
        }
        if (lane.is_zero()) {
            r_packed.insert(i, fp128(0.0f));
            k_arr[i] = 0; special[i] = 2;
            continue;
        }
        double xd = lane.to_double();
        if (xd > 89.0) {
            r_packed.insert(i, fp128(0.0f));
            k_arr[i] = 0; special[i] = 3;
            continue;
        }
        if (xd < -104.0) {
            r_packed.insert(i, fp128(0.0f));
            k_arr[i] = 0; special[i] = 4;
            continue;
        }

        int ki = static_cast<int>(std::round(xd * 1.4426950408889634));
        fp128 ri = math_detail::cw_reduce(lane, ki,
            math_detail::ln2_D1, math_detail::ln2_D2, math_detail::ln2_D3);
        r_packed.insert(i, ri);
        k_arr[i] = ki;
        special[i] = 0;
    }

    // ── Sous-réduction SIMD : t = r / 2^10 ──
    constexpr int M = 10;
    fp128v t = math_simd_detail::ldexp_v(r_packed, -M);

    // ── Taylor SIMD : exp(t) = 1 + t + t²/2! + … + t⁷/7! ──
    fp128v one_v(fp128(1.0f));
    fp128v sum = one_v;
    fp128v term = one_v;
    for (int i = 1; i <= 7; ++i) {
        term = math_simd_detail::div_small_v(term * t, i);
        sum  = sum + term;
    }

    // ── 10 squarings SIMD : exp(r) = exp(t)^{2^10} ──
    for (int i = 0; i < M; ++i) {
        sum = sum * sum;
    }

    // ── Mise à l'échelle par voie : exp(x_i) = 2^{k_i} · sum_i ──
    sum = math_simd_detail::ldexp_per_lane(sum, k_arr);

    // ── Réinsertion des cas spéciaux ──
    for (std::size_t i = 0; i < W; ++i) {
        if (special[i] == 1) sum.insert(i, x.extract(i));               // NaN
        else if (special[i] == 2) sum.insert(i, fp128(1.0f));           // exp(0) = 1
        else if (special[i] == 3) sum.insert(i, fp128(std::numeric_limits<float>::infinity()));
        else if (special[i] == 4) sum.insert(i, fp128(0.0f));           // underflow
    }

    return sum;
}

/**
 * @brief Logarithme naturel SIMD-native fp128v.
 *
 * Graine par voie (std::log double), itération de Newton en SIMD :
 * @f$ y = y + x/\exp(y) - 1 @f$.
 */
[[nodiscard]]
inline auto log(const fp128v& x) noexcept -> fp128v
{
    constexpr auto W = fp128v_width;

    // Graine par voie + détection spéciale
    fp128v y;
    std::array<int, W> special{};  // 0=normal, 1=nan, 2=zero, 3=neg, 4=inf

    for (std::size_t i = 0; i < W; ++i) {
        fp128 lane = x.extract(i);
        if (lane.is_nan()) {
            y.insert(i, lane); special[i] = 1;
        } else if (lane.is_zero()) {
            y.insert(i, fp128(-std::numeric_limits<float>::infinity())); special[i] = 2;
        } else if (lane.hi() < 0.0f) {
            y.insert(i, fp128(0.0f / 0.0f)); special[i] = 3;
        } else if (lane.is_inf()) {
            y.insert(i, fp128(std::numeric_limits<float>::infinity())); special[i] = 4;
        } else {
            y.insert(i, fp128(std::log(lane.to_double()))); special[i] = 0;
        }
    }

    // Newton SIMD : y = y + (x / exp(y) - 1)
    fp128v one_v(fp128(1.0f));
    fp128v ey    = exp(y);
    fp128v corr  = x / ey - one_v;
    y = y + corr;

    // Réinsertion des cas spéciaux (Newton a pu corrompre les voies NaN/inf)
    for (std::size_t i = 0; i < W; ++i) {
        if (special[i] == 1) y.insert(i, x.extract(i));
        else if (special[i] == 2) y.insert(i, fp128(-std::numeric_limits<float>::infinity()));
        else if (special[i] == 3) y.insert(i, fp128(0.0f / 0.0f));
        else if (special[i] == 4) y.insert(i, fp128(std::numeric_limits<float>::infinity()));
    }

    return y;
}

/**
 * @brief Sinus SIMD-native fp128v.
 *
 * Réduction Cody-Waite par voie (scalaire), sincos Taylor + double-angle
 * en arithmétique fp128v (SIMD), correction de quadrant par voie.
 */
[[nodiscard]]
inline auto sin(const fp128v& x) noexcept -> fp128v
{
    constexpr auto W = fp128v_width;

    // ── Réduction d'argument par voie ──
    fp128v r_packed;
    std::array<int, W> quad_arr{};
    std::array<bool, W> is_special{};

    for (std::size_t i = 0; i < W; ++i) {
        fp128 lane = x.extract(i);
        if (lane.is_nan() || lane.is_inf()) {
            r_packed.insert(i, fp128(0.0f));
            is_special[i] = true;
        } else if (lane.is_zero()) {
            r_packed.insert(i, fp128(0.0f));
            is_special[i] = true;
        } else {
            double xd = lane.to_double();
            int j = static_cast<int>(std::round(xd * 0.6366197723675814));
            fp128 ri = math_detail::cw_reduce(lane, j,
                math_detail::pi_2_D1, math_detail::pi_2_D2, math_detail::pi_2_D3);
            r_packed.insert(i, ri);
            quad_arr[i] = ((j % 4) + 4) % 4;
            is_special[i] = false;
        }
    }

    // ── sincos SIMD sur r_packed ──
    auto [sv, cv] = math_simd_detail::sincos_reduced_v(r_packed);

    // ── Correction de quadrant par voie ──
    fp128v result;
    for (std::size_t i = 0; i < W; ++i) {
        if (is_special[i]) {
            fp128 lane = x.extract(i);
            if (lane.is_nan() || lane.is_inf())
                result.insert(i, fp128(0.0f / 0.0f));
            else
                result.insert(i, lane);  // sin(0) = 0
            continue;
        }
        fp128 s = sv.extract(i);
        fp128 c = cv.extract(i);
        switch (quad_arr[i]) {
            case 0: result.insert(i,  s); break;
            case 1: result.insert(i,  c); break;
            case 2: result.insert(i, -s); break;
            case 3: result.insert(i, -c); break;
        }
    }

    return result;
}

/**
 * @brief Cosinus SIMD-native fp128v.
 */
[[nodiscard]]
inline auto cos(const fp128v& x) noexcept -> fp128v
{
    constexpr auto W = fp128v_width;

    fp128v r_packed;
    std::array<int, W> quad_arr{};
    std::array<bool, W> is_special{};

    for (std::size_t i = 0; i < W; ++i) {
        fp128 lane = x.extract(i);
        if (lane.is_nan() || lane.is_inf()) {
            r_packed.insert(i, fp128(0.0f));
            is_special[i] = true;
        } else if (lane.is_zero()) {
            r_packed.insert(i, fp128(0.0f));
            is_special[i] = true;
        } else {
            double xd = lane.to_double();
            int j = static_cast<int>(std::round(xd * 0.6366197723675814));
            fp128 ri = math_detail::cw_reduce(lane, j,
                math_detail::pi_2_D1, math_detail::pi_2_D2, math_detail::pi_2_D3);
            r_packed.insert(i, ri);
            quad_arr[i] = ((j % 4) + 4) % 4;
            is_special[i] = false;
        }
    }

    auto [sv, cv] = math_simd_detail::sincos_reduced_v(r_packed);

    fp128v result;
    for (std::size_t i = 0; i < W; ++i) {
        if (is_special[i]) {
            fp128 lane = x.extract(i);
            if (lane.is_nan() || lane.is_inf())
                result.insert(i, fp128(0.0f / 0.0f));
            else
                result.insert(i, fp128(1.0f));  // cos(0) = 1
            continue;
        }
        fp128 s = sv.extract(i);
        fp128 c = cv.extract(i);
        switch (quad_arr[i]) {
            case 0: result.insert(i,  c); break;
            case 1: result.insert(i, -s); break;
            case 2: result.insert(i, -c); break;
            case 3: result.insert(i,  s); break;
        }
    }

    return result;
}

/**
 * @brief Tangente SIMD-native fp128v : @f$ \tan x = \sin x / \cos x @f$.
 */
[[nodiscard]]
inline auto tan(const fp128v& x) noexcept -> fp128v
{
    return sin(x) / cos(x);
}

// =========================================================================
// fp256v — API publique SIMD-native
// =========================================================================

/**
 * @brief Racine carrée SIMD-native fp256v.
 *
 * Graine par voie, 2 itérations Newton en fp256v (53 → 106 → 212 bits).
 */
[[nodiscard]]
inline auto sqrt(const fp256v& x) noexcept -> fp256v
{
    constexpr auto W = fp256v_width;

    fp256v y;
    for (std::size_t i = 0; i < W; ++i) {
        fp256 lane = x.extract(i);
        if (lane.is_zero() || lane.is_nan() || lane.is_inf()) {
            y.insert(i, aXp::sqrt(lane));
        } else if (lane.hi() < 0.0) {
            y.insert(i, fp256(0.0 / 0.0));
        } else {
            y.insert(i, fp256(std::sqrt(lane.to_double())));
        }
    }

    fp256v half(fp256(0.5));
    y = (y + x / y) * half;
    y = (y + x / y) * half;  // 2e itération

    return y;
}

/**
 * @brief Exponentielle SIMD-native fp256v.
 *
 * Réduction Cody-Waite par voie, Taylor 16 termes + 10 squarings en SIMD.
 */
[[nodiscard]]
inline auto exp(const fp256v& x) noexcept -> fp256v
{
    constexpr auto W = fp256v_width;

    fp256v r_packed;
    std::array<int, W> k_arr{};
    std::array<int, W> special{};

    for (std::size_t i = 0; i < W; ++i) {
        fp256 lane = x.extract(i);
        if (lane.is_nan()) {
            r_packed.insert(i, fp256(0.0));
            k_arr[i] = 0; special[i] = 1;
            continue;
        }
        if (lane.is_zero()) {
            r_packed.insert(i, fp256(0.0));
            k_arr[i] = 0; special[i] = 2;
            continue;
        }
        double xd = lane.to_double();
        if (xd > 709.0) {
            r_packed.insert(i, fp256(0.0));
            k_arr[i] = 0; special[i] = 3;
            continue;
        }
        if (xd < -745.0) {
            r_packed.insert(i, fp256(0.0));
            k_arr[i] = 0; special[i] = 4;
            continue;
        }

        int ki = static_cast<int>(std::round(xd * 1.4426950408889634));
        fp256 ri = math_detail_256::cw_reduce(lane, ki,
            math_detail_256::ln2_Q1, math_detail_256::ln2_Q2,
            math_detail_256::ln2_Q3, math_detail_256::ln2_Q4,
            math_detail_256::ln2_Q5);
        r_packed.insert(i, ri);
        k_arr[i] = ki;
        special[i] = 0;
    }

    constexpr int M = 10;
    fp256v t = math_simd_detail::ldexp_v(r_packed, -M);

    // Taylor 16 termes SIMD
    fp256v one_v(fp256(1.0));
    fp256v sum = one_v;
    fp256v term = one_v;
    for (int i = 1; i <= 16; ++i) {
        term = math_simd_detail::div_small_v(term * t, i);
        sum  = sum + term;
    }

    // 10 squarings SIMD
    for (int i = 0; i < M; ++i) {
        sum = sum * sum;
    }

    sum = math_simd_detail::ldexp_per_lane(sum, k_arr);

    for (std::size_t i = 0; i < W; ++i) {
        if (special[i] == 1) sum.insert(i, x.extract(i));
        else if (special[i] == 2) sum.insert(i, fp256(1.0));
        else if (special[i] == 3) sum.insert(i, fp256(std::numeric_limits<double>::infinity()));
        else if (special[i] == 4) sum.insert(i, fp256(0.0));
    }

    return sum;
}

/**
 * @brief Logarithme naturel SIMD-native fp256v.
 *
 * Graine par voie, 2 itérations Newton en SIMD.
 */
[[nodiscard]]
inline auto log(const fp256v& x) noexcept -> fp256v
{
    constexpr auto W = fp256v_width;

    fp256v y;
    std::array<int, W> special{};

    for (std::size_t i = 0; i < W; ++i) {
        fp256 lane = x.extract(i);
        if (lane.is_nan()) {
            y.insert(i, lane); special[i] = 1;
        } else if (lane.is_zero()) {
            y.insert(i, fp256(-std::numeric_limits<double>::infinity())); special[i] = 2;
        } else if (lane.hi() < 0.0) {
            y.insert(i, fp256(0.0 / 0.0)); special[i] = 3;
        } else if (lane.is_inf()) {
            y.insert(i, fp256(std::numeric_limits<double>::infinity())); special[i] = 4;
        } else {
            y.insert(i, fp256(std::log(lane.to_double()))); special[i] = 0;
        }
    }

    // 2 itérations Newton SIMD
    fp256v one_v(fp256(1.0));
    for (int iter = 0; iter < 2; ++iter) {
        fp256v ey   = exp(y);
        fp256v corr = x / ey - one_v;
        y = y + corr;
    }

    for (std::size_t i = 0; i < W; ++i) {
        if (special[i] == 1) y.insert(i, x.extract(i));
        else if (special[i] == 2) y.insert(i, fp256(-std::numeric_limits<double>::infinity()));
        else if (special[i] == 3) y.insert(i, fp256(0.0 / 0.0));
        else if (special[i] == 4) y.insert(i, fp256(std::numeric_limits<double>::infinity()));
    }

    return y;
}

/**
 * @brief Sinus SIMD-native fp256v.
 */
[[nodiscard]]
inline auto sin(const fp256v& x) noexcept -> fp256v
{
    constexpr auto W = fp256v_width;

    fp256v r_packed;
    std::array<int, W> quad_arr{};
    std::array<bool, W> is_special{};

    for (std::size_t i = 0; i < W; ++i) {
        fp256 lane = x.extract(i);
        if (lane.is_nan() || lane.is_inf()) {
            r_packed.insert(i, fp256(0.0));
            is_special[i] = true;
        } else if (lane.is_zero()) {
            r_packed.insert(i, fp256(0.0));
            is_special[i] = true;
        } else {
            double xd = lane.to_double();
            int j = static_cast<int>(std::round(xd * 0.6366197723675814));
            fp256 ri = math_detail_256::cw_reduce(lane, j,
                math_detail_256::pi_2_Q1, math_detail_256::pi_2_Q2,
                math_detail_256::pi_2_Q3, math_detail_256::pi_2_Q4,
                math_detail_256::pi_2_Q5);
            r_packed.insert(i, ri);
            quad_arr[i] = ((j % 4) + 4) % 4;
            is_special[i] = false;
        }
    }

    auto [sv, cv] = math_simd_detail::sincos_reduced_v(r_packed);

    fp256v result;
    for (std::size_t i = 0; i < W; ++i) {
        if (is_special[i]) {
            fp256 lane = x.extract(i);
            if (lane.is_nan() || lane.is_inf())
                result.insert(i, fp256(0.0 / 0.0));
            else
                result.insert(i, lane);
            continue;
        }
        fp256 s = sv.extract(i);
        fp256 c = cv.extract(i);
        switch (quad_arr[i]) {
            case 0: result.insert(i,  s); break;
            case 1: result.insert(i,  c); break;
            case 2: result.insert(i, -s); break;
            case 3: result.insert(i, -c); break;
        }
    }

    return result;
}

/**
 * @brief Cosinus SIMD-native fp256v.
 */
[[nodiscard]]
inline auto cos(const fp256v& x) noexcept -> fp256v
{
    constexpr auto W = fp256v_width;

    fp256v r_packed;
    std::array<int, W> quad_arr{};
    std::array<bool, W> is_special{};

    for (std::size_t i = 0; i < W; ++i) {
        fp256 lane = x.extract(i);
        if (lane.is_nan() || lane.is_inf()) {
            r_packed.insert(i, fp256(0.0));
            is_special[i] = true;
        } else if (lane.is_zero()) {
            r_packed.insert(i, fp256(0.0));
            is_special[i] = true;
        } else {
            double xd = lane.to_double();
            int j = static_cast<int>(std::round(xd * 0.6366197723675814));
            fp256 ri = math_detail_256::cw_reduce(lane, j,
                math_detail_256::pi_2_Q1, math_detail_256::pi_2_Q2,
                math_detail_256::pi_2_Q3, math_detail_256::pi_2_Q4,
                math_detail_256::pi_2_Q5);
            r_packed.insert(i, ri);
            quad_arr[i] = ((j % 4) + 4) % 4;
            is_special[i] = false;
        }
    }

    auto [sv, cv] = math_simd_detail::sincos_reduced_v(r_packed);

    fp256v result;
    for (std::size_t i = 0; i < W; ++i) {
        if (is_special[i]) {
            fp256 lane = x.extract(i);
            if (lane.is_nan() || lane.is_inf())
                result.insert(i, fp256(0.0 / 0.0));
            else
                result.insert(i, fp256(1.0));
            continue;
        }
        fp256 s = sv.extract(i);
        fp256 c = cv.extract(i);
        switch (quad_arr[i]) {
            case 0: result.insert(i,  c); break;
            case 1: result.insert(i, -s); break;
            case 2: result.insert(i, -c); break;
            case 3: result.insert(i,  s); break;
        }
    }

    return result;
}

/**
 * @brief Tangente SIMD-native fp256v : @f$ \tan x = \sin x / \cos x @f$.
 */
[[nodiscard]]
inline auto tan(const fp256v& x) noexcept -> fp256v
{
    return sin(x) / cos(x);
}

} // namespace aXp

#endif // AXP_MATH_SIMD_HPP
