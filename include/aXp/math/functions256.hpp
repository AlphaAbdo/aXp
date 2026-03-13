// SPDX-License-Identifier: MIT
/**
 * @file math256.hpp
 * @brief Fonctions mathématiques transcendantes pour @c fp256.
 *
 * Implémente sqrt, exp, log, sin, cos et tan pour le type
 * @c multi_precision_fp<double, 256> avec ~200–212 bits de précision.
 *
 * @par Stratégie
 *   Même architecture que @c math.hpp (fp128), adaptée aux limbs
 *   @c double et à la précision cible ~212 bits :
 *     - @c sqrt — Newton-Héron, 2 itérations (graine 53-bit → 106 → 212).
 *     - @c exp  — réduction Cody-Waite + série de Taylor (16 termes).
 *     - @c log  — Newton sur exp, 2 itérations.
 *     - @c sin, @c cos — réduction Cody-Waite modulo π/2 (quintuple-double),
 *       sous-réduction + double-angle (K = 5), Taylor sin (13 termes).
 *     - @c tan  — sin(x) / cos(x).
 *
 * @par Constantes
 *   Constantes quad-double (~212 bits) issues de la bibliothèque QD
 *   (Bailey, Hida, Li). Réduction Cody-Waite avec quintuple-double
 *   (~265 bits, 5 × double).
 *
 * @par Précision
 *   Les fonctions atteignent ~200–212 bits de précision effective.
 *
 * @par Références
 *   - [1] Hida, Li, Bailey, « Quad-Double Arithmetic », 2000.
 *   - [2] Cody, Waite, « Software Manual for Elementary Functions », 1980.
 *   - [3] Muller et al., « Handbook of Floating-Point Arithmetic », 2018.
 *
 * @pre Fonctions trigonométriques : @f$ |x| \leq 2^{50} @f$.
 *
 * @note Header-only, CPU uniquement (pas de CUDA pour fp256).
 *
 * @author  aXp — Bibliothèque multi-précision flottante
 * @version 0.1.0
 */

#ifndef AXP_MATH256_HPP
#define AXP_MATH256_HPP

#include "../core/types.hpp"
#include <cmath>
#include <cstdint>
#include <limits>

namespace aXp {

// =========================================================================
/**
 * @brief Constantes mathématiques haute-précision pour fp256.
 *
 * Chaque constante est construite à partir de quatre @c double
 * (expansion quad-double ~212 bits).
 * Valeurs issues de la bibliothèque QD (Bailey et al.).
 */
// =========================================================================
namespace math_const_256 {

/** @brief @f$ \pi @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto pi() noexcept -> fp256 {
    fp256 r;
    r.limb = {3.141592653589793116e+00,
               1.224646799147353207e-16,
              -2.994769809718339666e-33,
               1.112454220863365282e-49};
    r.renormalize();
    return r;
}

/** @brief @f$ \pi/2 @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto pi_2() noexcept -> fp256 {
    fp256 r;
    r.limb = {1.570796326794896558e+00,
               6.123233995736766036e-17,
              -1.497384904859169833e-33,
               5.562271104316826408e-50};
    r.renormalize();
    return r;
}

/** @brief @f$ \pi/4 @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto pi_4() noexcept -> fp256 {
    fp256 r;
    r.limb = {7.853981633974482790e-01,
               3.061616997868383018e-17,
              -7.486924524295849165e-34,
               2.781135552158413204e-50};
    r.renormalize();
    return r;
}

/** @brief @f$ 2\pi @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto two_pi() noexcept -> fp256 {
    fp256 r;
    r.limb = {6.283185307179586232e+00,
               2.449293598294706414e-16,
              -5.989539619436679332e-33,
               2.224908441726730564e-49};
    r.renormalize();
    return r;
}

/** @brief @f$ \ln 2 @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto ln2() noexcept -> fp256 {
    fp256 r;
    r.limb = {6.931471805599452862e-01,
               2.319046813846299558e-17,
               5.707708438416212066e-34,
              -3.582432210601811423e-50};
    r.renormalize();
    return r;
}

/** @brief @f$ 1/\ln 2 @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto inv_ln2() noexcept -> fp256 {
    fp256 r;
    r.limb = {1.442695040888963387e+00,
               2.035527374002596957e-17,
              -1.061465995611725835e-33,
               5.635624205007862463e-50};
    r.renormalize();
    return r;
}

/** @brief @f$ e @f$ (~212 bits). */
AXP_HOST_DEVICE inline auto e() noexcept -> fp256 {
    fp256 r;
    r.limb = {2.718281828459045091e+00,
               1.445646891729250158e-16,
              -2.127817124198471467e-33,
               1.515615888944309465e-49};
    r.renormalize();
    return r;
}

} // namespace math_const_256

// =========================================================================
/**
 * @brief Helpers internes pour les fonctions transcendantes fp256.
 */
// =========================================================================
namespace math_detail_256 {

// -----------------------------------------------------------------
/**
 * @brief FMA exacte pour double — portable CPU / GPU.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto fma_rn_d(double a, double b, double c) noexcept -> double
{
#ifdef __CUDA_ARCH__
    return ::fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// -----------------------------------------------------------------
/**
 * @brief Division rapide d'un fp256 par un petit entier.
 *
 * Division limb-par-limb avec propagation exacte du reste via FMA.
 * Les résidus sont portés via TwoSum pour éviter la perte de
 * précision lors de l'addition « carry + limb suivant » (sinon la
 * somme de deux doubles de magnitudes proches perd ~53 bits).
 *
 * @param x  Dividende.
 * @param n  Diviseur entier (@c |n| ≤ 2^{53}).
 * @return   @c x/n (~212 bits).
 * @pre @p n ≠ 0.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto div_small(const fp256& x, int n) noexcept -> fp256
{
    double fn = static_cast<double>(n);

    // Limb 0
    double q0 = x.limb[0] / fn;
    double r0 = fma_rn_d(-q0, fn, x.limb[0]);

    // Limb 1: TwoSum(r0, x[1]) to avoid double-rounding loss in carry
    double s1  = r0 + x.limb[1];
    double v1  = s1 - r0;
    double e1  = (r0 - (s1 - v1)) + (x.limb[1] - v1);
    double q1  = s1 / fn;
    double r1  = fma_rn_d(-q1, fn, s1);

    // Limb 2: incorporate previous error, then TwoSum
    double c2  = r1 + e1;            // fine: r1 ≈ e1 → error at 4th-limb level
    double s2  = c2 + x.limb[2];
    double v2  = s2 - c2;
    double e2  = (c2 - (s2 - v2)) + (x.limb[2] - v2);
    double q2  = s2 / fn;
    double r2  = fma_rn_d(-q2, fn, s2);

    // Limb 3
    double c3  = r2 + e2;
    double t3  = c3 + x.limb[3];
    double q3  = t3 / fn;

    fp256 result;
    result.limb = {q0, q1, q2, q3};
    result.renormalize();
    return result;
}

// -----------------------------------------------------------------
/**
 * @brief Mise à l'échelle exacte : @f$ x \times 2^k @f$.
 *
 * @param x  Valeur à mettre à l'échelle.
 * @param k  Exposant entier.
 * @return   @c x × 2^k.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto ldexp_fp256(const fp256& x, int k) noexcept -> fp256
{
    fp256 result;
    for (std::size_t i = 0; i < 4; ++i) {
        result.limb[i] = std::ldexp(x.limb[i], k);
    }
    return result;
}

// -----------------------------------------------------------------
/**
 * @brief Série de Taylor pour @f$ \sin(r) @f$, @f$ |r| \leq \pi/4 @f$.
 *
 * 24 termes (jusqu'à @f$ r^{47}/47! @f$) pour ~212 bits de précision.
 * Erreur de troncature @f$ \leq r^{49}/49! \approx 2^{-225} @f$.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto sin_taylor(const fp256& r) noexcept -> fp256
{
    fp256 r2     = r * r;
    fp256 neg_r2 = -r2;
    fp256 term   = r;
    fp256 sum    = r;

    for (int k = 1; k <= 23; ++k) {
        int denom = (2 * k) * (2 * k + 1);
        term = div_small(term * neg_r2, denom);
        sum  = sum + term;
    }
    return sum;
}

// -----------------------------------------------------------------
/**
 * @brief Série de Taylor pour @f$ \cos(r) @f$, @f$ |r| \leq \pi/4 @f$.
 *
 * 24 termes (jusqu'à @f$ r^{46}/46! @f$) pour ~212 bits de précision.
 * Erreur de troncature @f$ \leq r^{48}/48! \approx 2^{-220} @f$.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto cos_taylor(const fp256& r) noexcept -> fp256
{
    fp256 r2     = r * r;
    fp256 neg_r2 = -r2;
    fp256 term(1.0);
    fp256 sum(1.0);

    for (int k = 1; k <= 23; ++k) {
        int denom = (2 * k - 1) * (2 * k);
        term = div_small(term * neg_r2, denom);
        sum  = sum + term;
    }
    return sum;
}

// -----------------------------------------------------------------
/**
 * @brief Constantes quintuple-double pour la réduction Cody-Waite fp256.
 *
 * 5 × double (~265 bits) — suffisant pour la réduction d'argument
 * fp256 (~212 bits + 53 bits de garde).
 *
 * Valeurs dérivées de la bibliothèque QD et extensions haute-précision
 * de π/2 et ln(2).
 */
// -----------------------------------------------------------------

/** @name Constantes quintuple-double de π/2.
 *  @{ */
static constexpr double pi_2_Q1 = 1.5707963267948966e+00;
static constexpr double pi_2_Q2 = 6.1232339957367660e-17;
static constexpr double pi_2_Q3 = -1.4973849048591698e-33;
static constexpr double pi_2_Q4 = 5.5622711043168264e-50;
static constexpr double pi_2_Q5 = -2.1717412523610302e-66;
/** @} */

/** @name Constantes quintuple-double de ln(2).
 *  @{ */
static constexpr double ln2_Q1 = 6.9314718055994529e-01;
static constexpr double ln2_Q2 = 2.3190468138462996e-17;
static constexpr double ln2_Q3 = 5.7077084384162121e-34;
static constexpr double ln2_Q4 = -3.5824322106018114e-50;
static constexpr double ln2_Q5 = 1.3520921685498362e-66;
/** @} */

// -----------------------------------------------------------------
/**
 * @brief Réduction d'argument Cody-Waite haute-précision pour fp256.
 *
 * Calcule @f$ r = x - j \cdot C @f$ avec la constante C en
 * quintuple-double (~265 bits).
 *
 * Les produits @f$ j \cdot C_i @f$ sont calculés exactement via FMA
 * (TwoProd). La soustraction principale utilise l'algorithme de
 * référence grow-expansion pour éviter la perte de bits.
 *
 * @param x   Valeur d'entrée fp256.
 * @param j   Multiplicateur entier.
 * @param C1–C5  Composantes du quintuple-double.
 * @return    @f$ x - j \cdot C @f$ (~212 bits).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto cw_reduce(const fp256& x, int j,
               double C1, double C2, double C3,
               double C4, double C5) noexcept -> fp256
{
    double jd = static_cast<double>(j);

    // TwoProd exactes : j·C_i = p_i + p_i_lo
    double p1    = jd * C1;
    double p1_lo = fma_rn_d(jd, C1, -p1);
    double p2    = jd * C2;
    double p2_lo = fma_rn_d(jd, C2, -p2);
    double p3    = jd * C3;
    double p3_lo = fma_rn_d(jd, C3, -p3);
    double p4    = jd * C4;
    double p4_lo = fma_rn_d(jd, C4, -p4);
    double p5    = jd * C5;

    // ── Étape 1 : soustraction avec annulation (algorithme de référence) ──
    fp256 r;
    r.limb = detail::ref_sub<double, 4>(x.limb, fp256(p1).limb);

    // ── Étapes 2+ : corrections sans annulation (opérateur standard) ──
    r = r - fp256(p1_lo);
    r = r - fp256(p2);
    r = r - fp256(p2_lo);
    r = r - fp256(p3);
    r = r - fp256(p3_lo);
    r = r - fp256(p4);
    r = r - fp256(p4_lo);
    r = r - fp256(p5);

    return r;
}

// -----------------------------------------------------------------
/**
 * @brief Paire sin/cos pour la reconstruction double-angle.
 */
// -----------------------------------------------------------------
struct SinCosPair256 {
    fp256 sin_val;
    fp256 cos_val;
};

// -----------------------------------------------------------------
/**
 * @brief Racine carrée interne pour un argument strictement positif.
 *
 * 2 itérations de Newton-Héron : graine 53-bit → 106 → 212 bits.
 *
 * @param x  Argument > 0.
 * @return   @f$ \sqrt{x} @f$ (~212 bits).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sqrt_positive(const fp256& x) noexcept -> fp256
{
    // Graine double-précision (~53 bits)
    fp256 y(std::sqrt(x.to_double()));

    // Itération 1 : 53 → 106 bits
    y = (y + x / y) * fp256(0.5);

    // Itération 2 : 106 → 212 bits
    y = (y + x / y) * fp256(0.5);

    return y;
}

// -----------------------------------------------------------------
/**
 * @brief Évaluation simultanée de sin(r) et cos(r) par
 *        sous-réduction + série de Taylor sin + reconstruction √.
 *
 * @par Algorithme
 * 1. Sous-réduction : @f$ t = r / 2^K @f$  (K = 5, |t| ≤ π/128).
 * 2. Série de Taylor pour sin(t) (13 termes suffisent pour ~220 bits
 *    car |t| ≤ 0.0245 → t^{27}/27! < 2^{-236}).
 * 3. @f$ \cos(t) = \sqrt{1 - \sin^2(t)} @f$
 * 4. Reconstruction via K pas de double-angle.
 *
 * @param r  Argument réduit, @f$ |r| \leq \pi/4 @f$.
 * @return   Paire (sin(r), cos(r)).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sincos_reduced(const fp256& r) noexcept -> SinCosPair256
{
    // ── Sous-réduction : t = r / 2^K ──
    constexpr int K = 5;
    fp256 t = ldexp_fp256(r, -K);

    // ── sin(t) : Taylor, 13 termes (|t| ≤ π/128 → t^27/27! < 2^-236) ──
    fp256 t2     = t * t;
    fp256 neg_t2 = -t2;
    fp256 s      = t;
    {
        fp256 term = t;
        for (int k = 1; k <= 13; ++k) {
            int denom = (2 * k) * (2 * k + 1);
            term = div_small(term * neg_t2, denom);
            s    = s + term;
        }
    }

    // ── cos(t) = √(1 − sin²(t)) ──
    fp256 c = sqrt_positive(fp256(1.0) - s * s);

    // ── Reconstruction : K pas de double-angle avec √ ──
    for (int i = 0; i < K; ++i) {
        fp256 new_s = ldexp_fp256(s * c, 1);
        c = sqrt_positive(fp256(1.0) - new_s * new_s);
        s = new_s;
    }

    return {s, c};
}

} // namespace math_detail_256

// =========================================================================
// API publique — fp256
// =========================================================================

// -----------------------------------------------------------------
/**
 * @brief Racine carrée fp256 — itération de Newton-Héron.
 *
 * Graine : @c std::sqrt (~53 bits).
 * 2 itérations de Newton doublent la précision : 53 → 106 → 212 bits.
 *
 * @param x  Valeur ≥ 0.
 * @return   @f$ \sqrt{x} @f$ (~212 bits). NaN si @p x < 0.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sqrt(const fp256& x) noexcept -> fp256
{
    if (x.is_zero())        return x;
    if (x.hi() < 0.0)      return fp256(0.0 / 0.0);
    if (x.is_nan())         return x;
    if (x.is_inf())         return x;

    fp256 y(std::sqrt(x.to_double()));
    y = (y + x / y) * fp256(0.5);
    y = (y + x / y) * fp256(0.5);
    return y;
}

// -----------------------------------------------------------------
/**
 * @brief Exponentielle fp256 — réduction d'argument + série de Taylor.
 *
 * @f[
 *   e^x = 2^k \cdot \bigl(e^{t}\bigr)^{2^M},
 *   \quad k = \lfloor x/\ln 2 \rceil,
 *   \quad r = x - k\,\ln 2,
 *   \quad t = r / 2^M
 * @f]
 *
 * Série de Taylor sur @f$ t @f$ (16 termes).
 * @f$ |t| \leq \ln(2)/2048 \approx 3.39 \times 10^{-4} @f$.
 *
 * @param x  Argument réel.
 * @return   @f$ e^x @f$ (~200 bits).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto exp(const fp256& x) noexcept -> fp256
{
    if (x.is_nan()) return x;
    if (x.is_zero()) return fp256(1.0);

    double xd = x.to_double();

    // Débordement / sous-dépassement (bornes double)
    if (xd >  709.0) return fp256(std::numeric_limits<double>::infinity());
    if (xd < -745.0) return fp256(0.0);

    // ── Réduction Cody-Waite : x = k·ln(2) + r (quintuple-double) ──
    int k = static_cast<int>(std::round(xd * 1.4426950408889634));
    fp256 r = math_detail_256::cw_reduce(x, k,
        math_detail_256::ln2_Q1, math_detail_256::ln2_Q2,
        math_detail_256::ln2_Q3, math_detail_256::ln2_Q4,
        math_detail_256::ln2_Q5);

    // ── Sous-réduction : t = r / 2^M   (|t| ≤ 3.4e-4) ──
    constexpr int M = 10;
    fp256 t = math_detail_256::ldexp_fp256(r, -M);

    // ── Taylor : exp(t) = 1 + t + t²/2! + … + t^{16}/16! ──
    fp256 sum(1.0);
    fp256 term(1.0);
    for (int i = 1; i <= 16; ++i) {
        term = math_detail_256::div_small(term * t, i);
        sum  = sum + term;
    }

    // ── Reconstruction : exp(r) = exp(t)^{2^M} — M squarings ──
    for (int i = 0; i < M; ++i) {
        sum = sum * sum;
    }

    // ── Mise à l'échelle : exp(x) = 2^k · exp(r) ──
    return math_detail_256::ldexp_fp256(sum, k);
}

// -----------------------------------------------------------------
/**
 * @brief Logarithme naturel fp256 — itération de Newton sur @c exp.
 *
 * @f[
 *   y_{n+1} = y_n + x\,e^{-y_n} - 1
 * @f]
 *
 * Graine : @c std::log (~53 bits).
 * 2 itérations de Newton atteignent ~212 bits grâce à la
 * convergence quadratique.
 *
 * @param x  Valeur > 0.
 * @return   @f$ \ln x @f$. @c −∞ si @c x = 0, NaN si @c x < 0.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto log(const fp256& x) noexcept -> fp256
{
    if (x.is_nan()) return x;
    if (x.is_zero())
        return fp256(-std::numeric_limits<double>::infinity());
    if (x.hi() < 0.0)
        return fp256(0.0 / 0.0);
    if (x.is_inf())
        return fp256(std::numeric_limits<double>::infinity());

    // Graine double-précision
    fp256 y(std::log(x.to_double()));

    // Itération 1 : 53 → 106 bits
    fp256 ey = exp(y);
    fp256 correction = x / ey - fp256(1.0);
    y = y + correction;

    // Itération 2 : 106 → 212 bits
    ey = exp(y);
    correction = x / ey - fp256(1.0);
    y = y + correction;

    return y;
}

// -----------------------------------------------------------------
/**
 * @brief Sinus fp256 — réduction Cody-Waite modulo π/2
 *        + série de Taylor.
 *
 * Réduction Cody-Waite quintuple-double (~265 bits de π/2).
 * Sous-réduction + double-angle (K = 5) pour ~212 bits.
 *
 * @param x  Argument en radians.
 * @return   @f$ \sin x @f$ (~200 bits).
 * @pre @f$ |x| \leq 2^{50} @f$.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sin(const fp256& x) noexcept -> fp256
{
    if (x.is_nan() || x.is_inf()) return fp256(0.0 / 0.0);
    if (x.is_zero()) return x;

    // ── Réduction Cody-Waite modulo π/2 (quintuple-double) ──
    double xd = x.to_double();
    int j = static_cast<int>(std::round(xd * 0.6366197723675814));  // 2/π
    fp256 r = math_detail_256::cw_reduce(x, j,
        math_detail_256::pi_2_Q1, math_detail_256::pi_2_Q2,
        math_detail_256::pi_2_Q3, math_detail_256::pi_2_Q4,
        math_detail_256::pi_2_Q5);

    // ── Quadrant ──
    int quad = ((j % 4) + 4) % 4;

    auto [sv, cv] = math_detail_256::sincos_reduced(r);

    switch (quad) {
        case 0: return  sv;
        case 1: return  cv;
        case 2: return -sv;
        case 3: return -cv;
    }
    return fp256(0.0);  // unreachable
}

// -----------------------------------------------------------------
/**
 * @brief Cosinus fp256 — réduction Cody-Waite modulo π/2.
 *
 * @param x  Argument en radians.
 * @return   @f$ \cos x @f$ (~200 bits).
 * @pre @f$ |x| \leq 2^{50} @f$.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto cos(const fp256& x) noexcept -> fp256
{
    if (x.is_nan() || x.is_inf()) return fp256(0.0 / 0.0);
    if (x.is_zero()) return fp256(1.0);

    double xd = x.to_double();
    int j = static_cast<int>(std::round(xd * 0.6366197723675814));
    fp256 r = math_detail_256::cw_reduce(x, j,
        math_detail_256::pi_2_Q1, math_detail_256::pi_2_Q2,
        math_detail_256::pi_2_Q3, math_detail_256::pi_2_Q4,
        math_detail_256::pi_2_Q5);

    int quad = ((j % 4) + 4) % 4;

    auto [sv, cv] = math_detail_256::sincos_reduced(r);

    switch (quad) {
        case 0: return  cv;
        case 1: return -sv;
        case 2: return -cv;
        case 3: return  sv;
    }
    return fp256(0.0);
}

// -----------------------------------------------------------------
/**
 * @brief Tangente fp256 : @f$ \tan x = \sin x / \cos x @f$.
 *
 * @param x  Argument en radians.
 * @return   @f$ \tan x @f$ (~200 bits).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto tan(const fp256& x) noexcept -> fp256
{
    return sin(x) / cos(x);
}

} // namespace aXp

#endif // AXP_MATH256_HPP
