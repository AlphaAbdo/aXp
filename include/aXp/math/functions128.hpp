// SPDX-License-Identifier: MIT
/**
 * @file math.hpp
 * @brief Fonctions mathématiques transcendantes pour @c fp128.
 *
 * Implémente sqrt, exp, log, sin, cos et tan pour le type
 * @c multi_precision_fp<float, 128> avec ~93–96 bits de précision.
 *
 * @par Stratégie
 *   Chaque fonction utilise une **formule mathématique** classique
 *   (itération de Newton, identité de réduction d'argument,
 *   série de Taylor) :
 *     - @c sqrt — Newton-Héron :
 *       @f$ y_{n+1} = \tfrac{1}{2}\bigl(y_n + x/y_n\bigr) @f$
 *     - @c exp  — réduction @f$ e^x = 2^k\,\bigl(e^{t}\bigr)^{1024} @f$,
 *       série de Taylor pour @f$ e^t @f$ (7 termes).
 *     - @c log  — Newton sur exp :
 *       @f$ y_{n+1} = y_n + x\,e^{-y_n} - 1 @f$
 *     - @c sin, @c cos — réduction Cody-Waite modulo @f$ \pi/2 @f$,
 *       série de Taylor (13 termes).
 *     - @c tan  — @f$ \tan x = \sin x / \cos x @f$
 *
 * @par Réduction d'argument
 *   Les fonctions @c exp, @c sin et @c cos utilisent une réduction
 *   Cody-Waite **triple-double** (~159 bits de la constante) avec
 *   produits exacts via FMA (TwoProd). Cela élimine l'erreur
 *   d'annulation catastrophique de l'approche naïve et garantit
 *   ~96 bits de précision même pour les pires cas d'annulation.
 *
 * @par Précision
 *   Les fonctions atteignent ~93–96 bits de précision effective.
 *   L'écart résiduel par rapport aux 96 bits théoriques de fp128
 *   provient de l'accumulation d'erreurs d'arrondi dans les séries.
 *
 * @par Références
 *   - [1] Hida, Li, Bailey, « Quad-Double Arithmetic », 2000.
 *   - [2] Cody, Waite, « Software Manual for the Elementary Functions », 1980.
 *   - [3] Muller et al., « Handbook of Floating-Point Arithmetic », 2018.
 *
 * @pre Les fonctions trigonométriques exigent @f$ |x| \leq 2^{24} @f$
 *      pour garantir la précision de la réduction d'argument.
 *
 * @note Header-only, compatible CPU et GPU (CUDA).
 *
 * @author  aXp — Bibliothèque multi-précision flottante
 * @version 0.1.0
 */

#ifndef AXP_MATH_HPP
#define AXP_MATH_HPP

#include "../core/types.hpp"
#include <cmath>
#include <cstdint>
#include <limits>

namespace aXp {

// =========================================================================
/**
 * @brief Constantes mathématiques haute-précision pour fp128.
 *
 * Chaque constante est construite à partir de deux @c double
 * (partie haute + correction), donnant ~106 bits de précision —
 * plus que les ~96 bits de fp128.
 *
 * Valeurs issues de la bibliothèque QD (Bailey et al.).
 */
// =========================================================================
namespace math_const {

/** @brief @f$ \pi @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto pi() noexcept -> fp128 {
    return fp128(3.141592653589793116e+00)
         + fp128(1.224646799147353207e-16);
}

/** @brief @f$ \pi/2 @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto pi_2() noexcept -> fp128 {
    return fp128(1.570796326794896558e+00)
         + fp128(6.123233995736766036e-17);
}

/** @brief @f$ \pi/4 @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto pi_4() noexcept -> fp128 {
    return fp128(7.853981633974482790e-01)
         + fp128(3.061616997868383018e-17);
}

/** @brief @f$ 2\pi @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto two_pi() noexcept -> fp128 {
    return fp128(6.283185307179586232e+00)
         + fp128(2.449293598294706414e-16);
}

/** @brief @f$ \ln 2 @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto ln2() noexcept -> fp128 {
    return fp128(6.931471805599452862e-01)
         + fp128(2.319046813846299558e-17);
}

/** @brief @f$ 1/\ln 2 @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto inv_ln2() noexcept -> fp128 {
    return fp128(1.442695040888963387e+00)
         + fp128(2.035527374002596958e-17);
}

/** @brief @f$ e @f$ (~96 bits). */
AXP_HOST_DEVICE constexpr auto e() noexcept -> fp128 {
    return fp128(2.718281828459045091e+00)
         + fp128(1.445646891729250158e-16);
}

} // namespace math_const

// =========================================================================
/**
 * @brief Helpers internes pour les fonctions transcendantes.
 */
// =========================================================================
namespace math_detail {

// -----------------------------------------------------------------
/**
 * @brief FMA exacte pour float — portable CPU / GPU.
 *
 * @param a  Facteur 1.
 * @param b  Facteur 2.
 * @param c  Terme additionnel.
 * @return   @f$ a \times b + c @f$ (arrondi une seule fois).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto fmaf_rn(float a, float b, float c) noexcept -> float
{
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// -----------------------------------------------------------------
/**
 * @brief Division rapide d'un fp128 par un petit entier.
 *
 * Division limb-par-limb avec propagation exacte du reste via FMA.
 * Les résidus sont portés en @c double pour éviter la perte de
 * précision lors de l'addition « carry + limb suivant » (sinon la
 * somme de deux float de magnitudes proches perd ~24 bits).
 *
 * @param x  Dividende.
 * @param n  Diviseur entier (@c |n| ≤ 2^{24}).
 * @return   @c x/n (~96 bits).
 *
 * @pre @p n ≠ 0.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto div_small(const fp128& x, int n) noexcept -> fp128
{
    double nd = static_cast<double>(n);

    // Limb 0
    float q0 = static_cast<float>(static_cast<double>(x.limb[0]) / nd);
    double r0 = std::fma(static_cast<double>(-q0), nd,
                          static_cast<double>(x.limb[0]));

    // Limb 1  (carry in double: no float-rounding loss)
    double d1 = r0 + static_cast<double>(x.limb[1]);
    float  q1 = static_cast<float>(d1 / nd);
    double r1 = std::fma(static_cast<double>(-q1), nd, d1);

    // Limb 2
    double d2 = r1 + static_cast<double>(x.limb[2]);
    float  q2 = static_cast<float>(d2 / nd);
    double r2 = std::fma(static_cast<double>(-q2), nd, d2);

    // Limb 3
    double d3 = r2 + static_cast<double>(x.limb[3]);
    float  q3 = static_cast<float>(d3 / nd);

    fp128 result;
    result.limb = {q0, q1, q2, q3};
    result.renormalize();
    return result;
}

// -----------------------------------------------------------------
/**
 * @brief Mise à l'échelle exacte : @f$ x \times 2^k @f$.
 *
 * Chaque limb est multiplié par la même puissance de 2 via
 * @c std::ldexp.  Aucune erreur d'arrondi tant que le résultat
 * ne dépasse pas la plage des flottants normaux.
 *
 * Quand @f$ |k| > 50 @f$, les limbs inférieurs risquent de
 * devenir sous-normaux (float min_normal ≈ 2^{-126}) et de perdre
 * des bits de mantisse.  On passe alors par un chemin « safe »
 * via @c double pour conserver le maximum de précision.
 *
 * @param x  Valeur à mettre à l'échelle.
 * @param k  Exposant entier.
 * @return   @c x × 2^k.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto ldexp_fp128(const fp128& x, int k) noexcept -> fp128
{
    // Fast path: no limb will underflow/overflow
    // A 4-float expansion centered near 1 spans exponents [0, -72].
    // After shifting by k : limbs[3] exponent ≈ (leading_exp − 72 + k).
    // Keep fast when the trailing exponent stays above float min_normal
    // and the leading exponent stays below float max.
    // Conservative: |k| ≤ 50 is always safe for unit-magnitude inputs.
    if (k > -50 && k < 50) {
        fp128 result;
        for (std::size_t i = 0; i < 4; ++i)
            result.limb[i] = std::ldexp(x.limb[i], k);
        return result;
    }

    // Safe path: use double intermediates to avoid subnormal/overflow
    // in float limbs.  Each scaled limb is computed in double (which
    // has exponent range ±1022) then re-encoded into fp128 via the
    // double constructor + accumulative addition.
    fp128 result(std::ldexp(static_cast<double>(x.limb[0]), k));
    for (std::size_t i = 1; i < 4; ++i) {
        double d = std::ldexp(static_cast<double>(x.limb[i]), k);
        result = result + fp128(d);
    }
    return result;
}

// -----------------------------------------------------------------
/**
 * @brief Série de Taylor pour @f$ \sin(r) @f$, @f$ |r| \leq \pi/4 @f$.
 *
 * @f[
 *   \sin(r) = \sum_{k=0}^{12} \frac{(-1)^k\, r^{2k+1}}{(2k+1)!}
 * @f]
 *
 * 13 termes (jusqu'à @f$ r^{25}/25! @f$).
 * Erreur de troncature @f$ \leq r^{27}/27! \approx 2^{-103} @f$.
 *
 * Récurrence : @f$ t_{k} = t_{k-1} \times \frac{-r^2}{(2k)(2k+1)} @f$
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto sin_taylor(const fp128& r) noexcept -> fp128
{
    fp128 r2     = r * r;
    fp128 neg_r2 = -r2;
    fp128 term   = r;
    fp128 sum    = r;

    for (int k = 1; k <= 12; ++k) {
        int denom = (2 * k) * (2 * k + 1);   // 6, 20, 42, ..., 600
        term = div_small(term * neg_r2, denom);
        sum  = sum + term;
    }
    return sum;
}

// -----------------------------------------------------------------
/**
 * @brief Série de Taylor pour @f$ \cos(r) @f$, @f$ |r| \leq \pi/4 @f$.
 *
 * @f[
 *   \cos(r) = \sum_{k=0}^{12} \frac{(-1)^k\, r^{2k}}{(2k)!}
 * @f]
 *
 * 13 termes (jusqu'à @f$ r^{24}/24! @f$).
 * Erreur de troncature @f$ \leq r^{26}/26! \approx 2^{-98} @f$.
 *
 * Récurrence : @f$ t_{k} = t_{k-1} \times \frac{-r^2}{(2k-1)(2k)} @f$
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE constexpr
auto cos_taylor(const fp128& r) noexcept -> fp128
{
    fp128 r2     = r * r;
    fp128 neg_r2 = -r2;
    fp128 term(1.0f);
    fp128 sum(1.0f);

    for (int k = 1; k <= 12; ++k) {
        int denom = (2 * k - 1) * (2 * k);   // 2, 12, 30, ..., 552
        term = div_small(term * neg_r2, denom);
        sum  = sum + term;
    }
    return sum;
}

// -----------------------------------------------------------------
/**
 * @brief FMA exacte pour double — portable CPU / GPU.
 *
 * @param a  Facteur 1.
 * @param b  Facteur 2.
 * @param c  Terme additionnel.
 * @return   @f$ a \times b + c @f$ (arrondi une seule fois).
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
 * @brief Constantes pour la réduction Cody-Waite (sin/cos : quintuple-double,
 *        exp : triple-double).
 *
 * π/2 : décomposé en 5 @c double non-chevauchants dont la somme
 * fournit ~265 bits (QD library, Bailey et al.).  Les 2 premiers
 * termes sont partagés avec le triple-double historique.
 *
 * ln2 : décomposé en 3 @c double (~159 bits).
 */
// -----------------------------------------------------------------

/** @brief @f$ \pi/2 @f$ — partie haute (~53 bits). */
static constexpr double pi_2_D1 =  1.5707963267948966e+00;
/** @brief @f$ \pi/2 @f$ — 2e terme (~53 bits). */
static constexpr double pi_2_D2 =  6.1232339957367660e-17;
/** @brief @f$ \pi/2 @f$ — 3e terme (~53 bits). Source : QD library (Bailey et al.). */
static constexpr double pi_2_D3 = -1.4973849048591698e-33;
/** @brief @f$ \pi/2 @f$ — 4e terme (quintuple-double, ~265 bits total). */
static constexpr double pi_2_D4 =  5.5622711043168264e-50;
/** @brief @f$ \pi/2 @f$ — 5e terme (quintuple-double, ~265 bits total). */
static constexpr double pi_2_D5 = -2.1717412523610302e-66;

/** @brief @f$ \ln 2 @f$ — partie haute (~53 bits). */
static constexpr double ln2_D1 = 6.9314718055994529e-01;
/** @brief @f$ \ln 2 @f$ — partie médiane (~53 bits). */
static constexpr double ln2_D2 = 2.3190468138462996e-17;
/** @brief @f$ \ln 2 @f$ — partie basse (~53 bits). */
static constexpr double ln2_D3 = 5.7077084384162120e-34;

// -----------------------------------------------------------------
/**
 * @brief Réduction d'argument Cody-Waite haute-précision.
 *
 * Calcule @f$ r = x - j \cdot C @f$ où le triplet @c (CH, CM, CL)
 * représente la constante @f$ C = C_H + C_M + C_L @f$ en triple-double
 * (~159 bits).
 *
 * Les produits @f$ j \cdot C_i @f$ sont calculés exactement via FMA
 * (TwoProd). La soustraction principale (qui annule les bits de tête)
 * utilise l'algorithme de référence grow-expansion pour éviter la
 * perte de bits du chemin « sloppy ». Les corrections résiduelles
 * sont soustraites par l'opérateur fp128 standard (pas d'annulation).
 *
 * @param x   Valeur d'entrée fp128.
 * @param j   Multiplicateur entier (issu de round).
 * @param CH  Composante haute du triplet double.
 * @param CM  Composante médiane du triplet double.
 * @param CL  Composante basse du triplet double.
 * @return    @f$ x - j \cdot C @f$ (~96 bits, même en cas d'annulation).
 *
 * @par Référence  Cody & Waite, 1980 — extension triple-double ;
 *      Hida-Li-Bailey, « QD Library ».
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto cw_reduce(const fp128& x, int j,
               double CH, double CM, double CL) noexcept -> fp128
{
    double jd = static_cast<double>(j);

    // TwoProd exactes : j·CH = p1 + p1_lo, j·CM = p2 + p2_lo
    double p1    = jd * CH;
    double p1_lo = fma_rn_d(jd, CH, -p1);
    double p2    = jd * CM;
    double p2_lo = fma_rn_d(jd, CM, -p2);
    double p3    = jd * CL;

    // ── Étape 1 : soustraction avec annulation (algorithme de référence) ──
    // Calcule x − fp128(p1) via merge + grow-expansion (ref_sub)
    // pour ne perdre aucun bit lors de l'annulation catastrophique.
    fp128 r;
    r.limb = detail::ref_sub<float, 4>(x.limb, fp128(p1).limb);

    // ── Étapes 2–5 : corrections sans annulation (opérateur standard) ──
    r = r - fp128(p1_lo);
    r = r - fp128(p2);
    r = r - fp128(p2_lo);
    r = r - fp128(p3);

    return r;
}

// -----------------------------------------------------------------
/**
 * @brief Paire sin/cos pour la reconstruction double-angle.
 */
// -----------------------------------------------------------------
struct SinCosPair {
    fp128 sin_val;
    fp128 cos_val;
};

// -----------------------------------------------------------------
/**
 * @brief Racine carrée interne pour un argument strictement positif.
 *
 * Version allégée (sans gardes NaN / zéro / négatif) de la @c sqrt
 * publique. Une itération de Newton-Héron sur une graine
 * double-précision donne ~96 bits effectifs.
 *
 * @param x  Argument > 0.
 * @return   @f$ \sqrt{x} @f$ (~96 bits).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sqrt_positive(const fp128& x) noexcept -> fp128
{
    fp128 y(std::sqrt(x.to_double()));
    y = (y + x / y) * fp128(0.5f);
    return y;
}

// -----------------------------------------------------------------
/**
 * @brief Évaluation simultanée de sin(r) et cos(r) par
 *        sous-réduction + série de Taylor sin + reconstruction
 *        @f$ \sqrt{} @f$ / double-angle.
 *
 * @par Algorithme
 * 1. Sous-réduction : @f$ t = r / 2^K @f$  (K = 4, |t| ≤ π/64).
 * 2. Série de Taylor pour sin(t) uniquement (7 termes suffisent).
 * 3. @f$ \cos(t) = \sqrt{1 - \sin^2(t)} @f$ — précision pleine
 *    (~96 bits) via Newton-Héron, pas de chaîne de mul4.
 * 4. Reconstruction via K pas de double-angle :
 *    @f{align*}
 *      \sin(2x) &= 2\,\sin(x)\,\cos(x) \\
 *      \cos(2x) &= \sqrt{1 - \sin^2(2x)}
 *    @f}
 *
 * @par Avantage
 *   - La chaîne critique de Taylor passe de 12 à 7 multiplications.
 *   - Le cosinus est recalculé par @f$ \sqrt{} @f$ à chaque pas,
 *     évitant l'accumulation d'erreurs de la série cos et de la
 *     formule algébrique @f$ 1 - 2\sin^2 @f$.
 *
 * @param r  Argument réduit, @f$ |r| \leq \pi/4 @f$.
 * @return   Paire (sin(r), cos(r)).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sincos_reduced(const fp128& r) noexcept -> SinCosPair
{
    // ── Sous-réduction : t = r / 2^K ──
    constexpr int K = 4;
    fp128 t = ldexp_fp128(r, -K);

    // ── sin(t) : Taylor, 7 termes (|t| ≤ π/64 → t^15/15! < 2^-107) ──
    fp128 t2     = t * t;
    fp128 neg_t2 = -t2;
    fp128 s      = t;
    {
        fp128 term = t;
        for (int k = 1; k <= 7; ++k) {
            int denom = (2 * k) * (2 * k + 1);
            term = div_small(term * neg_t2, denom);
            s    = s + term;
        }
    }

    // ── cos(t) = √(1 − sin²(t)) — pas de cancellation (sin² ≈ 0.002) ──
    fp128 c = sqrt_positive(fp128(1.0f) - s * s);

    // ── Reconstruction : K pas de double-angle avec √ ──
    //   sin(2x) = 2·sin(x)·cos(x)
    //   cos(2x) = √(1 − sin²(2x))   [stable : sin² ≤ 0.5 sur [0, π/4]]
    for (int i = 0; i < K; ++i) {
        fp128 new_s = ldexp_fp128(s * c, 1);
        c = sqrt_positive(fp128(1.0f) - new_s * new_s);
        s = new_s;
    }

    return {s, c};
}

} // namespace math_detail

// =========================================================================
// API publique
// =========================================================================

// -----------------------------------------------------------------
/**
 * @brief Racine carrée — itération de Newton-Héron.
 *
 * @par Formule
 * @f[
 *   y_{n+1} = \frac{1}{2}\Bigl(y_n + \frac{x}{y_n}\Bigr)
 * @f]
 *
 * Graine : @c std::sqrt (~53 bits).
 * 1 itération de Newton double la précision à ~106 bits,
 * plafonnée par les ~96 bits de fp128.
 *
 * @param x  Valeur ≥ 0.
 * @return   @f$ \sqrt{x} @f$ (~96 bits). NaN si @p x < 0.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sqrt(const fp128& x) noexcept -> fp128
{
    if (x.is_zero())        return x;
    if (x.hi() < 0.0f)     return fp128(0.0f / 0.0f);
    if (x.is_nan())         return x;
    if (x.is_inf())         return x;

    // Graine double-précision
    fp128 y(std::sqrt(x.to_double()));

    // 1 itération de Newton : y = (y + x/y) / 2
    y = (y + x / y) * fp128(0.5f);

    return y;
}

// -----------------------------------------------------------------
/**
 * @brief Exponentielle — réduction d'argument + série de Taylor.
 *
 * @par Formule
 * @f[
 *   e^x = 2^k \cdot \bigl(e^{t}\bigr)^{1024},
 *   \quad k = \lfloor x/\ln 2 \rceil,
 *   \quad r = x - k\,\ln 2,
 *   \quad t = r / 1024
 * @f]
 *
 * La série de Taylor sur @f$ t @f$ (7 termes) converge très vite
 * car @f$ |t| \leq \ln(2)/2048 \approx 3.4 \times 10^{-4} @f$.
 * Les 10 élévations au carré reconstruisent @f$ e^r @f$.
 *
 * @param x  Argument réel.
 * @return   @f$ e^x @f$ (~93 bits).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto exp(const fp128& x) noexcept -> fp128
{
    if (x.is_nan()) return x;
    if (x.is_zero()) return fp128(1.0f);

    double xd = x.to_double();

    // Débordement / sous-dépassement (bornes float)
    if (xd >  89.0) return fp128(std::numeric_limits<float>::infinity());
    if (xd < -104.0) return fp128(0.0f);

    // ── Réduction Cody-Waite : x = k·ln(2) + r (triple-double) ──
    int k = static_cast<int>(std::round(xd * 1.4426950408889634));
    fp128 r = math_detail::cw_reduce(x, k,
        math_detail::ln2_D1, math_detail::ln2_D2, math_detail::ln2_D3);

    // ── Sous-réduction : t = r / 2^10   (|t| ≤ 3.4e-4) ──
    constexpr int M = 10;
    fp128 t = math_detail::ldexp_fp128(r, -M);

    // ── Taylor : exp(t) = 1 + t + t²/2! + … + t⁷/7! ──
    //    Récurrence : term_k = term_{k-1} × t / k
    fp128 sum(1.0f);
    fp128 term(1.0f);
    for (int i = 1; i <= 7; ++i) {
        term = math_detail::div_small(term * t, i);
        sum  = sum + term;
    }

    // ── Reconstruction : exp(r) = exp(t)^{2^M} — 10 squarings ──
    for (int i = 0; i < M; ++i) {
        sum = sum * sum;
    }

    // ── Mise à l'échelle : exp(x) = 2^k · exp(r) ──
    return math_detail::ldexp_fp128(sum, k);
}

// -----------------------------------------------------------------
/**
 * @brief Logarithme naturel — itération de Newton sur @c exp.
 *
 * @par Formule
 * @f[
 *   y_{n+1} = y_n + x\,e^{-y_n} - 1
 * @f]
 *
 * Graine : @c std::log (~53 bits).
 * 1 itération de Newton, évaluée en arithmétique fp128,
 * atteint ~93 bits grâce à la convergence quadratique.
 *
 * @param x  Valeur > 0.
 * @return   @f$ \ln x @f$. @c −∞ si @c x = 0, NaN si @c x < 0.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto log(const fp128& x) noexcept -> fp128
{
    if (x.is_nan()) return x;
    if (x.is_zero())
        return fp128(-std::numeric_limits<float>::infinity());
    if (x.hi() < 0.0f)
        return fp128(0.0f / 0.0f);
    if (x.is_inf())
        return fp128(std::numeric_limits<float>::infinity());

    // Graine double-précision
    fp128 y(std::log(x.to_double()));

    // 1 itération de Newton : y = y + (x / exp(y) − 1)
    fp128 ey = exp(y);
    fp128 correction = x / ey - fp128(1.0f);
    y = y + correction;

    return y;
}

// -----------------------------------------------------------------
/**
 * @brief Sinus — réduction Cody-Waite modulo @f$ \pi/2 @f$
 *        + série de Taylor.
 *
 * @par Réduction d'argument
 * @f[
 *   x = j \cdot \frac{\pi}{2} + r, \quad |r| \leq \frac{\pi}{4}
 * @f]
 *
 * @par Sélection du quadrant (@c j mod 4)
 *   | @c j%4 | Résultat             |
 *   |:------:|:---------------------|
 *   |   0    | @c +sin_taylor(r)    |
 *   |   1    | @c +cos_taylor(r)    |
 *   |   2    | @c −sin_taylor(r)    |
 *   |   3    | @c −cos_taylor(r)    |
 *
 * @param x  Argument en radians.
 * @return   @f$ \sin x @f$ (~96 bits).
 * @pre @f$ |x| \leq 2^{30} @f$ (limité par la représentation entière de j).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto sin(const fp128& x) noexcept -> fp128
{
    if (x.is_nan() || x.is_inf()) return fp128(0.0f / 0.0f);
    if (x.is_zero()) return x;

    // ── Réduction Cody-Waite modulo π/2 (quintuple-double, ~265 bits) ──
    double xd = x.to_double();
    int j = static_cast<int>(std::round(xd * 0.6366197723675814));  // 2/π
    double jd = static_cast<double>(j);
    fp128 r = math_detail::cw_reduce(x, j,
        math_detail::pi_2_D1, math_detail::pi_2_D2, math_detail::pi_2_D3);
    r = r - fp128(jd * math_detail::pi_2_D4);
    r = r - fp128(jd * math_detail::pi_2_D5);

    // ── Quadrant (toujours positif) ──
    int quad = ((j % 4) + 4) % 4;

    // Sous-réduction + double-angle pour réduire la chaîne de mul4
    auto [sv, cv] = math_detail::sincos_reduced(r);

    switch (quad) {
        case 0: return  sv;
        case 1: return  cv;
        case 2: return -sv;
        case 3: return -cv;
    }
    return fp128(0.0f);  // unreachable
}

// -----------------------------------------------------------------
/**
 * @brief Cosinus — réduction Cody-Waite modulo @f$ \pi/2 @f$
 *        + série de Taylor.
 *
 * Même réduction que @c sin, quadrants décalés :
 *   | @c j%4 | Résultat             |
 *   |:------:|:---------------------|
 *   |   0    | @c +cos_taylor(r)    |
 *   |   1    | @c −sin_taylor(r)    |
 *   |   2    | @c −cos_taylor(r)    |
 *   |   3    | @c +sin_taylor(r)    |
 *
 * @param x  Argument en radians.
 * @return   @f$ \cos x @f$ (~96 bits).
 * @pre @f$ |x| \leq 2^{30} @f$ (limité par la représentation entière de j).
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto cos(const fp128& x) noexcept -> fp128
{
    if (x.is_nan() || x.is_inf()) return fp128(0.0f / 0.0f);
    if (x.is_zero()) return fp128(1.0f);

    double xd = x.to_double();
    int j = static_cast<int>(std::round(xd * 0.6366197723675814));
    double jd = static_cast<double>(j);
    fp128 r = math_detail::cw_reduce(x, j,
        math_detail::pi_2_D1, math_detail::pi_2_D2, math_detail::pi_2_D3);
    r = r - fp128(jd * math_detail::pi_2_D4);
    r = r - fp128(jd * math_detail::pi_2_D5);

    int quad = ((j % 4) + 4) % 4;

    auto [sv, cv] = math_detail::sincos_reduced(r);

    switch (quad) {
        case 0: return  cv;
        case 1: return -sv;
        case 2: return -cv;
        case 3: return  sv;
    }
    return fp128(0.0f);
}

// -----------------------------------------------------------------
/**
 * @brief Tangente : @f$ \tan x = \sin x / \cos x @f$.
 *
 * @param x  Argument en radians.
 * @return   @f$ \tan x @f$ (~93 bits).
 * @pre @f$ |x| \leq 2^{24} @f$ et @f$ x \neq (2k+1)\pi/2 @f$.
 */
// -----------------------------------------------------------------
[[nodiscard]] AXP_HOST_DEVICE
auto tan(const fp128& x) noexcept -> fp128
{
    return sin(x) / cos(x);
}

} // namespace aXp

#endif // AXP_MATH_HPP
