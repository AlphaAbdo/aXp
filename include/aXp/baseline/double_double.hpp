// SPDX-License-Identifier: MIT
/**
 * @file baseline_dd.hpp
 * @brief Adaptateur double-double (DD) — baseline compétitive.
 *
 * Expansion 2×double non-chevauchante (~106 bits de mantisse).
 * Utilisé dans les benchmarks GPU pour comparer @c aXp::fp128 (4×float,
 * ~96 bits) contre l'approche classique double-double (2×double, ~106 bits).
 *
 * @par Pourquoi double-double comme baseline ?
 *   - Bien compris et largement déployé (bibliothèque QD, XBLAS, etc.).
 *   - Même fondement EFT (TwoSum, TwoProd/FMA).
 *   - Compatible GPU (double supporté nativement sur compute ≥ 6.0).
 *
 * @note Ce fichier est autonome — pas de dépendance vers @c aXp::eft.
 */

#pragma once

#ifdef __CUDACC__
  #define DD_HOST_DEVICE __host__ __device__
#else
  #define DD_HOST_DEVICE
#endif

#include <cmath>

namespace baseline {

// =========================================================================
/**
 * @name Primitives EFT (double)
 * @{
 */
// =========================================================================

/**
 * @brief FastTwoSum (Dekker) : addition sans erreur avec @f$ |a| \geq |b| @f$.
 *
 * @param a  Opérande de plus grande magnitude.
 * @param b  Opérande de plus petite magnitude.
 * @param[out] s  Somme arrondie.
 * @param[out] e  Erreur exacte.
 */
DD_HOST_DEVICE inline void quick_two_sum(double a, double b,
                                         double& s, double& e)
{
    s = a + b;
    e = b - (s - a);
}

/**
 * @brief TwoSum (Knuth / Møller) : addition sans erreur, magnitude quelconque.
 *
 * @param a  Premier opérande.
 * @param b  Second opérande.
 * @param[out] s  Somme arrondie.
 * @param[out] e  Erreur exacte.
 */
DD_HOST_DEVICE inline void two_sum(double a, double b,
                                   double& s, double& e)
{
    s = a + b;
    double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

/**
 * @brief TwoProd via FMA : multiplication sans erreur.
 *
 * @param a  Premier facteur.
 * @param b  Second facteur.
 * @param[out] p  Produit arrondi.
 * @param[out] e  Erreur exacte.
 */
DD_HOST_DEVICE inline void two_prod(double a, double b,
                                    double& p, double& e)
{
    p = a * b;
#ifdef __CUDA_ARCH__
    e = __fma_rn(a, b, -p);
#else
    e = std::fma(a, b, -p);
#endif
}

/** @} */

// =========================================================================
/**
 * @brief Double-double : expansion 2×double non-chevauchante.
 *
 * Représente un nombre de la forme @f$ v = hi + lo @f$,
 * avec @f$ |lo| \leq \tfrac{1}{2}\,\mathrm{ulp}(hi) @f$.
 */
// =========================================================================
struct double_double {
    double hi;  ///< Composante de plus grande magnitude.
    double lo;  ///< Composante d'erreur (correction).

    /** @brief Constructeur par défaut : zéro. */
    DD_HOST_DEVICE double_double() : hi(0.0), lo(0.0) {}

    /**
     * @brief Construction depuis un @c double (la correction est nulle).
     * @param v  Valeur initiale.
     */
    DD_HOST_DEVICE explicit double_double(double v) : hi(v), lo(0.0) {}

    /**
     * @brief Construction explicite à partir de deux composantes.
     * @param h  Composante haute.
     * @param l  Composante basse (correction).
     */
    DD_HOST_DEVICE double_double(double h, double l) : hi(h), lo(l) {}

    /** @brief Conversion en @c double (perd la correction). */
    [[nodiscard]] DD_HOST_DEVICE
    double to_double() const { return hi + lo; }

    /** @brief Teste si la valeur est zéro. */
    [[nodiscard]] DD_HOST_DEVICE
    bool is_zero() const { return hi == 0.0 && lo == 0.0; }

    /** @brief Renormalise (hi, lo) via FastTwoSum. */
    [[nodiscard]] DD_HOST_DEVICE
    static double_double renorm(double a, double b) {
        double s, e;
        quick_two_sum(a, b, s, e);
        return double_double(s, e);
    }

    // ----- Opérateurs arithmétiques --------------------------------------

    /** @brief Addition double-double. */
    [[nodiscard]] DD_HOST_DEVICE
    double_double operator+(const double_double& rhs) const {
        double s, e1;
        two_sum(hi, rhs.hi, s, e1);
        double e2 = lo + rhs.lo;
        return renorm(s, e1 + e2);
    }

    /** @brief Soustraction : @c *this − @c rhs. */
    [[nodiscard]] DD_HOST_DEVICE
    double_double operator-(const double_double& rhs) const {
        return (*this) + double_double(-rhs.hi, -rhs.lo);
    }

    /** @brief Multiplication double-double. */
    [[nodiscard]] DD_HOST_DEVICE
    double_double operator*(const double_double& rhs) const {
        double p, e;
        two_prod(hi, rhs.hi, p, e);
        double cross = hi * rhs.lo + lo * rhs.hi;
        return renorm(p, e + cross);
    }

    /** @brief Division double-double (2 itérations Newton). */
    [[nodiscard]] DD_HOST_DEVICE
    double_double operator/(const double_double& rhs) const {
        double q0 = hi / rhs.hi;
        double_double r = (*this) - rhs * double_double(q0);
        double q1 = r.hi / rhs.hi;
        return renorm(q0, q1);
    }

    /** @brief Négation unaire. */
    [[nodiscard]] DD_HOST_DEVICE
    double_double operator-() const {
        return double_double(-hi, -lo);
    }

    /** @brief Égalité stricte. */
    [[nodiscard]] DD_HOST_DEVICE
    bool operator==(const double_double& o) const {
        return hi == o.hi && lo == o.lo;
    }

    /** @brief Inégalité. */
    [[nodiscard]] DD_HOST_DEVICE
    bool operator!=(const double_double& o) const { return !(*this == o); }
};

} // namespace baseline
