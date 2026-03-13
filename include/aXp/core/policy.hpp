// SPDX-License-Identifier: MIT
/**
 * @file arith_policy.hpp
 * @brief Politique arithmétique — sélection du backend EFT (scalar / SIMD).
 *
 * Chaque politique fournit les types et les primitives EFT nécessaires
 * aux algorithmes d'expansion flottante (@c add4, @c mul4, …) :
 *   - @c element_type — le type de base des limbs.
 *   - @c TwoSum, @c FastTwoSum, @c TwoProd — Error-Free Transforms.
 *
 * En paramétrant @c multi_precision_fp sur une politique, le même
 * code algorithmique sert pour le scalaire (float / double) et pour
 * le SIMD (@c std::experimental::native_simd\<float\>).
 *
 * @par Politiques disponibles
 *   | Politique              | Backend                     | Limb type        |
 *   |:-----------------------|:----------------------------|:-----------------|
 *   | @c ScalarPolicy\<T\>  | @c eft.hpp (CPU / GPU)      | @c float, @c double |
 *   | @c SimdFloatPolicy     | @c simd_eft.hpp (CPU only)  | @c native_simd\<float\> |
 *
 * @par Références
 *   - Dekker (1971), Knuth (1969), Hida-Li-Bailey (2000).
 */

#ifndef AXP_ARITH_POLICY_HPP
#define AXP_ARITH_POLICY_HPP

#include "../eft/scalar.hpp"

// Forward-declare SIMD types so the header compiles even on GPU
// (nvcc cannot parse <experimental/simd>, so guard with __CUDACC__)
#if !defined(__CUDACC__)
#include "../eft/simd_float.hpp"
#include "../eft/simd_double.hpp"
#endif

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace aXp {

// =========================================================================
/**
 * @brief Politique scalaire — utilise les EFT de @c eft.hpp.
 *
 * @tparam T  Type flottant IEEE-754 (@c float ou @c double).
 *
 * Cette politique est le défaut de @c multi_precision_fp.
 * Elle fonctionne sur CPU et GPU (@c AXP_HOST_DEVICE).
 */
// =========================================================================
template<typename T>
struct ScalarPolicy {
    using element_type = T;
    using scalar_type  = T;

    static constexpr std::size_t limb_count = 4;
    static constexpr std::size_t simd_width = 1;
    static constexpr std::size_t mantissa_bits_per_limb =
        static_cast<std::size_t>(std::numeric_limits<T>::digits);
    static constexpr std::size_t approx_precision_bits =
        limb_count * mantissa_bits_per_limb;

    /** @brief Zéro du type de base. */
    [[nodiscard]] AXP_HOST_DEVICE static constexpr
    auto zero() noexcept -> T { return T(0); }

    /** @brief Test de finitude (scalaire). */
    [[nodiscard]] AXP_HOST_DEVICE static constexpr
    auto is_finite(T x) noexcept -> bool { return std::isfinite(x); }

    /** @brief Addition sans erreur (Knuth/Møller). */
    [[nodiscard]] AXP_HOST_DEVICE static constexpr
    auto TwoSum(T a, T b) noexcept -> std::pair<T, T> {
        return eft::TwoSum(a, b);
    }

    /** @brief Addition sans erreur avec |a| >= |b|. */
    [[nodiscard]] AXP_HOST_DEVICE static constexpr
    auto FastTwoSum(T a, T b) noexcept -> std::pair<T, T> {
        return eft::FastTwoSum(a, b);
    }

    /** @brief Multiplication sans erreur. */
    [[nodiscard]] AXP_HOST_DEVICE static constexpr
    auto TwoProd(T a, T b) noexcept -> std::pair<T, T> {
        return eft::TwoProd(a, b);
    }
};

// =========================================================================
/**
 * @brief Politique SIMD — utilise les EFT de @c simd_eft.hpp.
 *
 * W voies de @c float traitées simultanément.
 * CPU uniquement (pas de support CUDA).
 *
 * Sur AVX2  : W = 8  (@c __m256).
 * Sur AVX-512 : W = 16 (@c __m512).
 */
// =========================================================================
#if !defined(__CUDACC__)
struct SimdFloatPolicy {
    using element_type = simd_eft::floatv;
    using scalar_type  = float;

    static constexpr std::size_t limb_count = 4;
    static constexpr std::size_t simd_width = simd_eft::width;
    static constexpr std::size_t mantissa_bits_per_limb = 24;
    static constexpr std::size_t approx_precision_bits =
        limb_count * mantissa_bits_per_limb;

    /** @brief Zéro vectorisé. */
    [[nodiscard]] static
    auto zero() noexcept -> element_type { return element_type(0.0f); }

    /** @brief Finitude — pour SIMD on ne teste pas (le caller gère). */
    [[nodiscard]] static
    auto is_finite(element_type /*x*/) noexcept -> bool { return true; }

    /** @brief TwoSum vectorisé. */
    [[nodiscard]] static
    auto TwoSum(element_type a, element_type b) noexcept
        -> std::pair<element_type, element_type> {
        return simd_eft::TwoSum(a, b);
    }

    /** @brief FastTwoSum vectorisé. */
    [[nodiscard]] static
    auto FastTwoSum(element_type a, element_type b) noexcept
        -> std::pair<element_type, element_type> {
        return simd_eft::FastTwoSum(a, b);
    }

    /** @brief TwoProd vectorisé. */
    [[nodiscard]] static
    auto TwoProd(element_type a, element_type b) noexcept
        -> std::pair<element_type, element_type> {
        return simd_eft::TwoProd(a, b);
    }
};

// =========================================================================
/**
 * @brief Politique SIMD double — utilise les EFT de @c simd_eft_double.hpp.
 *
 * W voies de @c double traitées simultanément.
 * CPU uniquement (pas de support CUDA).
 *
 * Sur AVX2    : W = 4  (@c __m256d).
 * Sur AVX-512 : W = 8  (@c __m512d).
 */
// =========================================================================
struct SimdDoublePolicy {
    using element_type = simd_eft_d::doublev;
    using scalar_type  = double;

    static constexpr std::size_t limb_count = 4;
    static constexpr std::size_t simd_width = simd_eft_d::width;
    static constexpr std::size_t mantissa_bits_per_limb = 53;
    static constexpr std::size_t approx_precision_bits =
        limb_count * mantissa_bits_per_limb;

    /** @brief Zéro vectorisé. */
    [[nodiscard]] static
    auto zero() noexcept -> element_type { return element_type(0.0); }

    /** @brief Finitude — pour SIMD on ne teste pas (le caller gère). */
    [[nodiscard]] static
    auto is_finite(element_type /*x*/) noexcept -> bool { return true; }

    /** @brief TwoSum vectorisé (double). */
    [[nodiscard]] static
    auto TwoSum(element_type a, element_type b) noexcept
        -> std::pair<element_type, element_type> {
        return simd_eft_d::TwoSum(a, b);
    }

    /** @brief FastTwoSum vectorisé (double). */
    [[nodiscard]] static
    auto FastTwoSum(element_type a, element_type b) noexcept
        -> std::pair<element_type, element_type> {
        return simd_eft_d::FastTwoSum(a, b);
    }

    /** @brief TwoProd vectorisé (double). */
    [[nodiscard]] static
    auto TwoProd(element_type a, element_type b) noexcept
        -> std::pair<element_type, element_type> {
        return simd_eft_d::TwoProd(a, b);
    }
};
#endif // !defined(__CUDACC__)

} // namespace aXp

#endif // AXP_ARITH_POLICY_HPP
