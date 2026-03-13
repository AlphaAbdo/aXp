// SPDX-License-Identifier: MIT
/**
 * @file expansion.hpp
 * @brief Unified multi-precision type — @c expansion<Policy>.
 *
 * This is the **single** type template for all aXp multi-precision numbers.
 * The Policy parameter selects the backend (scalar float, scalar double,
 * SIMD float, SIMD double) without changing the user-visible type name.
 *
 * @verbatim
 *  expansion<ScalarPolicy<float>>     ←→  fp128   (4×float,  ~96-bit)
 *  expansion<ScalarPolicy<double>>    ←→  fp256   (4×double, ~212-bit)
 *  expansion<SimdFloatPolicy>         ←→  fp128v  (8-wide AVX2 float)
 *  expansion<SimdDoublePolicy>        ←→  fp256v  (4-wide AVX2 double)
 * @endverbatim
 *
 * @par Design Principle
 *   The variable type should never hint which backend was chosen.
 *   All four types share the same class template. The Policy provides:
 *     - @c element_type — the scalar or SIMD limb type
 *     - @c limb_count, @c simd_width — compile-time constants
 *     - @c TwoSum, @c FastTwoSum, @c TwoProd — EFT primitives
 *
 * @par Relationship to multi_precision_fp
 *   This class replaces the old split design where @c multi_precision_fp,
 *   @c fp128v, and @c fp256v were three separate unrelated types.
 *   The old types are preserved as aliases for backward compatibility.
 *
 * @author  aXp — Bibliothèque multi-précision flottante
 * @version 0.3.0
 */

#ifndef AXP_EXPANSION_HPP
#define AXP_EXPANSION_HPP

#include "traits.hpp"
#include "policy.hpp"
#include "../arithmetic/foundation.ipp"
#include "../arithmetic/optimized.ipp"

#include <array>
#include <cstddef>
#include <cmath>
#include <type_traits>

#ifndef __CUDA_ARCH__
#include <ostream>
#endif

// AVX2 intrinsics for optimized AoS↔SoA transpose in load/store
#if defined(__AVX2__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace aXp {

// Forward declaration
template<typename Policy>
class expansion;

// =========================================================================
/**
 * @brief Unified multi-precision floating-point type.
 *
 * @tparam Policy  An arithmetic policy providing element_type and EFT
 *                 operations. Must satisfy the ExpansionPolicy concept.
 *
 * The expansion stores N limbs of type @c Policy::element_type in
 * descending magnitude order (non-overlapping expansion).
 *
 * For scalar policies (simd_width == 1), this represents a single
 * multi-precision value. For SIMD policies (simd_width > 1), this
 * represents W values processed in parallel (SoA layout).
 */
// =========================================================================
template<typename Policy>
class expansion {
public:
    // ----- Type aliases ---------------------------------------------------
    using policy_type  = Policy;
    using element_type = typename Policy::element_type;
    using scalar_type  = typename Policy::scalar_type;
    using floatv       = element_type;
    using doublev      = element_type;
    using maskv        = bool;
    using dmaskv       = bool;

    static constexpr std::size_t N     = Policy::limb_count;
    static constexpr std::size_t W     = Policy::simd_width;
    static constexpr std::size_t precision_bits = Policy::approx_precision_bits;

    // ----- Data -----------------------------------------------------------
    /** Limbs in descending magnitude order. */
    std::array<element_type, N> limb{};

    // =====================================================================
    // Constructors
    // =====================================================================

    /** @brief Default: zero. */
    AXP_HOST_DEVICE constexpr expansion() noexcept {
        for (std::size_t i = 0; i < N; ++i)
            limb[i] = Policy::zero();
    }

    /** @brief From a single element (scalar or broadcast). */
    AXP_HOST_DEVICE constexpr explicit
    expansion(element_type value) noexcept {
        limb[0] = value;
        for (std::size_t i = 1; i < N; ++i)
            limb[i] = Policy::zero();
    }

    /** @brief From N elements directly. */
    AXP_HOST_DEVICE constexpr explicit
    expansion(const std::array<element_type, N>& arr) noexcept
        : limb(arr) { renormalize(); }

    /** @brief From 4 elements (common case for N=4). */
    AXP_HOST_DEVICE constexpr
    expansion(element_type l0, element_type l1,
              element_type l2, element_type l3) noexcept
        requires (N == 4)
        : limb{l0, l1, l2, l3} {}

    /** @brief Broadcast a scalar expansion into every SIMD lane. */
    template<typename SP>
    AXP_HOST_DEVICE constexpr explicit
    expansion(const expansion<SP>& value) noexcept
        requires (W > 1 && expansion<SP>::W == 1 && N == expansion<SP>::N &&
                  std::is_same_v<typename SP::scalar_type, scalar_type>)
    {
        for (std::size_t i = 0; i < N; ++i)
            limb[i] = element_type(value.limb[i]);
    }

    // =====================================================================
    // Scalar-only constructors (enabled when W == 1)
    // =====================================================================

    /**
     * @brief Construct from double (decompose into limbs).
     * @note Only for scalar float-limb policies (fp128).
     */
    AXP_HOST_DEVICE constexpr explicit
    expansion(double value) noexcept
        requires (W == 1 && !std::is_same_v<element_type, double>)
    {
        element_type remaining = static_cast<element_type>(value);
        limb[0] = remaining;
        double residual = value - static_cast<double>(remaining);
        for (std::size_t i = 1; i < N; ++i) {
            element_type l = static_cast<element_type>(residual);
            limb[i] = l;
            residual -= static_cast<double>(l);
        }
        renormalize();
    }

    // =====================================================================
    // Scalar-only accessors (enabled when W == 1)
    // =====================================================================

    /** @brief Head limb (fast approximation). */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto hi() const noexcept -> element_type
        requires (W == 1)
    { return limb[0]; }

    /** @brief Convert to double by summing all limbs. */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto to_double() const noexcept -> double
        requires (W == 1)
    {
        double sum = 0.0;
        for (std::size_t i = N; i-- > 0; )
            sum += static_cast<double>(limb[i]);
        return sum;
    }

    /** @brief Is this value zero? */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto is_zero() const noexcept -> bool
        requires (W == 1)
    {
        for (std::size_t i = 0; i < N; ++i)
            if (limb[i] != element_type(0)) return false;
        return true;
    }

    /** @brief Any limb NaN? */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto is_nan() const noexcept -> bool
        requires (W == 1)
    {
        for (std::size_t i = 0; i < N; ++i)
            if (std::isnan(limb[i])) return true;
        return false;
    }

    /** @brief Any limb infinite? */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto is_inf() const noexcept -> bool
        requires (W == 1)
    {
        for (std::size_t i = 0; i < N; ++i)
            if (std::isinf(limb[i])) return true;
        return false;
    }

    /** @brief Finite and well-formed? */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto is_finite() const noexcept -> bool
        requires (W == 1)
    { return !is_nan() && !is_inf(); }

    // =====================================================================
    // SIMD-only methods (enabled when W > 1)
    // =====================================================================

    /**
     * @brief Load W scalar expansions from contiguous array (AoS → SoA).
     * @tparam ScalarPolicy  The scalar policy type (auto-deduced).
     *
     * On AVX2 with N==4, uses SSE/AVX shuffle-based matrix transpose
     * instead of scalar gather to avoid the AoS→SoA bottleneck.
     */
    template<typename SP>
    [[nodiscard]] static
    expansion load(const expansion<SP>* arr) noexcept
        requires (W > 1)
    {
        namespace stdx = std::experimental;
        constexpr auto WW = W;
        expansion result;

#if defined(__AVX2__) && !defined(__CUDACC__)
        // =================================================================
        // AVX2 fast path — float, W=8, N=4
        // 8 contiguous __m128 loads + shuffle transpose ≈ 28 instructions
        // vs. 32 scalar gathers + 4 copy_from in the generic path.
        // =================================================================
        if constexpr (std::is_same_v<typename SP::scalar_type, float>
                      && WW == 8 && N == 4) {
            const float* base = reinterpret_cast<const float*>(arr);
            // Load 8 scalar expansions (each 4 floats = __m128)
            __m128 r0 = _mm_loadu_ps(base +  0);   // arr[0]
            __m128 r1 = _mm_loadu_ps(base +  4);   // arr[1]
            __m128 r2 = _mm_loadu_ps(base +  8);   // arr[2]
            __m128 r3 = _mm_loadu_ps(base + 12);   // arr[3]
            __m128 r4 = _mm_loadu_ps(base + 16);   // arr[4]
            __m128 r5 = _mm_loadu_ps(base + 20);   // arr[5]
            __m128 r6 = _mm_loadu_ps(base + 24);   // arr[6]
            __m128 r7 = _mm_loadu_ps(base + 28);   // arr[7]

            // Transpose lower 4×4 block  {r0..r3}
            __m128 t0 = _mm_unpacklo_ps(r0, r1);   // a0l0 a1l0  a0l1 a1l1
            __m128 t1 = _mm_unpackhi_ps(r0, r1);   // a0l2 a1l2  a0l3 a1l3
            __m128 t2 = _mm_unpacklo_ps(r2, r3);   // a2l0 a3l0  a2l1 a3l1
            __m128 t3 = _mm_unpackhi_ps(r2, r3);   // a2l2 a3l2  a2l3 a3l3
            __m128 u0 = _mm_movelh_ps(t0, t2);     // a0l0..a3l0
            __m128 u1 = _mm_movehl_ps(t2, t0);     // a0l1..a3l1
            __m128 u2 = _mm_movelh_ps(t1, t3);     // a0l2..a3l2
            __m128 u3 = _mm_movehl_ps(t3, t1);     // a0l3..a3l3

            // Transpose upper 4×4 block  {r4..r7}
            __m128 t4 = _mm_unpacklo_ps(r4, r5);
            __m128 t5 = _mm_unpackhi_ps(r4, r5);
            __m128 t6 = _mm_unpacklo_ps(r6, r7);
            __m128 t7 = _mm_unpackhi_ps(r6, r7);
            __m128 v0 = _mm_movelh_ps(t4, t6);     // a4l0..a7l0
            __m128 v1 = _mm_movehl_ps(t6, t4);     // a4l1..a7l1
            __m128 v2 = _mm_movelh_ps(t5, t7);     // a4l2..a7l2
            __m128 v3 = _mm_movehl_ps(t7, t5);     // a4l3..a7l3

            // Combine 128-bit halves → 256-bit SIMD limbs
            alignas(32) float buf[8];
            auto combine_store = [&](int k, __m128 lo, __m128 hi) {
                __m256 wide = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(lo), hi, 1);
                _mm256_store_ps(buf, wide);
                result.limb[k].copy_from(buf, stdx::element_aligned);
            };
            combine_store(0, u0, v0);
            combine_store(1, u1, v1);
            combine_store(2, u2, v2);
            combine_store(3, u3, v3);
            return result;
        }
        // =================================================================
        // AVX2 fast path — double, W=4, N=4
        // 4 contiguous __m256d loads + 4×4 double transpose.
        // =================================================================
        else if constexpr (std::is_same_v<typename SP::scalar_type, double>
                           && WW == 4 && N == 4) {
            const double* base = reinterpret_cast<const double*>(arr);
            __m256d r0 = _mm256_loadu_pd(base +  0);   // arr[0]
            __m256d r1 = _mm256_loadu_pd(base +  4);   // arr[1]
            __m256d r2 = _mm256_loadu_pd(base +  8);   // arr[2]
            __m256d r3 = _mm256_loadu_pd(base + 12);   // arr[3]

            __m256d t0 = _mm256_unpacklo_pd(r0, r1);   // a0l0 a1l0 | a0l2 a1l2
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);   // a0l1 a1l1 | a0l3 a1l3
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);   // a2l0 a3l0 | a2l2 a3l2
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);   // a2l1 a3l1 | a2l3 a3l3

            __m256d l0 = _mm256_permute2f128_pd(t0, t2, 0x20); // a0l0..a3l0
            __m256d l1 = _mm256_permute2f128_pd(t1, t3, 0x20); // a0l1..a3l1
            __m256d l2 = _mm256_permute2f128_pd(t0, t2, 0x31); // a0l2..a3l2
            __m256d l3 = _mm256_permute2f128_pd(t1, t3, 0x31); // a0l3..a3l3

            alignas(32) double buf[4];
            auto store_limb = [&](int k, __m256d v) {
                _mm256_store_pd(buf, v);
                result.limb[k].copy_from(buf, stdx::element_aligned);
            };
            store_limb(0, l0);
            store_limb(1, l1);
            store_limb(2, l2);
            store_limb(3, l3);
            return result;
        }
        else
#endif
        {
            // Generic fallback — scalar gather through bounce buffer
            for (std::size_t k = 0; k < N; ++k) {
                alignas(64) typename SP::element_type buf[WW];
                for (std::size_t i = 0; i < WW; ++i)
                    buf[i] = arr[i].limb[k];
                result.limb[k].copy_from(buf, stdx::element_aligned);
            }
        }
        return result;
    }

    /**
     * @brief Store W values to contiguous scalar expansions (SoA → AoS).
     *
     * On AVX2 with N==4, uses SSE/AVX shuffle-based matrix transpose
     * instead of scalar scatter to avoid the SoA→AoS bottleneck.
     */
    template<typename SP>
    void store(expansion<SP>* arr) const noexcept
        requires (W > 1)
    {
        namespace stdx = std::experimental;
        constexpr auto WW = W;

#if defined(__AVX2__) && !defined(__CUDACC__)
        // =================================================================
        // AVX2 fast path — float, W=8, N=4
        // =================================================================
        if constexpr (std::is_same_v<typename SP::scalar_type, float>
                      && WW == 8 && N == 4) {
            alignas(32) float b0[8], b1[8], b2[8], b3[8];
            limb[0].copy_to(b0, stdx::element_aligned);
            limb[1].copy_to(b1, stdx::element_aligned);
            limb[2].copy_to(b2, stdx::element_aligned);
            limb[3].copy_to(b3, stdx::element_aligned);

            __m256 s0 = _mm256_load_ps(b0);
            __m256 s1 = _mm256_load_ps(b1);
            __m256 s2 = _mm256_load_ps(b2);
            __m256 s3 = _mm256_load_ps(b3);

            // Split into 128-bit halves
            __m128 lo0 = _mm256_castps256_ps128(s0);
            __m128 hi0 = _mm256_extractf128_ps(s0, 1);
            __m128 lo1 = _mm256_castps256_ps128(s1);
            __m128 hi1 = _mm256_extractf128_ps(s1, 1);
            __m128 lo2 = _mm256_castps256_ps128(s2);
            __m128 hi2 = _mm256_extractf128_ps(s2, 1);
            __m128 lo3 = _mm256_castps256_ps128(s3);
            __m128 hi3 = _mm256_extractf128_ps(s3, 1);

            // Transpose lower 4×4 → arr[0..3]
            __m128 t0 = _mm_unpacklo_ps(lo0, lo1);   // l0[0] l1[0]  l0[1] l1[1]
            __m128 t1 = _mm_unpackhi_ps(lo0, lo1);   // l0[2] l1[2]  l0[3] l1[3]
            __m128 t2 = _mm_unpacklo_ps(lo2, lo3);   // l2[0] l3[0]  l2[1] l3[1]
            __m128 t3 = _mm_unpackhi_ps(lo2, lo3);   // l2[2] l3[2]  l2[3] l3[3]

            float* base = reinterpret_cast<float*>(arr);
            _mm_storeu_ps(base +  0, _mm_movelh_ps(t0, t2));   // arr[0]
            _mm_storeu_ps(base +  4, _mm_movehl_ps(t2, t0));   // arr[1]
            _mm_storeu_ps(base +  8, _mm_movelh_ps(t1, t3));   // arr[2]
            _mm_storeu_ps(base + 12, _mm_movehl_ps(t3, t1));   // arr[3]

            // Transpose upper 4×4 → arr[4..7]
            __m128 t4 = _mm_unpacklo_ps(hi0, hi1);
            __m128 t5 = _mm_unpackhi_ps(hi0, hi1);
            __m128 t6 = _mm_unpacklo_ps(hi2, hi3);
            __m128 t7 = _mm_unpackhi_ps(hi2, hi3);

            _mm_storeu_ps(base + 16, _mm_movelh_ps(t4, t6));   // arr[4]
            _mm_storeu_ps(base + 20, _mm_movehl_ps(t6, t4));   // arr[5]
            _mm_storeu_ps(base + 24, _mm_movelh_ps(t5, t7));   // arr[6]
            _mm_storeu_ps(base + 28, _mm_movehl_ps(t7, t5));   // arr[7]
            return;
        }
        // =================================================================
        // AVX2 fast path — double, W=4, N=4
        // =================================================================
        else if constexpr (std::is_same_v<typename SP::scalar_type, double>
                           && WW == 4 && N == 4) {
            alignas(32) double b0[4], b1[4], b2[4], b3[4];
            limb[0].copy_to(b0, stdx::element_aligned);
            limb[1].copy_to(b1, stdx::element_aligned);
            limb[2].copy_to(b2, stdx::element_aligned);
            limb[3].copy_to(b3, stdx::element_aligned);

            __m256d s0 = _mm256_load_pd(b0);
            __m256d s1 = _mm256_load_pd(b1);
            __m256d s2 = _mm256_load_pd(b2);
            __m256d s3 = _mm256_load_pd(b3);

            __m256d t0 = _mm256_unpacklo_pd(s0, s1);   // l0[0] l1[0] | l0[2] l1[2]
            __m256d t1 = _mm256_unpackhi_pd(s0, s1);   // l0[1] l1[1] | l0[3] l1[3]
            __m256d t2 = _mm256_unpacklo_pd(s2, s3);
            __m256d t3 = _mm256_unpackhi_pd(s2, s3);

            double* base = reinterpret_cast<double*>(arr);
            _mm256_storeu_pd(base +  0, _mm256_permute2f128_pd(t0, t2, 0x20));
            _mm256_storeu_pd(base +  4, _mm256_permute2f128_pd(t1, t3, 0x20));
            _mm256_storeu_pd(base +  8, _mm256_permute2f128_pd(t0, t2, 0x31));
            _mm256_storeu_pd(base + 12, _mm256_permute2f128_pd(t1, t3, 0x31));
            return;
        }
        else
#endif
        {
            // Generic fallback — scalar scatter through bounce buffer
            for (std::size_t k = 0; k < N; ++k) {
                alignas(64) typename SP::element_type buf[WW];
                limb[k].copy_to(buf, stdx::element_aligned);
                for (std::size_t i = 0; i < WW; ++i)
                    arr[i].limb[k] = buf[i];
            }
        }
    }

    /**
     * @brief Extract one lane as a scalar expansion.
     */
    template<typename SP = void>
    [[nodiscard]]
    auto extract(std::size_t lane) const noexcept
        requires (W > 1)
    {
        // Determine the corresponding scalar policy's element type
        using ScalarT = std::conditional_t<
            std::is_same_v<element_type, std::experimental::native_simd<float>>,
            float, double>;

        expansion<ScalarPolicy<ScalarT>> result;
        for (std::size_t k = 0; k < N; ++k)
            result.limb[k] = ScalarT(limb[k][lane]);
        return result;
    }

    /**
     * @brief Insert a scalar expansion into one lane.
     */
    template<typename SP>
    void insert(std::size_t lane, const expansion<SP>& val) noexcept
        requires (W > 1)
    {
        namespace stdx = std::experimental;
        constexpr auto WW = W;
        for (std::size_t k = 0; k < N; ++k) {
            alignas(64) typename SP::element_type buf[WW];
            limb[k].copy_to(buf, stdx::element_aligned);
            buf[lane] = val.limb[k];
            limb[k].copy_from(buf, stdx::element_aligned);
        }
    }

    // =====================================================================
    // Renormalize
    // =====================================================================

    /**
     * @brief Restore descending-magnitude invariant.
     * Two-pass Hida-Li-Bailey renormalization.
     * Works identically for scalar and SIMD (EFT is lane-independent).
     */
    AXP_HOST_DEVICE constexpr
    void renormalize() noexcept {
        for (std::size_t i = N - 1; i > 0; --i) {
            auto [s, e] = Policy::TwoSum(limb[i-1], limb[i]);
            limb[i-1] = s;  limb[i] = e;
        }
        for (std::size_t i = 0; i + 1 < N; ++i) {
            auto [s, e] = Policy::FastTwoSum(limb[i], limb[i+1]);
            limb[i] = s;  limb[i+1] = e;
        }
    }

    // =====================================================================
    // Unary operators
    // =====================================================================

    /** @brief Negation. */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator-() const noexcept -> expansion {
        expansion result;
        for (std::size_t i = 0; i < N; ++i)
            result.limb[i] = -limb[i];
        return result;
    }

    /** @brief Identity. */
    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator+() const noexcept -> const expansion& { return *this; }

    // =====================================================================
    // Comparison operators (scalar only)
    // =====================================================================

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator==(const expansion& rhs) const noexcept -> bool
        requires (W == 1)
    {
        for (std::size_t i = 0; i < N; ++i)
            if (limb[i] != rhs.limb[i]) return false;
        return true;
    }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator!=(const expansion& rhs) const noexcept -> bool
        requires (W == 1)
    { return !(*this == rhs); }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator<(const expansion& rhs) const noexcept -> bool
        requires (W == 1)
    { return to_double() < rhs.to_double(); }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator<=(const expansion& rhs) const noexcept -> bool
        requires (W == 1)
    { return !(rhs < *this); }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator>(const expansion& rhs) const noexcept -> bool
        requires (W == 1)
    { return rhs < *this; }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    auto operator>=(const expansion& rhs) const noexcept -> bool
        requires (W == 1)
    { return !(*this < rhs); }

    // =====================================================================
    // Arithmetic operators
    // =====================================================================

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    friend auto operator+(const expansion& a, const expansion& b) noexcept -> expansion {
        expansion r;
        if constexpr (N == 4) {
            if constexpr (W == 1) {
                if (opt::needs_fallback<Policy>(a.limb, b.limb))
                    r.limb = detail::ref_add<element_type, N>(a.limb, b.limb);
                else
                    r.limb = opt::add4<Policy>(a.limb, b.limb);
            } else {
                r.limb = opt::add4<Policy>(a.limb, b.limb);
            }
        } else {
            r.limb = detail::ref_add<element_type, N>(a.limb, b.limb);
        }
        return r;
    }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    friend auto operator-(const expansion& a, const expansion& b) noexcept -> expansion {
        expansion r;
        if constexpr (N == 4) {
            if constexpr (W == 1) {
                if (opt::needs_fallback<Policy>(a.limb, b.limb))
                    r.limb = detail::ref_sub<element_type, N>(a.limb, b.limb);
                else
                    r.limb = opt::sub4<Policy>(a.limb, b.limb);
            } else {
                r.limb = opt::sub4<Policy>(a.limb, b.limb);
            }
        } else {
            r.limb = detail::ref_sub<element_type, N>(a.limb, b.limb);
        }
        return r;
    }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    friend auto operator*(const expansion& a, const expansion& b) noexcept -> expansion {
        expansion r;
        if constexpr (N == 4) {
            if constexpr (W == 1) {
                if (opt::needs_fallback<Policy>(a.limb, b.limb))
                    r.limb = detail::ref_mul<element_type, N>(a.limb, b.limb);
                else
                    r.limb = opt::mul4<Policy>(a.limb, b.limb);
            } else {
                r.limb = opt::mul4<Policy>(a.limb, b.limb);
            }
        } else {
            r.limb = detail::ref_mul<element_type, N>(a.limb, b.limb);
        }
        return r;
    }

    [[nodiscard]] AXP_HOST_DEVICE constexpr
    friend auto operator/(const expansion& a, const expansion& b) noexcept -> expansion {
        expansion r;
        if constexpr (N == 4) {
            if constexpr (W == 1) {
                if (opt::needs_fallback<Policy>(a.limb, b.limb))
                    r.limb = detail::ref_div<element_type, N>(a.limb, b.limb);
                else
                    r.limb = opt::div4<Policy>(a.limb, b.limb);
            } else {
                r.limb = opt::div4<Policy>(a.limb, b.limb);
            }
        } else {
            r.limb = detail::ref_div<element_type, N>(a.limb, b.limb);
        }
        return r;
    }

    // =====================================================================
    // Compound assignment
    // =====================================================================

    AXP_HOST_DEVICE constexpr
    auto operator+=(const expansion& rhs) noexcept -> expansion&
    { *this = *this + rhs; return *this; }

    AXP_HOST_DEVICE constexpr
    auto operator-=(const expansion& rhs) noexcept -> expansion&
    { *this = *this - rhs; return *this; }

    AXP_HOST_DEVICE constexpr
    auto operator*=(const expansion& rhs) noexcept -> expansion&
    { *this = *this * rhs; return *this; }

    AXP_HOST_DEVICE constexpr
    auto operator/=(const expansion& rhs) noexcept -> expansion&
    { *this = *this / rhs; return *this; }

    // =====================================================================
    // Stream output (host only)
    // =====================================================================
#ifndef __CUDA_ARCH__
    friend auto operator<<(std::ostream& os, const expansion& v) -> std::ostream&
        requires (W == 1)
    {
        os << "expansion<" << precision_bits << ">{";
        for (std::size_t i = 0; i < N; ++i) {
            if (i > 0) os << ", ";
            os << v.limb[i];
        }
        os << "}";
        return os;
    }
#endif
};

// =========================================================================
// Type aliases — the user sees THESE, never the Policy directly.
// =========================================================================

} // namespace aXp

#endif // AXP_EXPANSION_HPP
