// SPDX-License-Identifier: MIT
/**
 * @file types.hpp
 * @brief All aXp type aliases — single source of truth.
 *
 * This file defines the user-facing type names. Users include this
 * (or the umbrella header) and never need to see Policy types.
 *
 * @note The unified @c expansion<Policy> model is now the primary API.
 *       The familiar @c fp128/@c fp256/@c fp128v/@c fp256v names now
 *       refer to expansion-based types. Transitional @c xp* aliases are
 *       preserved for source compatibility.
 */

#ifndef AXP_TYPES_HPP
#define AXP_TYPES_HPP

#include "expansion.hpp"

namespace aXp {

// =========================================================================
// Unified types (expansion<Policy>)
// =========================================================================

/** 4 × float scalar — ~96 bits mantissa. */
using fp128 = expansion<ScalarPolicy<float>>;

/** 4 × double scalar — ~212 bits mantissa. */
using fp256 = expansion<ScalarPolicy<double>>;

#if !defined(__CUDACC__)
/** 4 × simd<float> — AVX-width batch, ~96 bits per lane. */
using fp128v = expansion<SimdFloatPolicy>;

/** 4 × simd<double> — AVX-width batch, ~212 bits per lane. */
using fp256v = expansion<SimdDoublePolicy>;

/** SIMD width constants kept for source compatibility. */
inline constexpr std::size_t fp128v_width = fp128v::W;
inline constexpr std::size_t fp256v_width = fp256v::W;
#endif

// =========================================================================
// Transitional aliases — preserved for compatibility
// =========================================================================

using xp128 = fp128;
using xp256 = fp256;

#if !defined(__CUDACC__)
using xp128v = fp128v;
using xp256v = fp256v;

inline constexpr std::size_t xp128v_width = fp128v_width;
inline constexpr std::size_t xp256v_width = fp256v_width;
#endif

} // namespace aXp

#endif // AXP_TYPES_HPP
