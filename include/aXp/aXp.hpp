// SPDX-License-Identifier: MIT
/**
 * @file aXp.hpp
 * @brief Umbrella header — includes the complete aXp library.
 *
 * Users can include just this file to get all aXp types and functions:
 * @code
 *   #include <aXp/aXp.hpp>
 *
 *   aXp::xp128 a(3.14f);           // scalar 4×float (~96-bit)
 *   aXp::xp256 b(3.14);            // scalar 4×double (~212-bit)
 *   auto c = aXp::sin(a);          // transcendental functions
 * @endcode
 */

#ifndef AXP_AXP_HPP
#define AXP_AXP_HPP

// ── Core types ───────────────────────────────────────────────────────────
#include "core/types.hpp"

// ── Math functions ───────────────────────────────────────────────────────
#include "math/functions128.hpp"
#include "math/functions256.hpp"
#if !defined(__CUDACC__)
#include "math/functions_simd.hpp"
#endif

// ── Baseline types ───────────────────────────────────────────────────────
#include "baseline/double_double.hpp"

#endif // AXP_AXP_HPP
