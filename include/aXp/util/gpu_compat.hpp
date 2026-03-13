// SPDX-License-Identifier: MIT
/**
 * @file gpu_compat.hpp
 * @brief GPU compatibility macros — AXP_HOST_DEVICE, AXP_HAS_FMA.
 *
 * Extracted from traits.hpp to allow fine-grained inclusion.
 * Other headers can include just this file for CUDA annotations
 * without pulling in the full traits machinery.
 */

#ifndef AXP_UTIL_GPU_COMPAT_HPP
#define AXP_UTIL_GPU_COMPAT_HPP

// ---------------------------------------------------------------------------
// Host/Device annotations
// ---------------------------------------------------------------------------
#ifdef __CUDACC__
  #define AXP_HOST_DEVICE __host__ __device__
  #define AXP_DEVICE      __device__
#else
  #define AXP_HOST_DEVICE
  #define AXP_DEVICE
#endif

// ---------------------------------------------------------------------------
// FMA detection
// ---------------------------------------------------------------------------
#ifdef __CUDACC__
  #define AXP_HAS_FMA 1
#elif defined(__FMA__)
  #define AXP_HAS_FMA 1
#else
  #define AXP_HAS_FMA 0
#endif

#endif // AXP_UTIL_GPU_COMPAT_HPP
