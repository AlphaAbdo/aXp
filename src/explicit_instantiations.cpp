// SPDX-License-Identifier: MIT
// aXp Multi-Precision Floating-Point Library
// explicit_instantiations.cpp — Explicit template instantiations for common types
//
// This file forces the compiler to instantiate the unified scalar expansion
// configurations, which can improve link times and catch errors early.

#include "aXp/core/types.hpp"

namespace aXp {

template class expansion<ScalarPolicy<float>>;
template class expansion<ScalarPolicy<double>>;

} // namespace aXp
