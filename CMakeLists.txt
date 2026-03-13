cmake_minimum_required(VERSION 3.25)
project(aXp
    VERSION     0.1.0
    LANGUAGES   CXX
    DESCRIPTION "aXp Multi-Precision Floating-Point Library"
)

# ============================================================================
# Global settings
# ============================================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- Strict floating-point flags (required for EFT correctness) ----
# -ffp-contract=off : prevents compiler from auto-fusing a*b+c → fma
#                     (TwoSum requires each op to round independently)
# -march=native     : enables hardware FMA instruction for std::fma()
#                     (our TwoProd_FMA calls std::fma() explicitly —
#                      this is NOT auto-fusion, it's an exact operation)
# Only apply to CXX to avoid passing raw flags to nvcc
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CXX>:-march=native>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-frounding-math>
)

# ============================================================================
# Core header-only library (interface target)
# ============================================================================
add_library(aXp_headers INTERFACE)
target_include_directories(aXp_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# ============================================================================
# Compiled library (explicit instantiations)
# ============================================================================
add_library(aXp_core STATIC
    src/explicit_instantiations.cpp
)
target_link_libraries(aXp_core PUBLIC aXp_headers)

# ============================================================================
# Options
# ============================================================================
option(AXP_BUILD_TESTS      "Build test executables"         ON)
option(AXP_BUILD_BENCHMARKS "Build benchmark executables"    ON)
option(AXP_BUILD_GPU        "Build CUDA GPU tests"          OFF)

# ============================================================================
# Tests
# ============================================================================
if(AXP_BUILD_TESTS)
    enable_testing()

    # -- Find MPFR (required for precision-validation tests) --
    find_library(MPFR_LIB mpfr)
    find_library(GMP_LIB gmp)
    find_path(MPFR_INCLUDE mpfr.h)

    if(NOT MPFR_LIB OR NOT GMP_LIB)
        message(WARNING "MPFR/GMP not found — precision tests will not be built.\n"
                        "Install with: sudo apt install libmpfr-dev libgmp-dev")
    endif()

    # ── Unit tests (tests/unit/) ──────────────────────────────────────────

    add_executable(test_algebra tests/unit/test_algebra.cpp)
    target_link_libraries(test_algebra PRIVATE aXp_core)
    add_test(NAME unit_algebra COMMAND test_algebra)

    add_executable(test_constructors tests/unit/test_constructors.cpp)
    target_link_libraries(test_constructors PRIVATE aXp_core)
    add_test(NAME unit_constructors COMMAND test_constructors)

    add_executable(test_eft tests/unit/test_eft.cpp)
    target_link_libraries(test_eft PRIVATE aXp_core)
    add_test(NAME unit_eft COMMAND test_eft)

    add_executable(test_baseline_dd tests/unit/test_baseline_dd.cpp)
    target_link_libraries(test_baseline_dd PRIVATE aXp_core)
    add_test(NAME unit_baseline_dd COMMAND test_baseline_dd)

    add_executable(test_math tests/unit/test_math.cpp)
    target_link_libraries(test_math PRIVATE aXp_core)
    add_test(NAME unit_math COMMAND test_math)

    add_executable(test_expansion tests/unit/test_expansion.cpp)
    target_link_libraries(test_expansion PRIVATE aXp_headers)
    add_test(NAME unit_expansion COMMAND test_expansion)

    if(MPFR_LIB AND GMP_LIB)
        add_executable(test_audit_toolkit tests/unit/test_audit_toolkit.cpp)
        target_link_libraries(test_audit_toolkit PRIVATE aXp_core ${MPFR_LIB} ${GMP_LIB})
        if(MPFR_INCLUDE)
            target_include_directories(test_audit_toolkit PRIVATE ${MPFR_INCLUDE})
        endif()
        add_test(NAME unit_audit_toolkit COMMAND test_audit_toolkit)

        add_executable(test_edge_cases tests/unit/test_edge_cases.cpp)
        target_link_libraries(test_edge_cases PRIVATE aXp_core ${MPFR_LIB} ${GMP_LIB})
        if(MPFR_INCLUDE)
            target_include_directories(test_edge_cases PRIVATE ${MPFR_INCLUDE})
        endif()
        add_test(NAME unit_edge_cases COMMAND test_edge_cases)
    endif()

    # ── Precision / validation tests (tests/precision/) ───────────────────

    add_executable(test_cross_validation tests/precision/test_cross_validation.cpp)
    target_link_libraries(test_cross_validation PRIVATE aXp_core)
    add_test(NAME precision_cross_validation COMMAND test_cross_validation)

    if(MPFR_LIB AND GMP_LIB)
        add_executable(test_random tests/precision/test_random.cpp)
        target_link_libraries(test_random PRIVATE aXp_core ${MPFR_LIB} ${GMP_LIB})
        if(MPFR_INCLUDE)
            target_include_directories(test_random PRIVATE ${MPFR_INCLUDE})
        endif()
        add_test(NAME precision_random COMMAND test_random)
    endif()

    # ── Stress tests (tests/stress/) ──────────────────────────────────────

    add_executable(test_stress tests/stress/test_stress.cpp)
    target_link_libraries(test_stress PRIVATE aXp_core)
    add_test(NAME stress COMMAND test_stress)

    add_executable(test_convergence tests/stress/test_convergence.cpp)
    target_link_libraries(test_convergence PRIVATE aXp_core)
    add_test(NAME stress_convergence COMMAND test_convergence)

    # ── Operator-order automaton audit (tests/automata/) ────────────────

    if(MPFR_LIB AND GMP_LIB)
        add_executable(test_fp128_operator_automaton
            tests/automata/test_fp128_operator_automaton.cpp)
        target_link_libraries(test_fp128_operator_automaton
            PRIVATE aXp_core ${MPFR_LIB} ${GMP_LIB})
        if(MPFR_INCLUDE)
            target_include_directories(test_fp128_operator_automaton PRIVATE ${MPFR_INCLUDE})
        endif()
        target_compile_options(test_fp128_operator_automaton PRIVATE -O2)
        target_compile_definitions(test_fp128_operator_automaton PRIVATE NDEBUG)
    endif()
endif()

# ============================================================================
# Benchmarks
# ============================================================================
if(AXP_BUILD_BENCHMARKS)
    # bench_arithmetic and bench_simd moved into bench_comprehensive
    # (source files no longer exist as standalone)

    # Math functions precision + speed (float / double / fp128 / fp256 vs MPFR)
    if(MPFR_LIB AND GMP_LIB)
        add_executable(bench_math benchmarks/bench_math.cpp)
        target_link_libraries(bench_math PRIVATE aXp_headers ${MPFR_LIB} ${GMP_LIB})
        if(MPFR_INCLUDE)
            target_include_directories(bench_math PRIVATE ${MPFR_INCLUDE})
        endif()
        target_compile_options(bench_math PRIVATE -O2)
        target_compile_definitions(bench_math PRIVATE NDEBUG)
    endif()

    # Comprehensive benchmark: float vs double vs DD vs fp128 vs fp128v
    add_executable(bench_comprehensive benchmarks/bench_comprehensive.cpp)
    target_link_libraries(bench_comprehensive PRIVATE aXp_headers)
    target_compile_options(bench_comprehensive PRIVATE -O2)
    target_compile_definitions(bench_comprehensive PRIVATE NDEBUG)

    # Algorithmic comparison: fp256 (flat 4×double) vs QD (recursive DD-of-DD)
    add_executable(bench_fp256_vs_qd benchmarks/bench_fp256_vs_qd.cpp)
    target_link_libraries(bench_fp256_vs_qd PRIVATE aXp_headers)
    target_compile_options(bench_fp256_vs_qd PRIVATE -O2)
    target_compile_definitions(bench_fp256_vs_qd PRIVATE NDEBUG)

endif()

# ============================================================================
# CUDA / GPU tests
# ============================================================================
if(AXP_BUILD_GPU)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Detect native GPU architecture (CMake 3.24+) or fall back to broad target
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()

    # Common CUDA compile flags for strict FP
    set(AXP_CUDA_FLAGS
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-frounding-math>
    )

    # --- test_gpu (correctness) ---
    add_executable(test_gpu tests/gpu/test_gpu.cu)
    target_link_libraries(test_gpu PRIVATE aXp_headers)
    target_include_directories(test_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(test_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(test_gpu PRIVATE ${AXP_CUDA_FLAGS})

    if(AXP_BUILD_TESTS)
        add_test(NAME gpu_validation COMMAND test_gpu)
    endif()

    # --- bench_gpu (performance: fp128 vs double-double vs float vs double) ---
    add_executable(bench_gpu tests/gpu/bench_gpu.cu)
    target_link_libraries(bench_gpu PRIVATE aXp_headers)
    target_include_directories(bench_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(bench_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(bench_gpu PRIVATE
        ${AXP_CUDA_FLAGS}
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )

    if(AXP_BUILD_TESTS)
        add_test(NAME gpu_benchmark COMMAND bench_gpu)
    endif()

    # --- bench_gpu_scaling (K sweep: memory→compute transition) ---
    add_executable(bench_gpu_scaling tests/gpu/bench_gpu_scaling.cu)
    target_link_libraries(bench_gpu_scaling PRIVATE aXp_headers)
    target_include_directories(bench_gpu_scaling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(bench_gpu_scaling PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(bench_gpu_scaling PRIVATE
        ${AXP_CUDA_FLAGS}
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )

    # --- bench_gpu_distribution (precision distribution, MPFR ground truth) ---
    if(NOT MPFR_LIB)
        find_library(MPFR_LIB mpfr)
        find_library(GMP_LIB gmp)
        find_path(MPFR_INCLUDE mpfr.h)
    endif()
    if(MPFR_LIB AND GMP_LIB)
        add_executable(bench_gpu_distribution tests/gpu/bench_gpu_distribution.cu)
        target_link_libraries(bench_gpu_distribution PRIVATE aXp_headers ${MPFR_LIB} ${GMP_LIB})
        target_include_directories(bench_gpu_distribution PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(MPFR_INCLUDE)
            target_include_directories(bench_gpu_distribution PRIVATE ${MPFR_INCLUDE})
        endif()
        set_target_properties(bench_gpu_distribution PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
        target_compile_options(bench_gpu_distribution PRIVATE
            ${AXP_CUDA_FLAGS}
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        )
    else()
        message(WARNING "MPFR/GMP not found — bench_gpu_distribution will not be built.")
    endif()
endif()

# ============================================================================
# Custom targets (convenience wrappers)
# ============================================================================
add_custom_target(build_all DEPENDS aXp_core)

if(AXP_BUILD_TESTS)
    add_custom_target(run_tests
        COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Running all tests..."
    )

    add_custom_target(run_markov_fp128
        COMMAND test_markov_fp128 --samples 100000 --out-dir ${CMAKE_BINARY_DIR}/markov
        DEPENDS test_markov_fp128
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Running fp128 state-transition profiling..."
    )
endif()

if(AXP_BUILD_GPU)
    add_custom_target(run_gpu_bench
        COMMAND bench_gpu
        DEPENDS bench_gpu
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Running GPU performance benchmark..."
    )
endif()

# ============================================================================
# Install
# ============================================================================
install(DIRECTORY include/aXp DESTINATION include)
install(TARGETS aXp_core aXp_headers
    EXPORT aXpTargets
    ARCHIVE DESTINATION lib
)
