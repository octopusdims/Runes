include_directories("${PROJECT_SOURCE_DIR}/src")

add_executable(runes-hash-benchmark stable_hash.cpp)
if(TARGET Runes::Algorithms)
    add_executable(runes-algorithms-benchmark algorithms.cpp)
    target_link_libraries(runes-algorithms-benchmark PRIVATE Runes::Algorithms)
    foreach(backend CPU Vulkan)
        if(TARGET Runes::${backend})
            string(TOUPPER "${backend}" upper)
            target_link_libraries(runes-algorithms-benchmark PRIVATE Runes::${backend})
            target_compile_definitions(runes-algorithms-benchmark PRIVATE RUNES_BENCH_${upper}=1)
        endif()
    endforeach()
    if(WIN32)
        target_link_libraries(runes-algorithms-benchmark PRIVATE psapi)
    endif()
endif()
target_link_libraries(runes-hash-benchmark PRIVATE Runes::DSL Runes::ASTToIR)
set_target_properties(runes-hash-benchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
execute_process(COMMAND git -C "${PROJECT_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE _runes_bench_revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git -C "${PROJECT_SOURCE_DIR}" status --porcelain
    OUTPUT_VARIABLE _runes_bench_status OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _runes_bench_revision)
    set(_runes_bench_revision "unreported")
    set(_runes_bench_dirty "unreported")
elseif(_runes_bench_status)
    set(_runes_bench_dirty "true")
else()
    set(_runes_bench_dirty "false")
endif()
if(TARGET Runes::CodegenMSL)
add_executable(runes-dsl-benchmark dsl_cost.cpp)
target_link_libraries(runes-dsl-benchmark PRIVATE Runes::Interpreter Runes::CodegenMSL)
if(TARGET Runes::CPU)
    target_link_libraries(runes-dsl-benchmark PRIVATE Runes::CPU)
    target_compile_definitions(runes-dsl-benchmark PRIVATE RUNES_BENCH_CPU=1)
endif()
if(TARGET Runes::Graphics)
    target_link_libraries(runes-dsl-benchmark PRIVATE Runes::Graphics)
    target_compile_definitions(runes-dsl-benchmark PRIVATE RUNES_BENCH_GRAPHICS=1)
endif()
if(TARGET Runes::CodegenSPIRV)
    target_link_libraries(runes-dsl-benchmark PRIVATE Runes::CodegenSPIRV)
    target_compile_definitions(runes-dsl-benchmark PRIVATE RUNES_BENCH_SPIRV=1)
endif()
if(TARGET Runes::Vulkan)
    target_link_libraries(runes-dsl-benchmark PRIVATE Runes::Vulkan)
    target_compile_definitions(runes-dsl-benchmark PRIVATE RUNES_BENCH_VULKAN=1)
endif()
if(TARGET Runes::Metal)
    target_link_libraries(runes-dsl-benchmark PRIVATE Runes::Metal)
    target_compile_definitions(runes-dsl-benchmark PRIVATE RUNES_BENCH_METAL=1)
endif()
target_compile_definitions(runes-dsl-benchmark PRIVATE
    RUNES_BENCH_REVISION="${_runes_bench_revision}"
    RUNES_BENCH_SOURCE_DIRTY="${_runes_bench_dirty}"
    RUNES_BENCH_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    RUNES_BENCH_BUILD_TYPE="$<CONFIG>")
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.dsl_benchmark.smoke LABEL host COMMAND ${CMAKE_COMMAND}
        "-DRUNES_BENCHMARK=$<TARGET_FILE:runes-dsl-benchmark>"
        "-DRUNES_BENCHMARK_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/dsl-cost-smoke"
        -P "${PROJECT_SOURCE_DIR}/tests/cmake/run_dsl_benchmark_smoke.cmake")
    set_tests_properties(runes.dsl_benchmark.smoke PROPERTIES TIMEOUT 180)
endif()

endif()

add_executable(runes-interpreter-benchmark interpreter_dispatch.cpp)
target_link_libraries(runes-interpreter-benchmark PRIVATE Runes::Interpreter)
target_compile_definitions(runes-interpreter-benchmark PRIVATE
    RUNES_BENCH_REVISION="${_runes_bench_revision}"
    RUNES_BENCH_SOURCE_DIRTY="${_runes_bench_dirty}"
    RUNES_BENCH_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    RUNES_BENCH_BUILD_TYPE="$<CONFIG>")
set_target_properties(runes-interpreter-benchmark PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.interpreter_benchmark.smoke LABEL host COMMAND ${CMAKE_COMMAND}
        "-DRUNES_BENCHMARK=$<TARGET_FILE:runes-interpreter-benchmark>"
        -P "${PROJECT_SOURCE_DIR}/tests/cmake/run_interpreter_benchmark_smoke.cmake")
    set_tests_properties(runes.interpreter_benchmark.smoke PROPERTIES TIMEOUT 60)
endif()

if(TARGET Runes::CodegenMSLGraphics)
    target_link_libraries(runes-dsl-benchmark PRIVATE Runes::CodegenMSLGraphics)
endif()
