if(TARGET Runes::CPU)
    add_executable(runes-cpu-tests cpu_tests.cpp)
    target_link_libraries(runes-cpu-tests PRIVATE Runes::CPU Runes::Interpreter)
    add_test(NAME runes.cpu COMMAND runes-cpu-tests)
    set_tests_properties(runes.cpu PROPERTIES TIMEOUT 120)
endif()

if(TARGET Runes::Window)
    add_executable(runes-window-tests window_tests.cpp)
    target_link_libraries(runes-window-tests PRIVATE Runes::Window)
    add_test(NAME runes.window COMMAND runes-window-tests)
    set_tests_properties(runes.window PROPERTIES TIMEOUT 20)
    if(APPLE)
        add_executable(runes-window-cocoa-tests window_cocoa_tests.mm)
        target_link_libraries(runes-window-cocoa-tests PRIVATE Runes::Window "-framework AppKit")
        target_compile_options(runes-window-cocoa-tests PRIVATE -fobjc-arc)
        set_target_properties(runes-window-cocoa-tests PROPERTIES OBJCXX_STANDARD 23 OBJCXX_STANDARD_REQUIRED ON)
        add_test(NAME runes.window.cocoa COMMAND runes-window-cocoa-tests)
        set_tests_properties(runes.window.cocoa PROPERTIES TIMEOUT 20)
    endif()
endif()

add_executable(runes-core-tests core_tests.cpp)
target_link_libraries(runes-core-tests PRIVATE
    Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.core COMMAND runes-core-tests)
add_executable(runes-interpreter-tests interpreter_tests.cpp)
target_link_libraries(runes-interpreter-tests PRIVATE Runes::Interpreter)
add_test(NAME runes.interpreter COMMAND runes-interpreter-tests)
set_tests_properties(runes.interpreter PROPERTIES TIMEOUT 60)
function(runes_add_dsl_suite suite)
    add_executable(runes-${suite}-tests ${suite}_tests.cpp)
    target_link_libraries(runes-${suite}-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
    add_test(NAME runes.${suite} COMMAND runes-${suite}-tests)
    set_tests_properties(runes.${suite} PROPERTIES TIMEOUT 60)
    if(TARGET Runes::CPU)
        target_link_libraries(runes-${suite}-tests PRIVATE Runes::CPU)
        target_compile_definitions(runes-${suite}-tests PRIVATE RUNES_TEST_CPU=1)
        add_test(NAME runes.${suite}.cpu COMMAND runes-${suite}-tests --cpu)
        set_tests_properties(runes.${suite}.cpu PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET Runes::Vulkan)
        target_link_libraries(runes-${suite}-tests PRIVATE Runes::Vulkan Runes::CodegenSPIRV)
        target_compile_definitions(runes-${suite}-tests PRIVATE RUNES_TEST_VULKAN=1)
        add_test(NAME runes.${suite}.vulkan COMMAND runes-${suite}-tests --vulkan)
        set_tests_properties(runes.${suite}.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    if(TARGET Runes::Metal AND NOT "${ARGV1}" STREQUAL "NO_METAL")
        target_link_libraries(runes-${suite}-tests PRIVATE Runes::Metal)
        target_compile_definitions(runes-${suite}-tests PRIVATE RUNES_TEST_METAL=1)
        add_test(NAME runes.${suite}.metal COMMAND runes-${suite}-tests --metal)
        set_tests_properties(runes.${suite}.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
endfunction()
runes_add_dsl_suite(dsl_value)
runes_add_dsl_suite(math)
runes_add_dsl_suite(bit)
runes_add_dsl_suite(precision)
runes_add_dsl_suite(subgroup)
runes_add_dsl_suite(compute_features)
runes_add_dsl_suite(cooperative_matmul)
runes_add_dsl_suite(float_atomic)
if(TARGET Runes::Autodiff)
    runes_add_dsl_suite(autodiff)
    target_link_libraries(runes-autodiff-tests PRIVATE Runes::Autodiff)
    foreach(backend IN ITEMS "" .cpu .vulkan .metal)
        if(TEST runes.autodiff${backend})
            set_tests_properties(runes.autodiff${backend} PROPERTIES TIMEOUT 180)
        endif()
    endforeach()
endif()
set_tests_properties(runes.precision PROPERTIES TIMEOUT 180)
add_executable(runes-ray-ir-tests ray_ir_tests.cpp)
target_link_libraries(runes-ray-ir-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
if(TARGET Runes::CodegenSPIRV)
    target_link_libraries(runes-ray-ir-tests PRIVATE Runes::CodegenSPIRV)
    target_compile_definitions(runes-ray-ir-tests PRIVATE RUNES_TEST_SPIRV=1)
endif()
add_test(NAME runes.ray_ir COMMAND runes-ray-ir-tests)
set_tests_properties(runes.ray_ir PROPERTIES TIMEOUT 30)
if(TARGET Runes::Vulkan AND TARGET Runes::RayTracing)
    add_executable(runes-ray-vulkan-tests ray_vulkan_tests.cpp)
    target_link_libraries(runes-ray-vulkan-tests PRIVATE Runes::Vulkan Runes::RayTracing)
    add_test(NAME runes.ray.vulkan COMMAND runes-ray-vulkan-tests)
    set_tests_properties(runes.ray.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
if(TARGET Runes::Metal AND TARGET Runes::RayTracing)
    add_executable(runes-ray-metal-tests ray_metal_tests.cpp)
    target_link_libraries(runes-ray-metal-tests PRIVATE Runes::Metal Runes::RayTracing)
    add_test(NAME runes.ray.metal COMMAND runes-ray-metal-tests)
    set_tests_properties(runes.ray.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(runes-ray-metal-build-tests ray_metal_build_tests.mm)
    target_link_libraries(runes-ray-metal-build-tests PRIVATE Runes::Metal Runes::RayTracing)
    target_compile_options(runes-ray-metal-build-tests PRIVATE -fobjc-arc)
    add_test(NAME runes.ray.metal.build COMMAND runes-ray-metal-build-tests)
    set_tests_properties(runes.ray.metal.build PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
runes_add_dsl_suite(dsl_control_flow)
runes_add_dsl_suite(nested_barrier)
add_executable(runes-uniformity-tests uniformity_tests.cpp)
target_link_libraries(runes-uniformity-tests PRIVATE Runes::Core)
add_test(NAME runes.uniformity COMMAND runes-uniformity-tests)
set_tests_properties(runes.uniformity PROPERTIES TIMEOUT 30)
runes_add_dsl_suite(callable)
runes_add_dsl_suite(capture)
runes_add_dsl_suite(resource_arguments)
runes_add_dsl_suite(argument_buffer)
runes_add_dsl_suite(example_workloads)
if(TARGET Runes::GraphicsCore)
    foreach(suite IN ITEMS callable capture example_workloads)
        target_link_libraries(runes-${suite}-tests PRIVATE Runes::GraphicsCore)
        target_compile_definitions(runes-${suite}-tests PRIVATE RUNES_TEST_GRAPHICS=1)
    endforeach()
endif()
add_executable(runes-ir-contract-tests ir_contract_tests.cpp)
if(TARGET Runes::CodegenSPIRV)
    add_executable(runes-spirv-immutable-local-tests spirv_immutable_local_tests.cpp)
    target_link_libraries(runes-spirv-immutable-local-tests PRIVATE Runes::Runtime Runes::CodegenSPIRV)
    add_test(NAME runes.spirv_immutable_locals COMMAND runes-spirv-immutable-local-tests)
    set_tests_properties(runes.spirv_immutable_locals PROPERTIES TIMEOUT 60)
    if(TARGET Runes::Vulkan)
        target_link_libraries(runes-spirv-immutable-local-tests PRIVATE Runes::Vulkan)
        target_compile_definitions(runes-spirv-immutable-local-tests PRIVATE RUNES_TEST_VULKAN=1)
        add_test(NAME runes.spirv_immutable_locals.vulkan COMMAND runes-spirv-immutable-local-tests --vulkan)
        set_tests_properties(runes.spirv_immutable_locals.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
endif()
add_executable(runes-ir-pipeline-tests ir_pipeline_tests.cpp)
target_link_libraries(runes-ir-pipeline-tests PRIVATE Runes::Runtime Runes::CodegenMSL)
add_test(NAME runes.ir_pipeline COMMAND runes-ir-pipeline-tests)
set_tests_properties(runes.ir_pipeline PROPERTIES TIMEOUT 60)
if(TARGET Runes::Vulkan)
    target_link_libraries(runes-ir-pipeline-tests PRIVATE Runes::Vulkan Runes::CodegenSPIRV)
    target_compile_definitions(runes-ir-pipeline-tests PRIVATE RUNES_TEST_VULKAN=1)
    add_test(NAME runes.ir_pipeline.vulkan COMMAND runes-ir-pipeline-tests --vulkan)
    set_tests_properties(runes.ir_pipeline.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
target_link_libraries(runes-ir-contract-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.ir_contracts COMMAND runes-ir-contract-tests)
set_tests_properties(runes.ir_contracts PROPERTIES TIMEOUT 30)
if(TARGET Runes::Vulkan)
    target_link_libraries(runes-ir-contract-tests PRIVATE Runes::Vulkan Runes::CodegenSPIRV)
    target_compile_definitions(runes-ir-contract-tests PRIVATE RUNES_TEST_VULKAN=1)
    add_test(NAME runes.ir_contracts.vulkan COMMAND runes-ir-contract-tests --vulkan)
    set_tests_properties(runes.ir_contracts.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endif()
if(TARGET Runes::Metal)
    target_link_libraries(runes-ir-contract-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-ir-contract-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.ir_contracts.metal COMMAND runes-ir-contract-tests --metal)
    set_tests_properties(runes.ir_contracts.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endif()
if(TARGET Runes::GraphicsCore)
    target_link_libraries(runes-ir-contract-tests PRIVATE Runes::GraphicsCore)
    target_compile_definitions(runes-ir-contract-tests PRIVATE RUNES_TEST_GRAPHICS=1)
    add_executable(runes-extension-tests extensions_tests.cpp)
    target_link_libraries(runes-extension-tests PRIVATE Runes::GraphicsCore)
    add_test(NAME runes.extensions COMMAND runes-extension-tests)
endif()
add_test(NAME runes.backend_boundaries
    COMMAND ${CMAKE_COMMAND} -DRUNES_SOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_backend_boundary_tests.cmake)

add_executable(runes-presentation-tests presentation_tests.cpp)
target_link_libraries(runes-presentation-tests PRIVATE Runes::Interpreter)
add_test(NAME runes.presentation COMMAND runes-presentation-tests)
set_tests_properties(runes.presentation PROPERTIES TIMEOUT 30)

add_executable(runes-submission-tests submission_tests.cpp)
target_link_libraries(runes-submission-tests PRIVATE Runes::Interpreter)
add_test(NAME runes.submission COMMAND runes-submission-tests)
set_tests_properties(runes.submission PROPERTIES TIMEOUT 30)
if(TARGET Runes::CPU)
    target_link_libraries(runes-submission-tests PRIVATE Runes::CPU)
    target_compile_definitions(runes-submission-tests PRIVATE RUNES_TEST_CPU=1)
    add_test(NAME runes.submission.cpu COMMAND runes-submission-tests --cpu)
    set_tests_properties(runes.submission.cpu PROPERTIES TIMEOUT 120)
endif()
if(TARGET Runes::Metal)
    target_link_libraries(runes-submission-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-submission-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.submission.metal COMMAND runes-submission-tests --metal)
    set_tests_properties(runes.submission.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endif()

add_executable(runes-runtime-tests runtime_tests.cpp)
target_link_libraries(runes-runtime-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.runtime COMMAND runes-runtime-tests)
set_tests_properties(runes.runtime PROPERTIES TIMEOUT 60)
if(TARGET Runes::CPU)
    foreach(suite IN ITEMS runtime ir-contract)
        target_link_libraries(runes-${suite}-tests PRIVATE Runes::CPU)
        target_compile_definitions(runes-${suite}-tests PRIVATE RUNES_TEST_CPU=1)
        add_test(NAME runes.${suite}.cpu COMMAND runes-${suite}-tests --cpu)
        set_tests_properties(runes.${suite}.cpu PROPERTIES TIMEOUT 120)
    endforeach()
endif()
if(TARGET Runes::Metal)
    target_link_libraries(runes-runtime-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-runtime-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.runtime.metal COMMAND runes-runtime-tests --metal)
    set_tests_properties(runes.runtime.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

add_executable(runes-regression-tests regression_tests.cpp)
target_link_libraries(runes-regression-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.regressions COMMAND runes-regression-tests)
set_tests_properties(runes.regressions PROPERTIES TIMEOUT 30)

if(TARGET Runes::Metal)
    target_link_libraries(runes-regression-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-regression-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.regressions.metal COMMAND runes-regression-tests --metal)
    set_tests_properties(runes.regressions.metal PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TARGET Runes::Graphics)
    target_link_libraries(runes-regression-tests PRIVATE Runes::Graphics)
    target_compile_definitions(runes-regression-tests PRIVATE RUNES_TEST_GRAPHICS=1)
endif()

if(RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    add_executable(runes-dollar-syntax-tests dollar_syntax_tests.cpp)
    target_link_libraries(runes-dollar-syntax-tests PRIVATE
        Runes::Interpreter
        Runes::DollarSyntax)
    add_test(NAME runes.dollar_syntax COMMAND runes-dollar-syntax-tests)
endif()

if(TARGET Runes::Metal)
    add_executable(runes-metal-tests gpu_compute_tests.cpp)
    target_link_libraries(runes-metal-tests PRIVATE
        Runes::Metal Runes::Interpreter)
    target_compile_definitions(runes-metal-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.metal COMMAND runes-metal-tests)
    set_tests_properties(runes.metal PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(runes-metal-compiler-tests metal_compiler_tests.mm)
    target_link_libraries(runes-metal-compiler-tests PRIVATE Runes::Metal)
    target_compile_options(runes-metal-compiler-tests PRIVATE -fobjc-arc)
    set_target_properties(runes-metal-compiler-tests PROPERTIES OBJCXX_STANDARD 23 OBJCXX_STANDARD_REQUIRED ON)
    add_test(NAME runes.compiler.metal COMMAND runes-metal-compiler-tests)
    set_tests_properties(runes.compiler.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

if(TARGET Runes::Vulkan)
    foreach(suite IN ITEMS runtime submission regression)
        target_link_libraries(runes-${suite}-tests PRIVATE Runes::Vulkan)
        target_compile_definitions(runes-${suite}-tests PRIVATE RUNES_TEST_VULKAN=1)
        add_test(NAME runes.${suite}.vulkan COMMAND runes-${suite}-tests --vulkan)
        set_tests_properties(runes.${suite}.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endforeach()
    add_executable(runes-vulkan-compute-tests gpu_compute_tests.cpp)
    target_link_libraries(runes-vulkan-compute-tests PRIVATE Runes::Vulkan Runes::Interpreter)
    target_compile_definitions(runes-vulkan-compute-tests PRIVATE RUNES_TEST_VULKAN=1)
    add_test(NAME runes.compute.vulkan COMMAND runes-vulkan-compute-tests --vulkan)
    set_tests_properties(runes.compute.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(runes-vulkan-tests vulkan_tests.cpp)
    target_link_libraries(runes-vulkan-tests PRIVATE Runes::Vulkan Runes::CodegenSPIRV Runes::Interpreter volk::volk GPUOpen::VulkanMemoryAllocator)
    target_compile_definitions(runes-vulkan-tests PRIVATE RUNES_TEST_VULKAN=1 $<TARGET_PROPERTY:runes_vulkan,COMPILE_DEFINITIONS>)
    target_include_directories(runes-vulkan-tests PRIVATE ${RUNES_X11_INCLUDE_DIRS} ${RUNES_WAYLAND_INCLUDE_DIRS})
    add_test(NAME runes.native.vulkan COMMAND runes-vulkan-tests)
    set_tests_properties(runes.native.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

if(TARGET Runes::Graphics)
    add_executable(runes-graphics-tests graphics_tests.cpp)
    add_executable(runes-graphics-validation-tests graphics_validation_tests.cpp)
    target_link_libraries(runes-graphics-validation-tests PRIVATE Runes::Graphics Runes::Interpreter)
    add_test(NAME runes.graphics_validation COMMAND runes-graphics-validation-tests)
    target_link_libraries(runes-graphics-tests PRIVATE Runes::Graphics Runes::Interpreter)
    if(TARGET Runes::Vulkan)
        target_link_libraries(runes-graphics-tests PRIVATE Runes::Vulkan)
        target_compile_definitions(runes-graphics-tests PRIVATE RUNES_TEST_VULKAN=1)
        add_test(NAME runes.graphics.vulkan COMMAND runes-graphics-tests --vulkan)
        set_tests_properties(runes.graphics.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        add_executable(runes-vulkan-graphics-tests vulkan_graphics_tests.cpp)
        target_link_libraries(runes-vulkan-graphics-tests PRIVATE Runes::Graphics Runes::Vulkan Runes::Interpreter)
        target_compile_definitions(runes-vulkan-graphics-tests PRIVATE RUNES_TEST_VULKAN=1)
        add_test(NAME runes.graphics_state.vulkan COMMAND runes-vulkan-graphics-tests)
        set_tests_properties(runes.graphics_state.vulkan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    add_test(NAME runes.graphics COMMAND runes-graphics-tests)
    set_tests_properties(runes.graphics PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

function(runes_add_compile_fail_test name source expected)
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DCXX_ID=${CMAKE_CXX_COMPILER_ID}
            -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}
            -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
            -DEXPECTED=${expected}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_compile_fail.cmake)
endfunction()

runes_add_compile_fail_test(
    runes.compile_fail.write_only_read
    compile_fail/write_only_read.cpp
    "no matching member function for call to 'read'")
runes_add_compile_fail_test(
    runes.compile_fail.binding_type
    compile_fail/wrong_binding.cpp
    "no matching function for call to object")
runes_add_compile_fail_test(
    runes.compile_fail.invalid_bool_arithmetic
    compile_fail/invalid_bool_arithmetic.cpp
    "Runes arithmetic operators do not accept bool values")
runes_add_compile_fail_test(runes.compile_fail.scalar_logical
    compile_fail/scalar_logical.cpp "deleted")
runes_add_compile_fail_test(runes.compile_fail.expr_rebind
    compile_fail/expr_rebind.cpp "deleted")
runes_add_compile_fail_test(runes.compile_fail.callable_reference_rvalue
    compile_fail/callable_reference_rvalue.cpp "Callable reference arguments require mutable Var lvalues")
runes_add_compile_fail_test(runes.compile_fail.callable_reference_return
    compile_fail/callable_reference_return.cpp "Callable cannot return a device reference")
runes_add_compile_fail_test(runes.compile_fail.callable_const_reference
    compile_fail/callable_const_reference.cpp "Callable references require mutable primitive T& signatures")
foreach(argument IN ITEMS float bool enum signed_dsl)
    runes_add_compile_fail_test(runes.compile_fail.resource_argument_${argument}
        compile_fail/resource_argument_${argument}.cpp "ResourceIndexArgument")
endforeach()
foreach(argument IN ITEMS coordinate sample_uv)
    runes_add_compile_fail_test(runes.compile_fail.resource_argument_${argument}
        compile_fail/resource_argument_${argument}.cpp "ResourceValueArgument")
endforeach()
runes_add_compile_fail_test(
    runes.compile_fail.graphics_missing_resource
    compile_fail/graphics_missing_resource.cpp
    "every graphics resource must be bound exactly once")

add_test(NAME runes.install_consumer
    COMMAND ${CMAKE_COMMAND}
        -DRUNES_SOURCE_DIR=${PROJECT_SOURCE_DIR}
        -DRUNES_BINARY_DIR=${PROJECT_BINARY_DIR}
        -DRUNES_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DRUNES_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
        "-DRUNES_DEPENDENCY_PREFIX_PATH=${CMAKE_PREFIX_PATH}"
        -DRUNES_GENERATOR=${CMAKE_GENERATOR}
        -DRUNES_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DRUNES_CONFIG=$<CONFIG>
        -DRUNES_CTEST=${CMAKE_CTEST_COMMAND}
        -DRUNES_TEST_DOLLAR_SYNTAX=${RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS}
        -DRUNES_TEST_WINDOW=${RUNES_ENABLE_WINDOW}
        -DRUNES_TEST_CPU=${RUNES_ENABLE_CPU}
        -DRUNES_LLVM_DIR=${LLVM_DIR}
        "-DRUNES_MSVC_RUNTIME_LIBRARY=${CMAKE_MSVC_RUNTIME_LIBRARY}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_install_consumer.cmake)

add_test(NAME runes.public_headers
    COMMAND ${CMAKE_COMMAND}
        -DRUNES_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DRUNES_CXX_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}
        -DRUNES_INCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
        -DRUNES_BINARY_DIR=${PROJECT_BINARY_DIR}
        -DRUNES_DOLLAR_SYNTAX_SUPPORTED=${RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_public_header_tests.cmake)

get_property(_runes_tests DIRECTORY PROPERTY TESTS)
foreach(test IN LISTS _runes_tests)
    set_tests_properties(${test} PROPERTIES FAIL_REGULAR_EXPRESSION "Vulkan validation error:")
endforeach()
