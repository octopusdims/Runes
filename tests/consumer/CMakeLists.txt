cmake_minimum_required(VERSION 3.25)
project(RunesConsumer LANGUAGES CXX)

find_package(Runes 0.3 REQUIRED COMPONENTS Core IR DSL Runtime Interpreter Debug DollarSyntax
    OPTIONAL_COMPONENTS CodegenMSL Metal Vulkan Graphics CodegenSPIRV RayTracing Autodiff Algorithms MetalInterop VulkanInterop)

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/RunesTests.cmake")
enable_testing()
if(TARGET Runes::Algorithms)
    add_executable(runes-algorithms-consumer algorithms.cpp)
    target_link_libraries(runes-algorithms-consumer PRIVATE Runes::Algorithms Runes::Interpreter)
    runes_add_test(NAME external.algorithms_consumer LABEL host COMMAND runes-algorithms-consumer)
endif()
if(RUNES_TEST_CPU)
    find_package(Runes 0.3 REQUIRED COMPONENTS CPU)
    add_executable(runes-cpu-consumer cpu.cpp)
    target_link_libraries(runes-cpu-consumer PRIVATE Runes::CPU)
    runes_add_test(NAME external.cpu_consumer LABEL host COMMAND runes-cpu-consumer)
endif()
option(RUNES_TEST_DOLLAR_SYNTAX "Test the optional dollar syntax consumer" ON)
if(RUNES_TEST_DOLLAR_SYNTAX)
    add_executable(runes-consumer main.cpp)
    target_link_libraries(runes-consumer PRIVATE
        Runes::Interpreter
        Runes::DollarSyntax)
    runes_add_test(NAME external.consumer LABEL host COMMAND runes-consumer)
endif()

add_executable(runes-portable-consumer portable.cpp)
target_link_libraries(runes-portable-consumer PRIVATE Runes::Interpreter)
runes_add_test(NAME external.portable_consumer LABEL host COMMAND runes-portable-consumer)

add_executable(runes-debug-consumer ../../examples/gpu-printing/main.cpp)
target_link_libraries(runes-debug-consumer PRIVATE Runes::Interpreter Runes::Debug)
runes_add_test(NAME external.debug_consumer LABEL host COMMAND runes-debug-consumer
    "${CMAKE_CURRENT_BINARY_DIR}/debug-output")

if(TARGET Runes::Autodiff)
    add_executable(runes-autodiff-consumer autodiff.cpp)
    target_link_libraries(runes-autodiff-consumer PRIVATE Runes::Autodiff Runes::Interpreter)
    runes_add_test(NAME external.autodiff_consumer LABEL host COMMAND runes-autodiff-consumer)
endif()
foreach(backend IN ITEMS Metal Vulkan)
    if(TARGET Runes::${backend}Interop)
        string(TOLOWER "${backend}" lower)
        string(TOUPPER "${backend}" upper)
        add_executable(runes-${lower}-interop-consumer native_interop.cpp)
        target_link_libraries(runes-${lower}-interop-consumer PRIVATE Runes::${backend}Interop)
        target_compile_definitions(runes-${lower}-interop-consumer PRIVATE RUNES_CONSUMER_${upper}=1)
        runes_add_test(NAME external.${lower}_interop_consumer LABEL gpu COMMAND runes-${lower}-interop-consumer)
        set_tests_properties(external.${lower}_interop_consumer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
endforeach()

if(TARGET Runes::RayTracing)
    add_executable(runes-raytracing-consumer raytracing.cpp)
    target_link_libraries(runes-raytracing-consumer PRIVATE Runes::RayTracing Runes::Interpreter)
    runes_add_test(NAME external.raytracing_consumer LABEL host COMMAND runes-raytracing-consumer)
endif()

if(TARGET Runes::Vulkan)
    add_executable(runes-vulkan-only-consumer vulkan.cpp)
    target_link_libraries(runes-vulkan-only-consumer PRIVATE Runes::Vulkan)
    runes_add_test(NAME external.vulkan_only_consumer LABEL gpu COMMAND runes-vulkan-only-consumer)
    set_tests_properties(external.vulkan_only_consumer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
if(TARGET Runes::CodegenSPIRV)
    add_executable(runes-spirv-only-consumer spirv.cpp)
    target_link_libraries(runes-spirv-only-consumer PRIVATE Runes::CodegenSPIRV Runes::DSL Runes::ASTToIR)
    runes_add_test(NAME external.spirv_only_consumer LABEL host COMMAND runes-spirv-only-consumer)
endif()

if(TARGET Runes::Metal)
    add_executable(runes-metal-only-consumer metal.cpp)
    target_link_libraries(runes-metal-only-consumer PRIVATE Runes::Metal)
    runes_add_test(NAME external.metal_only_consumer LABEL gpu COMMAND runes-metal-only-consumer)
    set_tests_properties(external.metal_only_consumer PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

if(TARGET Runes::Graphics)
    add_executable(runes-graphics-consumer graphics.cpp)
    target_link_libraries(runes-graphics-consumer PRIVATE Runes::Graphics)
    if(TARGET Runes::Metal)
        target_link_libraries(runes-graphics-consumer PRIVATE Runes::Metal)
        target_compile_definitions(runes-graphics-consumer PRIVATE RUNES_CONSUMER_METAL=1)
    elseif(TARGET Runes::Vulkan)
        target_link_libraries(runes-graphics-consumer PRIVATE Runes::Vulkan)
        target_compile_definitions(runes-graphics-consumer PRIVATE RUNES_CONSUMER_VULKAN=1)
    endif()
    runes_add_test(NAME external.graphics_consumer LABEL gpu COMMAND runes-graphics-consumer)
    set_tests_properties(external.graphics_consumer PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(runes-module-consumer modules.cpp)
target_link_libraries(runes-module-consumer PRIVATE Runes::Interpreter)
runes_add_test(NAME external.module_consumer LABEL host COMMAND runes-module-consumer)
add_executable(runes-module-core-consumer modules_core.cpp)
target_link_libraries(runes-module-core-consumer PRIVATE Runes::DSL)
runes_add_test(NAME external.module_core_consumer LABEL host COMMAND runes-module-core-consumer)

# Compile each umbrella independently against the installed include tree.
add_library(runes-module-umbrellas OBJECT
    module_umbrella_compute.cpp
    module_umbrella_buffer.cpp
    module_umbrella_texture.cpp
    module_umbrella_presentation.cpp
    module_umbrella_math.cpp
    module_umbrella_raytracing.cpp)
target_link_libraries(runes-module-umbrellas PRIVATE Runes::DSL)
