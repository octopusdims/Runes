cmake_minimum_required(VERSION 3.25)

project(Runes VERSION 0.1.1 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXSourceCompiles)
find_package(Threads REQUIRED)

option(RUNES_BUILD_TESTS "Build Runes tests" ON)
option(RUNES_BUILD_EXAMPLES "Build Runes examples" ON)
option(RUNES_BUILD_BENCHMARKS "Build Runes microbenchmarks" OFF)
option(RUNES_BUILD_WINDOW_EXAMPLE "Build real-time fractal and native window examples" OFF)
option(RUNES_ENABLE_GUI "Build the optional portable window component" OFF)
option(RUNES_ENABLE_METAL "Build the Metal backend" ${APPLE})
option(RUNES_ENABLE_CPU "Build the LLVM 22 CPU backend" OFF)
option(RUNES_ENABLE_AUTODIFF "Build optional pure Callable automatic differentiation" OFF)
option(RUNES_ENABLE_ALGORITHMS "Build explicit batch algorithms" OFF)
option(RUNES_ENABLE_NATIVE_INTEROP "Build optional same-device native buffer interoperability" OFF)
option(RUNES_ENABLE_GRAPHICS "Build the optional graphics layer" ON)
option(RUNES_ENABLE_RAYTRACING "Build the optional hardware ray tracing layer" ON)
option(RUNES_ENABLE_VULKAN "Build the Vulkan 1.3 backend and native SPIR-V generator" OFF)
option(RUNES_FETCH_DEPENDENCIES "Download pinned missing optional dependencies" ON)

if(MSVC AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL" CACHE STRING "MSVC runtime for Runes and source dependencies")
endif()

# Enable at the common parent before GUI and Metal subdirectories use it.
if(APPLE AND (RUNES_ENABLE_GUI OR RUNES_ENABLE_METAL))
    enable_language(OBJC OBJCXX)
endif()

function(runes_register_component)
    set_property(GLOBAL APPEND PROPERTY RUNES_INSTALL_TARGETS ${ARGV})
endfunction()

add_library(runes_core
    src/ir/ir.cpp
    src/ir/type.cpp
    src/ir/aggregate.cpp
    src/ir/validation.cpp
    src/ir/validation_resources.cpp src/ir/validation_types.cpp
    src/ir/validation_control_flow.cpp src/ir/validation_uniformity.cpp
    src/ir/recorded_function.cpp
    src/ir/pipeline.cpp
    src/ir/tile.cpp
    src/ir/tile_native.cpp
    src/dsl/builder.cpp)
add_library(Runes::Core ALIAS runes_core)
target_compile_features(runes_core PUBLIC cxx_std_23)
if(MSVC)
    target_compile_options(runes_core PUBLIC /Zc:preprocessor)
endif()
target_include_directories(runes_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(runes_core PROPERTIES
    OUTPUT_NAME runes-core
    EXPORT_NAME Core)

add_subdirectory(src/runtime)
if(RUNES_ENABLE_ALGORITHMS)
    add_library(runes_algorithms INTERFACE)
    add_library(Runes::Algorithms ALIAS runes_algorithms)
    target_link_libraries(runes_algorithms INTERFACE Runes::Runtime)
    set_target_properties(runes_algorithms PROPERTIES EXPORT_NAME Algorithms)
    runes_register_component(runes_algorithms)
endif()

add_library(runes_codegen_msl src/codegen/msl.cpp src/codegen/msl_expression.cpp)
add_library(Runes::CodegenMSL ALIAS runes_codegen_msl)
target_link_libraries(runes_codegen_msl PUBLIC Runes::Core)
set_target_properties(runes_codegen_msl PROPERTIES OUTPUT_NAME runes-codegen-msl EXPORT_NAME CodegenMSL)

add_library(runes_interpreter
    src/execution/control_flow.cpp
    src/execution/dispatch.cpp
    src/execution/evaluation.cpp
    src/execution/value.cpp
    src/backends/interpreter/command.cpp
    src/backends/interpreter/device.cpp
    src/backends/interpreter/resource.cpp
    src/backends/interpreter/stream.cpp)
add_library(Runes::Interpreter ALIAS runes_interpreter)
target_link_libraries(runes_interpreter PUBLIC Runes::Runtime)
target_compile_features(runes_interpreter PUBLIC cxx_std_23)
set_target_properties(runes_interpreter PROPERTIES
    OUTPUT_NAME runes-interpreter
    EXPORT_NAME Interpreter)

add_library(runes_dollar_syntax INTERFACE)
add_library(Runes::DollarSyntax ALIAS runes_dollar_syntax)
target_link_libraries(runes_dollar_syntax INTERFACE Runes::Core)
check_cxx_source_compiles([=[
int main() {
    int $runes_value = 0;
    return $runes_value;
}
]=] RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
target_compile_definitions(runes_dollar_syntax INTERFACE
    RUNES_ENABLE_DOLLAR_SYNTAX=1
    RUNES_DOLLAR_SYNTAX_SUPPORTED=$<BOOL:${RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS}>)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(runes_dollar_syntax INTERFACE -Wno-dollar-in-identifier-extension)
endif()
if(MSVC)
    target_compile_options(runes_dollar_syntax INTERFACE /Zc:preprocessor)
endif()
if(NOT RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    message(STATUS
        "Compiler rejects '$' identifiers; Runes::Core remains available, "
        "but <runes/dsl/sugar.hpp> will issue a targeted diagnostic")
endif()
set_target_properties(runes_dollar_syntax PROPERTIES EXPORT_NAME DollarSyntax)

runes_register_component(runes_core runes_codegen_msl runes_interpreter runes_dollar_syntax)
if(RUNES_ENABLE_AUTODIFF)
    add_library(runes_autodiff src/autodiff/normalize.cpp src/autodiff/transform.cpp)
    add_library(Runes::Autodiff ALIAS runes_autodiff)
    target_link_libraries(runes_autodiff PUBLIC Runes::Core)
    set_target_properties(runes_autodiff PROPERTIES OUTPUT_NAME runes-autodiff EXPORT_NAME Autodiff)
    runes_register_component(runes_autodiff)
endif()
if(RUNES_ENABLE_NATIVE_INTEROP)
    add_library(runes_native_interop src/interop/common.cpp)
    add_library(Runes::NativeInterop ALIAS runes_native_interop)
    target_link_libraries(runes_native_interop PUBLIC Runes::Runtime)
    set_target_properties(runes_native_interop PROPERTIES OUTPUT_NAME runes-native-interop EXPORT_NAME NativeInterop)
    runes_register_component(runes_native_interop)
endif()

if(RUNES_ENABLE_CPU)
    add_subdirectory(src/backends/cpu)
endif()

if(RUNES_ENABLE_GUI)
    add_subdirectory(src/gui)
endif()

if(RUNES_ENABLE_VULKAN)
    include(cmake/RunesVulkanDependencies.cmake)
    add_library(runes_codegen_spirv src/codegen/spirv.cpp
        src/codegen/spirv_types.cpp src/codegen/spirv_expression.cpp
        src/codegen/spirv_control_flow.cpp src/codegen/spirv_resources.cpp src/codegen/spirv_module.cpp)
    add_library(Runes::CodegenSPIRV ALIAS runes_codegen_spirv)
    target_link_libraries(runes_codegen_spirv PUBLIC Runes::Core PRIVATE SPIRV-Tools-static)
    set_target_properties(runes_codegen_spirv PROPERTIES OUTPUT_NAME runes-codegen-spirv EXPORT_NAME CodegenSPIRV)
    add_library(runes_vulkan
        src/backends/vulkan/vulkan_device.cpp
        src/backends/vulkan/vulkan_cooperative_matmul.cpp
        src/backends/vulkan/vulkan_resource.cpp
        src/backends/vulkan/vulkan_resource_state.cpp
        src/backends/vulkan/vulkan_compiler.cpp
        src/backends/vulkan/vulkan_command_encoder.cpp
        src/backends/vulkan/vulkan_stream.cpp
        src/backends/vulkan/vulkan_swapchain.cpp)
    add_library(Runes::Vulkan ALIAS runes_vulkan)
    target_link_libraries(runes_vulkan PUBLIC Runes::Runtime PRIVATE Runes::CodegenSPIRV SPIRV-Tools-static volk::volk GPUOpen::VulkanMemoryAllocator)
    target_compile_definitions(runes_vulkan PRIVATE VK_NO_PROTOTYPES NOMINMAX)
    if(WIN32)
        target_compile_definitions(runes_vulkan PRIVATE VK_USE_PLATFORM_WIN32_KHR)
    elseif(UNIX AND NOT APPLE)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(RUNES_X11 REQUIRED x11)
        pkg_check_modules(RUNES_WAYLAND REQUIRED wayland-client)
        target_include_directories(runes_vulkan PRIVATE ${RUNES_X11_INCLUDE_DIRS} ${RUNES_WAYLAND_INCLUDE_DIRS})
        target_compile_definitions(runes_vulkan PRIVATE VK_USE_PLATFORM_XLIB_KHR VK_USE_PLATFORM_WAYLAND_KHR)
    else()
        message(FATAL_ERROR "Runes Vulkan currently supports Windows and Linux")
    endif()
    set_target_properties(runes_vulkan PROPERTIES OUTPUT_NAME runes-vulkan EXPORT_NAME Vulkan)
    runes_register_component(runes_codegen_spirv runes_vulkan)
    if(RUNES_ENABLE_NATIVE_INTEROP)
        target_sources(runes_vulkan PRIVATE src/backends/vulkan/vulkan_interop.cpp)
        target_compile_definitions(runes_vulkan PRIVATE RUNES_ENABLE_NATIVE_INTEROP=1)
        target_link_libraries(runes_vulkan PRIVATE Runes::NativeInterop)
        add_library(runes_vulkan_interop INTERFACE)
        add_library(Runes::VulkanInterop ALIAS runes_vulkan_interop)
        target_link_libraries(runes_vulkan_interop INTERFACE Runes::Vulkan Runes::NativeInterop Vulkan::Headers)
        set_target_properties(runes_vulkan_interop PROPERTIES EXPORT_NAME VulkanInterop)
        runes_register_component(runes_vulkan_interop)
    endif()
endif()

if(RUNES_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "RUNES_ENABLE_METAL requires Apple platforms")
    endif()
    add_library(runes_metal
        src/backends/metal/metal_device.mm
        src/backends/metal/metal_cooperative_matmul.mm
        src/backends/metal/metal_resource.mm
        src/backends/metal/metal_compiler.mm
        src/backends/metal/metal_command_encoder.mm
        src/backends/metal/metal_stream.mm
        src/backends/metal/metal_swapchain.mm)
    add_library(Runes::Metal ALIAS runes_metal)
    target_link_libraries(runes_metal
        PUBLIC Runes::Runtime
        PRIVATE Runes::CodegenMSL "-framework Foundation" "-framework Metal"
            "-framework AppKit" "-framework QuartzCore")
    target_compile_features(runes_metal PUBLIC cxx_std_23)
    target_compile_options(runes_metal PRIVATE -fobjc-arc)
    set_target_properties(runes_metal PROPERTIES
        OUTPUT_NAME runes-metal
        EXPORT_NAME Metal)
    runes_register_component(runes_metal)
    if(RUNES_ENABLE_NATIVE_INTEROP)
        target_sources(runes_metal PRIVATE src/backends/metal/metal_interop.mm)
        target_compile_definitions(runes_metal PRIVATE RUNES_ENABLE_NATIVE_INTEROP=1)
        target_link_libraries(runes_metal PRIVATE Runes::NativeInterop)
        add_library(runes_metal_interop INTERFACE)
        add_library(Runes::MetalInterop ALIAS runes_metal_interop)
        target_link_libraries(runes_metal_interop INTERFACE Runes::Metal Runes::NativeInterop)
        set_target_properties(runes_metal_interop PROPERTIES EXPORT_NAME MetalInterop)
        runes_register_component(runes_metal_interop)
    endif()
endif()

if(RUNES_ENABLE_GRAPHICS)
    # Portable contracts and recording have no dependency on a native backend.
    add_library(runes_graphics_core src/graphics/raster.cpp src/graphics/raster_msl.cpp)
    add_library(Runes::GraphicsCore ALIAS runes_graphics_core)
    target_link_libraries(runes_graphics_core PUBLIC Runes::Runtime PRIVATE Runes::CodegenMSL)
    set_target_properties(runes_graphics_core PROPERTIES OUTPUT_NAME runes-graphics-core EXPORT_NAME GraphicsCore)

    # The compatibility facade only supplies default-device selection.
    add_library(runes_graphics src/graphics/device.cpp)
    add_library(Runes::Graphics ALIAS runes_graphics)
    target_link_libraries(runes_graphics PUBLIC Runes::GraphicsCore)
    set_target_properties(runes_graphics PROPERTIES OUTPUT_NAME runes-graphics EXPORT_NAME Graphics)
    if(RUNES_ENABLE_VULKAN)
        target_sources(runes_vulkan PRIVATE src/backends/vulkan/vulkan_graphics.cpp)
        target_link_libraries(runes_vulkan PRIVATE Runes::GraphicsCore)
        target_compile_definitions(runes_vulkan PRIVATE RUNES_BACKEND_GRAPHICS=1)
        target_link_libraries(runes_graphics PRIVATE Runes::Vulkan)
        target_compile_definitions(runes_graphics PRIVATE RUNES_GRAPHICS_VULKAN=1)
    endif()
    if(RUNES_ENABLE_METAL)
        target_sources(runes_metal PRIVATE src/backends/metal/metal_graphics.mm)
        target_link_libraries(runes_metal PRIVATE Runes::GraphicsCore)
        target_compile_definitions(runes_metal PRIVATE RUNES_BACKEND_GRAPHICS=1)
        target_link_libraries(runes_graphics PRIVATE Runes::Metal)
        target_compile_definitions(runes_graphics PRIVATE RUNES_GRAPHICS_METAL=1)
    endif()
    runes_register_component(runes_graphics_core runes_graphics)
endif()

if(RUNES_ENABLE_RAYTRACING)
    add_library(runes_raytracing src/raytracing/device.cpp)
    add_library(Runes::RayTracing ALIAS runes_raytracing)
    target_link_libraries(runes_raytracing PUBLIC Runes::Runtime)
    set_target_properties(runes_raytracing PROPERTIES OUTPUT_NAME runes-raytracing EXPORT_NAME RayTracing)
    if(RUNES_ENABLE_VULKAN)
        target_sources(runes_vulkan PRIVATE
            src/backends/vulkan/raytracing/mesh.cpp
            src/backends/vulkan/raytracing/accel.cpp
            src/backends/vulkan/raytracing/build.cpp
            src/backends/vulkan/raytracing/device.cpp)
        target_link_libraries(runes_vulkan PRIVATE Runes::RayTracing)
        target_compile_definitions(runes_vulkan PRIVATE RUNES_BACKEND_RAYTRACING=1)
    endif()
    if(RUNES_ENABLE_METAL)
        target_sources(runes_metal PRIVATE
            src/backends/metal/raytracing/mesh.mm
            src/backends/metal/raytracing/accel.mm
            src/backends/metal/raytracing/build.mm
            src/backends/metal/raytracing/device.mm)
        target_link_libraries(runes_metal PRIVATE Runes::RayTracing)
        target_compile_definitions(runes_metal PRIVATE RUNES_BACKEND_RAYTRACING=1)
    endif()
    runes_register_component(runes_raytracing)
endif()

if(RUNES_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(RUNES_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(RUNES_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

get_property(_runes_install_targets GLOBAL PROPERTY RUNES_INSTALL_TARGETS)
set(RUNES_AVAILABLE_COMPONENTS)
foreach(_runes_target IN LISTS _runes_install_targets)
    get_target_property(_runes_component ${_runes_target} EXPORT_NAME)
    list(APPEND RUNES_AVAILABLE_COMPONENTS ${_runes_component})
    install(TARGETS ${_runes_target}
        EXPORT Runes${_runes_component}Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(EXPORT Runes${_runes_component}Targets
        FILE Runes${_runes_component}Targets.cmake
        NAMESPACE Runes::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
endforeach()
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES cmake/RunesLLVM.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
install(FILES LICENSE README.md
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes)
install(DIRECTORY third_party/licenses/ DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes/licenses)
install(FILES
    docs/README.md
    docs/build.md
    docs/api.md
    docs/dsl.md
    docs/structs.md
    docs/autodiff.md
    docs/algorithms.md
    docs/native-interop.md
    docs/runtime.md
    docs/graphics.md
    docs/architecture.md
    docs/optimization.md
    docs/backends.md
    docs/precision.md
    docs/subgroups.md
    docs/compute.md
    docs/examples.md
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes/docs)

configure_package_config_file(
    cmake/RunesConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)

if(PROJECT_IS_TOP_LEVEL)
    message(STATUS "Runes: Vulkan=${RUNES_ENABLE_VULKAN}, Metal=${RUNES_ENABLE_METAL}, CPU=${RUNES_ENABLE_CPU}, GUI=${RUNES_ENABLE_GUI}")
    message(STATUS "Runes: tests=${RUNES_BUILD_TESTS}, examples=${RUNES_BUILD_EXAMPLES}, fetch=${RUNES_FETCH_DEPENDENCIES}")
    if(MSVC)
        message(STATUS "Runes runtime: ${CMAKE_MSVC_RUNTIME_LIBRARY}")
    endif()
    message(STATUS "Build: cmake --build ${PROJECT_BINARY_DIR} --config Release --parallel 4")
endif()
