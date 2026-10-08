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
option(RUNES_ENABLE_WINDOW "Build the optional portable window component" OFF)
option(RUNES_ENABLE_METAL "Build the Metal backend" ${APPLE})
option(RUNES_ENABLE_CPU "Build the LLVM 22 CPU backend" OFF)
option(RUNES_ENABLE_AUTODIFF "Build optional pure Callable automatic differentiation" OFF)
option(RUNES_ENABLE_NATIVE_INTEROP "Build optional same-device native buffer interoperability" OFF)
option(RUNES_ENABLE_GRAPHICS "Build the optional graphics layer" ON)
option(RUNES_ENABLE_RAYTRACING "Build the optional hardware ray tracing layer" ON)
option(RUNES_ENABLE_VULKAN "Build the Vulkan 1.3 backend and native SPIR-V generator" OFF)
option(RUNES_FETCH_DEPENDENCIES "Download pinned missing optional dependencies" OFF)

add_library(runes_core
    src/ir/ir.cpp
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
target_include_directories(runes_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(runes_core PROPERTIES
    OUTPUT_NAME runes-core
    EXPORT_NAME Core)

add_library(runes_runtime
    src/runtime/command.cpp src/runtime/device.cpp
    src/runtime/completion.cpp src/runtime/swapchain.cpp src/runtime/resource.cpp
    src/runtime/compiler.cpp src/runtime/compute_features.cpp src/runtime/cooperative_matmul.cpp)
add_library(Runes::Runtime ALIAS runes_runtime)
target_link_libraries(runes_runtime PUBLIC Runes::Core Threads::Threads)
set_target_properties(runes_runtime PROPERTIES OUTPUT_NAME runes-runtime EXPORT_NAME Runtime)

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

set(_runes_install_targets runes_core runes_runtime runes_codegen_msl runes_interpreter runes_dollar_syntax)
if(RUNES_ENABLE_AUTODIFF)
    add_library(runes_autodiff src/autodiff/normalize.cpp src/autodiff/transform.cpp)
    add_library(Runes::Autodiff ALIAS runes_autodiff)
    target_link_libraries(runes_autodiff PUBLIC Runes::Core)
    set_target_properties(runes_autodiff PROPERTIES OUTPUT_NAME runes-autodiff EXPORT_NAME Autodiff)
    list(APPEND _runes_install_targets runes_autodiff)
endif()
if(RUNES_ENABLE_NATIVE_INTEROP)
    add_library(runes_native_interop src/interop/common.cpp)
    add_library(Runes::NativeInterop ALIAS runes_native_interop)
    target_link_libraries(runes_native_interop PUBLIC Runes::Runtime)
    set_target_properties(runes_native_interop PROPERTIES OUTPUT_NAME runes-native-interop EXPORT_NAME NativeInterop)
    list(APPEND _runes_install_targets runes_native_interop)
endif()

if(RUNES_ENABLE_CPU)
    # LLVM's package may export its own CRT selection into the caller scope.
    if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
        set(_runes_had_crt TRUE)
        set(_runes_saved_crt "${CMAKE_MSVC_RUNTIME_LIBRARY}")
    else()
        set(_runes_had_crt FALSE)
    endif()
    find_package(LLVM REQUIRED CONFIG)
    if(_runes_had_crt)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "${_runes_saved_crt}")
    else()
        unset(CMAKE_MSVC_RUNTIME_LIBRARY)
    endif()
    if(NOT LLVM_VERSION_MAJOR EQUAL 22)
        message(FATAL_ERROR "Runes CPU currently requires LLVM 22.x")
    endif()
    include(cmake/RunesLLVM.cmake)
    runes_relocate_llvm_dia()
    add_library(runes_cpu src/backends/cpu/compiler.cpp src/backends/cpu/lowering.cpp src/backends/cpu/runtime.cpp)
    add_library(Runes::CPU ALIAS runes_cpu)
    target_link_libraries(runes_cpu PUBLIC Runes::Runtime)
    target_include_directories(runes_cpu SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
    separate_arguments(_runes_llvm_definitions NATIVE_COMMAND "${LLVM_DEFINITIONS}")
    target_compile_options(runes_cpu PRIVATE ${_runes_llvm_definitions})
    llvm_map_components_to_libnames(_runes_llvm_libraries Core OrcJIT ExecutionEngine
        RuntimeDyld native nativecodegen Support Passes Analysis TransformUtils)
    target_link_libraries(runes_cpu PRIVATE ${_runes_llvm_libraries})
    if(NOT LLVM_ENABLE_RTTI)
        if(MSVC)
            set_source_files_properties(src/backends/cpu/compiler.cpp src/backends/cpu/lowering.cpp PROPERTIES COMPILE_OPTIONS /GR-)
        else()
            set_source_files_properties(src/backends/cpu/compiler.cpp src/backends/cpu/lowering.cpp PROPERTIES COMPILE_OPTIONS -fno-rtti)
        endif()
    endif()
    set_target_properties(runes_cpu PROPERTIES OUTPUT_NAME runes-cpu EXPORT_NAME CPU)
    list(APPEND _runes_install_targets runes_cpu)
endif()

if(RUNES_ENABLE_WINDOW)
    include(cmake/RunesGLFW.cmake)
    add_library(runes_window src/window/window.cpp src/window/software.cpp)
    add_library(Runes::Window ALIAS runes_window)
    target_link_libraries(runes_window PUBLIC Runes::Core PRIVATE glfw Threads::Threads)
    if(WIN32)
        target_link_libraries(runes_window PRIVATE gdi32)
    elseif(UNIX AND NOT APPLE)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(RUNES_WINDOW_X11 REQUIRED IMPORTED_TARGET x11)
        pkg_check_modules(RUNES_WINDOW_WAYLAND REQUIRED IMPORTED_TARGET wayland-client)
        target_link_libraries(runes_window PRIVATE PkgConfig::RUNES_WINDOW_X11 PkgConfig::RUNES_WINDOW_WAYLAND)
    endif()
    set_target_properties(runes_window PROPERTIES OUTPUT_NAME runes-window EXPORT_NAME Window)
    if(APPLE)
        enable_language(OBJCXX)
        target_sources(runes_window PRIVATE src/window/cocoa_surface.mm)
        target_compile_options(runes_window PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(runes_window PRIVATE "-framework AppKit")
        set_target_properties(runes_window PROPERTIES OBJCXX_STANDARD 23 OBJCXX_STANDARD_REQUIRED ON)
    endif()
    list(APPEND _runes_install_targets runes_window)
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
    list(APPEND _runes_install_targets runes_codegen_spirv runes_vulkan)
    if(RUNES_ENABLE_NATIVE_INTEROP)
        target_sources(runes_vulkan PRIVATE src/backends/vulkan/vulkan_interop.cpp)
        target_compile_definitions(runes_vulkan PRIVATE RUNES_ENABLE_NATIVE_INTEROP=1)
        target_link_libraries(runes_vulkan PRIVATE Runes::NativeInterop)
        add_library(runes_vulkan_interop INTERFACE)
        add_library(Runes::VulkanInterop ALIAS runes_vulkan_interop)
        target_link_libraries(runes_vulkan_interop INTERFACE Runes::Vulkan Runes::NativeInterop Vulkan::Headers)
        set_target_properties(runes_vulkan_interop PROPERTIES EXPORT_NAME VulkanInterop)
        list(APPEND _runes_install_targets runes_vulkan_interop)
    endif()
endif()

if(RUNES_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "RUNES_ENABLE_METAL requires Apple platforms")
    endif()
    enable_language(OBJCXX)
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
    list(APPEND _runes_install_targets runes_metal)
    if(RUNES_ENABLE_NATIVE_INTEROP)
        target_sources(runes_metal PRIVATE src/backends/metal/metal_interop.mm)
        target_compile_definitions(runes_metal PRIVATE RUNES_ENABLE_NATIVE_INTEROP=1)
        target_link_libraries(runes_metal PRIVATE Runes::NativeInterop)
        add_library(runes_metal_interop INTERFACE)
        add_library(Runes::MetalInterop ALIAS runes_metal_interop)
        target_link_libraries(runes_metal_interop INTERFACE Runes::Metal Runes::NativeInterop)
        set_target_properties(runes_metal_interop PROPERTIES EXPORT_NAME MetalInterop)
        list(APPEND _runes_install_targets runes_metal_interop)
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
    list(APPEND _runes_install_targets runes_graphics_core runes_graphics)
endif()

if(RUNES_ENABLE_RAYTRACING)
    add_library(runes_raytracing src/raytracing/device.cpp)
    add_library(Runes::RayTracing ALIAS runes_raytracing)
    target_link_libraries(runes_raytracing PUBLIC Runes::Runtime)
    set_target_properties(runes_raytracing PROPERTIES OUTPUT_NAME runes-raytracing EXPORT_NAME RayTracing)
    if(RUNES_ENABLE_CPU)
        target_sources(runes_cpu PRIVATE src/backends/cpu/raytracing.cpp)
        target_link_libraries(runes_cpu PRIVATE Runes::RayTracing)
        target_compile_definitions(runes_cpu PRIVATE RUNES_BACKEND_RAYTRACING=1)
    endif()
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
    list(APPEND _runes_install_targets runes_raytracing)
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
    docs/autodiff.md
    docs/native-interop.md
    docs/runtime.md
    docs/graphics.md
    docs/architecture.md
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
