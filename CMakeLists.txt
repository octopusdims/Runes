cmake_minimum_required(VERSION 3.25)

project(Runes VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXSourceCompiles)
find_package(Threads REQUIRED)

option(RUNES_BUILD_TESTS "Build Runes tests" ON)
option(RUNES_BUILD_EXAMPLES "Build Runes examples" ON)
option(RUNES_BUILD_BENCHMARKS "Build Runes microbenchmarks" OFF)
option(RUNES_BUILD_WINDOW_EXAMPLE "Build the real-time fractal and CAMetalLayer examples" OFF)
option(RUNES_ENABLE_METAL "Build the Metal backend" ${APPLE})
option(RUNES_ENABLE_GRAPHICS "Build the optional graphics layer" ON)

add_library(runes_core
    src/ir.cpp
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
    src/runtime/completion.cpp src/runtime/swapchain.cpp)
add_library(Runes::Runtime ALIAS runes_runtime)
target_link_libraries(runes_runtime PUBLIC Runes::Core Threads::Threads)
set_target_properties(runes_runtime PROPERTIES OUTPUT_NAME runes-runtime EXPORT_NAME Runtime)

add_library(runes_codegen_msl src/codegen/msl.cpp)
add_library(Runes::CodegenMSL ALIAS runes_codegen_msl)
target_link_libraries(runes_codegen_msl PUBLIC Runes::Core)
set_target_properties(runes_codegen_msl PROPERTIES OUTPUT_NAME runes-codegen-msl EXPORT_NAME CodegenMSL)

add_library(runes_interpreter src/backends/interpreter.cpp)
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
if(NOT RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    message(STATUS
        "Compiler rejects '$' identifiers; Runes::Core remains available, "
        "but <runes/dsl/sugar.hpp> will issue a targeted diagnostic")
endif()
set_target_properties(runes_dollar_syntax PROPERTIES EXPORT_NAME DollarSyntax)

set(_runes_install_targets runes_core runes_runtime runes_codegen_msl runes_interpreter runes_dollar_syntax)

if(RUNES_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "RUNES_ENABLE_METAL requires Apple platforms")
    endif()
    enable_language(OBJCXX)
    add_library(runes_metal
        src/backends/metal/metal_device.mm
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
endif()

if(RUNES_ENABLE_GRAPHICS)
    add_library(runes_graphics src/graphics/raster.cpp)
    add_library(Runes::Graphics ALIAS runes_graphics)
    target_link_libraries(runes_graphics PUBLIC Runes::Runtime PRIVATE Runes::CodegenMSL)
    if(RUNES_ENABLE_METAL)
        enable_language(OBJCXX)
        target_sources(runes_graphics PRIVATE src/graphics/metal.mm)
        target_link_libraries(runes_graphics PRIVATE
            Runes::Metal
            "-framework Foundation" "-framework Metal")
        target_compile_definitions(runes_graphics PRIVATE RUNES_GRAPHICS_METAL=1)
        target_compile_options(runes_graphics PRIVATE
            $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    endif()
    target_compile_features(runes_graphics PUBLIC cxx_std_23)
    set_target_properties(runes_graphics PROPERTIES
        OUTPUT_NAME runes-graphics
        EXPORT_NAME Graphics)
    list(APPEND _runes_install_targets runes_graphics)
endif()

if(RUNES_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(RUNES_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(RUNES_BUILD_BENCHMARKS)
    add_executable(runes-hash-benchmark benchmarks/stable_hash.cpp)
    target_link_libraries(runes-hash-benchmark PRIVATE Runes::Core)
endif()

install(TARGETS ${_runes_install_targets}
    EXPORT RunesTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE README.md
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes)
install(FILES
    docs/README.md
    docs/build.md
    docs/api.md
    docs/dsl.md
    docs/runtime.md
    docs/graphics.md
    docs/architecture.md
    docs/backends.md
    docs/examples.md
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes/docs)
install(EXPORT RunesTargets
    FILE RunesTargets.cmake
    NAMESPACE Runes::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)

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
