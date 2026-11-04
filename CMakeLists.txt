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

# Optional dependency targets are also consumed by sibling tests and examples.
set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL TRUE)
add_subdirectory(src)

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

include(cmake/RunesInstall.cmake)

if(PROJECT_IS_TOP_LEVEL)
    message(STATUS "Runes: Vulkan=${RUNES_ENABLE_VULKAN}, Metal=${RUNES_ENABLE_METAL}, CPU=${RUNES_ENABLE_CPU}, GUI=${RUNES_ENABLE_GUI}")
    message(STATUS "Runes: tests=${RUNES_BUILD_TESTS}, examples=${RUNES_BUILD_EXAMPLES}, fetch=${RUNES_FETCH_DEPENDENCIES}")
    if(MSVC)
        message(STATUS "Runes runtime: ${CMAKE_MSVC_RUNTIME_LIBRARY}")
    endif()
    message(STATUS "Build: cmake --build ${PROJECT_BINARY_DIR} --config Release --parallel 4")
endif()
