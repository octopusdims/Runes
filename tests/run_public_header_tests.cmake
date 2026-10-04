foreach(variable RUNES_CXX_COMPILER RUNES_INCLUDE_DIR RUNES_BINARY_DIR)
    if(NOT DEFINED ${variable} OR "${${variable}}" STREQUAL "")
        message(FATAL_ERROR "${variable} is required")
    endif()
endforeach()

if(RUNES_CXX_COMPILER_ID STREQUAL "MSVC")
    set(compiler_options /nologo /std:c++latest /EHsc /Zc:preprocessor /Zs
        /I "${RUNES_INCLUDE_DIR}")
else()
    set(compiler_options -std=c++23 -I "${RUNES_INCLUDE_DIR}" -fsyntax-only)
endif()

set(empty_source "${RUNES_BINARY_DIR}/runes-public-header-check.cpp")
file(WRITE "${empty_source}" "// Intentionally empty.\n")
file(GLOB_RECURSE headers LIST_DIRECTORIES FALSE
    "${RUNES_INCLUDE_DIR}/runes/*.hpp")

foreach(header IN LISTS headers)
    set(extra_options)
    if(header MATCHES "/interop/vulkan\\.hpp$")
        # This deliberately opt-in native header requires the Vulkan SDK.
        # Core and backend-disabled consumers do not acquire that dependency.
        if(NOT RUNES_VULKAN_HEADER_INCLUDE)
            message(STATUS "Native Vulkan interop header requires VulkanHeaders; portable headers remain checked")
            continue()
        endif()
        string(REPLACE "|" ";" vulkan_includes "${RUNES_VULKAN_HEADER_INCLUDE}")
        foreach(directory IN LISTS vulkan_includes)
            if(RUNES_CXX_COMPILER_ID STREQUAL "MSVC")
                list(APPEND extra_options /I "${directory}")
            else()
                list(APPEND extra_options -I "${directory}")
            endif()
        endforeach()
    endif()
    if(header MATCHES "/dsl/sugar\\.hpp$")
        if(NOT RUNES_DOLLAR_SYNTAX_SUPPORTED)
            continue()
        endif()
        list(APPEND extra_options
            -DRUNES_ENABLE_DOLLAR_SYNTAX=1
            -DRUNES_DOLLAR_SYNTAX_SUPPORTED=1)
        if(RUNES_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND extra_options -Wno-dollar-in-identifier-extension)
        endif()
    endif()

    file(WRITE "${empty_source}" "#include \"${header}\"\n")
    execute_process(
        COMMAND "${RUNES_CXX_COMPILER}" ${compiler_options}
                ${extra_options} "${empty_source}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR
            "Public header is not self-contained: ${header}\n${output}\n${error}")
    endif()
endforeach()

foreach(first IN ITEMS "runes/compute/kernel.hpp" "runes/dsl/callable.hpp")
    if(first STREQUAL "runes/compute/kernel.hpp")
        set(second "runes/dsl/callable.hpp")
    else()
        set(second "runes/compute/kernel.hpp")
    endif()
    file(WRITE "${empty_source}" "#include <${first}>\n#include <${second}>\n")
    execute_process(COMMAND "${RUNES_CXX_COMPILER}" ${compiler_options}
        "${empty_source}" RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Module header include order failed: ${first}, ${second}\n${output}\n${error}")
    endif()
endforeach()

foreach(value_header IN ITEMS "runes/raytracing/ray.hpp" "runes/raytracing/hit.hpp")
    foreach(reverse IN ITEMS FALSE TRUE)
        if(reverse)
            set(order "#include <runes/dsl/callable.hpp>\n#include <${value_header}>\n")
        else()
            set(order "#include <${value_header}>\n#include <runes/dsl/callable.hpp>\n")
        endif()
        file(WRITE "${empty_source}" "${order}")
        execute_process(COMMAND "${RUNES_CXX_COMPILER}" ${compiler_options}
            "${empty_source}" RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "Ray tracing value / Callable include order failed: ${value_header}\n${output}\n${error}")
        endif()
    endforeach()
endforeach()
