if(CXX_ID STREQUAL "MSVC")
    set(compiler_options /nologo /std:c++latest /EHsc /Zc:preprocessor /Zs
        /DRUNES_ENABLE_DOLLAR_SYNTAX=1 /I "${INCLUDE_DIR}")
else()
    set(compiler_options -std=c++23 -DRUNES_ENABLE_DOLLAR_SYNTAX=1
        -I "${INCLUDE_DIR}" -fsyntax-only)
endif()

execute_process(
    COMMAND "${CXX}" ${compiler_options} "${SOURCE}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)

if(result EQUAL 0)
    message(FATAL_ERROR "Expected compilation to fail: ${SOURCE}")
endif()

string(CONCAT diagnostics "${output}" "${error}")
if(CXX_ID STREQUAL "MSVC" AND MSVC_PATTERN)
    if(NOT diagnostics MATCHES "${MSVC_PATTERN}")
        message(FATAL_ERROR "Expected diagnostic matching '${MSVC_PATTERN}':\n${diagnostics}")
    endif()
    return()
endif()
if(CXX_ID STREQUAL "GNU")
    if(EXPECTED STREQUAL "no matching member function for call to 'read'")
        set(EXPECTED "no matching function for call to")
    elseif(EXPECTED STREQUAL "no matching function for call to object")
        set(EXPECTED "no match for call to")
    endif()
elseif(CXX_ID STREQUAL "MSVC")
    # Diagnostic numbers also work with non-English Visual Studio installations.
    if(EXPECTED STREQUAL "no matching member function for call to 'read'")
        set(EXPECTED "error C2672:")
    elseif(EXPECTED STREQUAL "no matching function for call to object")
        set(EXPECTED "error C3889:")
    elseif(EXPECTED STREQUAL "deleted")
        set(EXPECTED "error C2280:")
    endif()
endif()
string(FIND "${diagnostics}" "${EXPECTED}" match)
if(match EQUAL -1)
    message(FATAL_ERROR
        "Compilation failed, but not with the expected diagnostic '${EXPECTED}':\n${diagnostics}")
endif()
