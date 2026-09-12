execute_process(
    COMMAND "${CXX}" -std=c++23 -DRUNES_ENABLE_DOLLAR_SYNTAX=1
            -I "${INCLUDE_DIR}" -fsyntax-only "${SOURCE}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)

if(result EQUAL 0)
    message(FATAL_ERROR "Expected compilation to fail: ${SOURCE}")
endif()

string(CONCAT diagnostics "${output}" "${error}")
if(CXX_ID STREQUAL "GNU")
    if(EXPECTED STREQUAL "no matching member function for call to 'read'")
        set(EXPECTED "no matching function for call to")
    elseif(EXPECTED STREQUAL "no matching function for call to object")
        set(EXPECTED "no match for call to")
    endif()
endif()
string(FIND "${diagnostics}" "${EXPECTED}" match)
if(match EQUAL -1)
    message(FATAL_ERROR
        "Compilation failed, but not with the expected diagnostic '${EXPECTED}':\n${diagnostics}")
endif()
