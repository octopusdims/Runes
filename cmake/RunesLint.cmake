find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
find_program(RUNES_CLANG_QUERY NAMES clang-query clang-query-22 clang-query-21 clang-query-20
             clang-query-19 clang-query-18 REQUIRED)
set(_runes_lint "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/runes-lint.py"
                --clang-query "${RUNES_CLANG_QUERY}")
set(RUNES_LINT_SOURCES "${PROJECT_SOURCE_DIR}/examples/smallpt/smallpt.cpp;${PROJECT_SOURCE_DIR}/examples/nebula/nebula.cpp;${PROJECT_SOURCE_DIR}/tests/dsl/dollar_syntax_tests.cpp"
    CACHE STRING "Translation units checked by runes-lint")
add_custom_target(runes-lint COMMAND ${_runes_lint} ${RUNES_LINT_SOURCES}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" VERBATIM)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.lint.return LABEL host COMMAND ${_runes_lint} --verify
                   "${PROJECT_SOURCE_DIR}/tests/lint/return.cpp")
    runes_add_test(NAME runes.lint.sources LABEL host COMMAND ${_runes_lint} ${RUNES_LINT_SOURCES})
endif()
