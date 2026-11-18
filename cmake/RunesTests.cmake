include_guard(GLOBAL)

# Register from any test, example, benchmark or standalone consumer directory.
# Per-suite timeouts, backend arguments and skip codes remain at the call site.
function(runes_add_test)
    cmake_parse_arguments(PARSE_ARGV 0 test "" "NAME;LABEL" "COMMAND")
    if(NOT test_NAME OR NOT test_COMMAND OR test_UNPARSED_ARGUMENTS OR test_KEYWORDS_MISSING_VALUES OR
       NOT test_LABEL MATCHES "^(host|gpu|extended)$")
        message(FATAL_ERROR "runes_add_test requires NAME, LABEL (host, gpu or extended), and COMMAND")
    endif()
    # PARSE_ARGV retains quoted semicolons, including multi-prefix package paths.
    add_test(NAME "${test_NAME}" COMMAND ${test_COMMAND})
    set_tests_properties(${test_NAME} PROPERTIES
        LABELS "${test_LABEL}"
        FAIL_REGULAR_EXPRESSION "Vulkan validation error:")
endfunction()
