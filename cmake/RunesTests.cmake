include_guard(GLOBAL)

# Register from any test, example, benchmark or standalone consumer directory.
# Per-suite timeouts, backend arguments and skip codes remain at the call site.
function(runes_add_test)
    cmake_parse_arguments(PARSE_ARGV 0 test "" "NAME" "COMMAND")
    if(NOT test_NAME OR NOT test_COMMAND OR test_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "runes_add_test requires NAME and COMMAND")
    endif()
    # PARSE_ARGV retains quoted semicolons, including multi-prefix package paths.
    add_test(NAME "${test_NAME}" COMMAND ${test_COMMAND})
    set_tests_properties(${test_NAME} PROPERTIES FAIL_REGULAR_EXPRESSION "Vulkan validation error:")
    if(test_NAME STREQUAL "runes.install_consumer")
        set(label extended)
    elseif(test_NAME MATCHES "[.](vulkan|metal)([.]|$)" OR
           test_NAME MATCHES "^external[.](vulkan|metal)_" OR
           test_NAME MATCHES "[.]window([.]|$)" OR
           test_NAME STREQUAL "runes.gui.presenter" OR test_NAME STREQUAL "runes.graphics" OR
           test_NAME STREQUAL "external.graphics_consumer")
        set(label gpu)
    else()
        set(label host)
    endif()
    set_property(TEST ${test_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
