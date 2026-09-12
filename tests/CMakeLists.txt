add_executable(runes-core-tests core_tests.cpp)
target_link_libraries(runes-core-tests PRIVATE
    Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.core COMMAND runes-core-tests)
add_test(NAME runes.backend_boundaries
    COMMAND ${CMAKE_COMMAND} -DRUNES_SOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_backend_boundary_tests.cmake)

add_executable(runes-presentation-tests presentation_tests.cpp)
target_link_libraries(runes-presentation-tests PRIVATE Runes::Interpreter)
add_test(NAME runes.presentation COMMAND runes-presentation-tests)
set_tests_properties(runes.presentation PROPERTIES TIMEOUT 30)

add_executable(runes-submission-tests submission_tests.cpp)
target_link_libraries(runes-submission-tests PRIVATE Runes::Interpreter)
add_test(NAME runes.submission COMMAND runes-submission-tests)
set_tests_properties(runes.submission PROPERTIES TIMEOUT 30)
if(TARGET Runes::Metal)
    target_link_libraries(runes-submission-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-submission-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.submission.metal COMMAND runes-submission-tests --metal)
    set_tests_properties(runes.submission.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
endif()

add_executable(runes-runtime-tests runtime_tests.cpp)
target_link_libraries(runes-runtime-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.runtime COMMAND runes-runtime-tests)
set_tests_properties(runes.runtime PROPERTIES TIMEOUT 60)
if(TARGET Runes::Metal)
    target_link_libraries(runes-runtime-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-runtime-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.runtime.metal COMMAND runes-runtime-tests --metal)
    set_tests_properties(runes.runtime.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

add_executable(runes-regression-tests regression_tests.cpp)
target_link_libraries(runes-regression-tests PRIVATE Runes::Interpreter Runes::CodegenMSL)
add_test(NAME runes.regressions COMMAND runes-regression-tests)
set_tests_properties(runes.regressions PROPERTIES TIMEOUT 30)

if(TARGET Runes::Metal)
    target_link_libraries(runes-regression-tests PRIVATE Runes::Metal)
    target_compile_definitions(runes-regression-tests PRIVATE RUNES_TEST_METAL=1)
    add_test(NAME runes.regressions.metal COMMAND runes-regression-tests --metal)
    set_tests_properties(runes.regressions.metal PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TARGET Runes::Graphics)
    target_link_libraries(runes-regression-tests PRIVATE Runes::Graphics)
    target_compile_definitions(runes-regression-tests PRIVATE RUNES_TEST_GRAPHICS=1)
endif()

if(RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    add_executable(runes-dollar-syntax-tests dollar_syntax_tests.cpp)
    target_link_libraries(runes-dollar-syntax-tests PRIVATE
        Runes::Interpreter
        Runes::DollarSyntax)
    add_test(NAME runes.dollar_syntax COMMAND runes-dollar-syntax-tests)
endif()

if(TARGET Runes::Metal)
    add_executable(runes-metal-tests metal_tests.cpp)
    target_link_libraries(runes-metal-tests PRIVATE
        Runes::Metal)
    add_test(NAME runes.metal COMMAND runes-metal-tests)
    set_tests_properties(runes.metal PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TARGET Runes::Graphics)
    add_executable(runes-graphics-tests graphics_tests.cpp)
    add_executable(runes-graphics-validation-tests graphics_validation_tests.cpp)
    target_link_libraries(runes-graphics-validation-tests PRIVATE Runes::Graphics Runes::Interpreter)
    add_test(NAME runes.graphics_validation COMMAND runes-graphics-validation-tests)
    target_link_libraries(runes-graphics-tests PRIVATE Runes::Graphics)
    add_test(NAME runes.graphics COMMAND runes-graphics-tests)
    set_tests_properties(runes.graphics PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

function(runes_add_compile_fail_test name source expected)
    add_test(NAME ${name}
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}
            -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
            -DEXPECTED=${expected}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_compile_fail.cmake)
endfunction()

runes_add_compile_fail_test(
    runes.compile_fail.write_only_read
    compile_fail/write_only_read.cpp
    "no matching member function for call to 'read'")
runes_add_compile_fail_test(
    runes.compile_fail.binding_type
    compile_fail/wrong_binding.cpp
    "no matching function for call to object")
runes_add_compile_fail_test(
    runes.compile_fail.invalid_bool_arithmetic
    compile_fail/invalid_bool_arithmetic.cpp
    "Runes arithmetic operators do not accept bool values")
runes_add_compile_fail_test(
    runes.compile_fail.captured_runtime_resource
    compile_fail/captured_runtime_resource.cpp
    "kernel captures must be trivially copyable")
runes_add_compile_fail_test(
    runes.compile_fail.graphics_missing_resource
    compile_fail/graphics_missing_resource.cpp
    "every graphics resource must be bound exactly once")

add_test(NAME runes.install_consumer
    COMMAND ${CMAKE_COMMAND}
        -DRUNES_SOURCE_DIR=${PROJECT_SOURCE_DIR}
        -DRUNES_BINARY_DIR=${PROJECT_BINARY_DIR}
        -DRUNES_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DRUNES_GENERATOR=${CMAKE_GENERATOR}
        -DRUNES_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DRUNES_CONFIG=$<CONFIG>
        -DRUNES_CTEST=${CMAKE_CTEST_COMMAND}
        -DRUNES_TEST_DOLLAR_SYNTAX=${RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_install_consumer.cmake)

add_test(NAME runes.public_headers
    COMMAND ${CMAKE_COMMAND}
        -DRUNES_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DRUNES_CXX_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}
        -DRUNES_INCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
        -DRUNES_BINARY_DIR=${PROJECT_BINARY_DIR}
        -DRUNES_DOLLAR_SYNTAX_SUPPORTED=${RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/run_public_header_tests.cmake)
