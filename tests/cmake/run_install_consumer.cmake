foreach(variable RUNES_SOURCE_DIR RUNES_BINARY_DIR RUNES_CXX_COMPILER
                 RUNES_GENERATOR RUNES_CTEST)
    if(NOT DEFINED ${variable} OR "${${variable}}" STREQUAL "")
        message(FATAL_ERROR "${variable} is required")
    endif()
endforeach()

set(consumer_root "${RUNES_BINARY_DIR}/external-consumer-test")
# Keep recursive cleanup inside the resolved build directory, including on Windows.
file(REAL_PATH "${RUNES_BINARY_DIR}" resolved_build)
file(REAL_PATH "${consumer_root}" resolved_consumer)
cmake_path(IS_PREFIX resolved_build "${resolved_consumer}" NORMALIZE consumer_is_child)
if(NOT consumer_is_child OR resolved_consumer STREQUAL resolved_build)
    message(FATAL_ERROR "Unsafe external consumer cleanup path: ${resolved_consumer}")
endif()
set(install_root "${consumer_root}/install")
file(REMOVE_RECURSE "${consumer_root}")
file(MAKE_DIRECTORY "${consumer_root}")

set(configure_options)
if(DEFINED RUNES_MSVC_RUNTIME_LIBRARY AND NOT RUNES_MSVC_RUNTIME_LIBRARY STREQUAL "")
    list(APPEND configure_options "-DCMAKE_MSVC_RUNTIME_LIBRARY=${RUNES_MSVC_RUNTIME_LIBRARY}")
endif()
if(RUNES_TEST_CPU)
    list(APPEND configure_options "-DRUNES_TEST_CPU=ON" "-DLLVM_DIR=${RUNES_LLVM_DIR}")
    if(DEFINED RUNES_DIAGUIDS_LIBRARY AND NOT "${RUNES_DIAGUIDS_LIBRARY}" STREQUAL "")
        list(APPEND configure_options "-DRUNES_DIAGUIDS_LIBRARY=${RUNES_DIAGUIDS_LIBRARY}")
    endif()
endif()
if(DEFINED RUNES_BUILD_TYPE AND NOT "${RUNES_BUILD_TYPE}" STREQUAL "")
    list(APPEND configure_options "-DCMAKE_BUILD_TYPE=${RUNES_BUILD_TYPE}")
endif()
set(config_options)
set(ctest_config_options)
if(DEFINED RUNES_CONFIG AND NOT "${RUNES_CONFIG}" STREQUAL "")
    list(APPEND config_options --config "${RUNES_CONFIG}")
    list(APPEND ctest_config_options -C "${RUNES_CONFIG}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${RUNES_BINARY_DIR}"
            --prefix "${install_root}" ${config_options}
    RESULT_VARIABLE install_result
    OUTPUT_VARIABLE install_output
    ERROR_VARIABLE install_error)
if(NOT install_result EQUAL 0)
    message(FATAL_ERROR
        "Runes install failed (${install_result})\n${install_output}\n${install_error}")
endif()

function(runes_test_consumer name source)
    set(consumer_build "${consumer_root}/${name}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
                -S "${source}"
                -B "${consumer_build}"
                -G "${RUNES_GENERATOR}"
                "-DCMAKE_PREFIX_PATH=${install_root};${RUNES_DEPENDENCY_PREFIX_PATH}"
                "-DCMAKE_CXX_COMPILER=${RUNES_CXX_COMPILER}"
                "-DCMAKE_MAKE_PROGRAM=${RUNES_MAKE_PROGRAM}"
                "-DRUNES_TEST_DOLLAR_SYNTAX=${RUNES_TEST_DOLLAR_SYNTAX}"
                "-DRUNES_TEST_CPU_RAYTRACING=${RUNES_TEST_CPU_RAYTRACING}"
                ${configure_options}
        RESULT_VARIABLE configure_result
        OUTPUT_VARIABLE configure_output
        ERROR_VARIABLE configure_error)
    if(NOT configure_result EQUAL 0)
        message(FATAL_ERROR
            "${name} consumer configure failed (${configure_result})\n${configure_output}\n${configure_error}")
    endif()

    execute_process(
        COMMAND "${CMAKE_COMMAND}" --build "${consumer_build}" --parallel 4 ${config_options}
        RESULT_VARIABLE build_result
        OUTPUT_VARIABLE build_output
        ERROR_VARIABLE build_error)
    if(NOT build_result EQUAL 0)
        message(FATAL_ERROR
            "${name} consumer build failed (${build_result})\n${build_output}\n${build_error}")
    endif()

    execute_process(
        COMMAND "${RUNES_CTEST}" --test-dir "${consumer_build}"
                --output-on-failure ${ctest_config_options}
        RESULT_VARIABLE test_result
        OUTPUT_VARIABLE test_output
        ERROR_VARIABLE test_error)
    if(NOT test_result EQUAL 0)
        message(FATAL_ERROR
            "${name} consumer tests failed (${test_result})\n${test_output}\n${test_error}")
    endif()
endfunction()

runes_test_consumer(standard "${RUNES_SOURCE_DIR}/tests/consumer")
runes_test_consumer(codegen "${RUNES_SOURCE_DIR}/tests/consumer/codegen")
runes_test_consumer(isolation "${RUNES_SOURCE_DIR}/tests/consumer/isolation")
if(RUNES_TEST_WINDOW)
    runes_test_consumer(window "${RUNES_SOURCE_DIR}/tests/consumer/window")
endif()
