add_executable(runes-compiler-tests compiler_tests.cpp)
target_link_libraries(runes-compiler-tests PRIVATE Runes::Compiler Runes::DSL)
runes_add_test(NAME runes.compiler LABEL host COMMAND runes-compiler-tests)

add_executable(runes-artifact-cache-tests artifact_cache_tests.cpp)
target_link_libraries(runes-artifact-cache-tests PRIVATE Runes::Compiler Runes::DSL)
runes_test_codegen(runes-artifact-cache-tests MSL SPIRV)
runes_add_test(NAME runes.compiler.artifact_cache LABEL host COMMAND runes-artifact-cache-tests)
runes_add_test(NAME runes.compiler.artifact_cache.process LABEL host
    COMMAND "${CMAKE_COMMAND}" "-DTEST_PROGRAM=$<TARGET_FILE:runes-artifact-cache-tests>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/run_artifact_cache.cmake")
