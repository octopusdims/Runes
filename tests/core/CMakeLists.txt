add_executable(runes-type-layout-tests type_layout_tests.cpp)
target_include_directories(runes-type-layout-tests PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_compile_features(runes-type-layout-tests PRIVATE cxx_std_23)
target_compile_options(runes-type-layout-tests PRIVATE "$<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>")
runes_add_test(NAME runes.type_layout LABEL host COMMAND runes-type-layout-tests)

add_executable(runes-data-io-tests data_io_tests.cpp)
target_link_libraries(runes-data-io-tests PRIVATE Runes::DSL)
runes_add_test(NAME runes.data_io LABEL host COMMAND runes-data-io-tests)

add_executable(runes-host-math-tests host_math_tests.cpp)
target_include_directories(runes-host-math-tests PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_compile_features(runes-host-math-tests PRIVATE cxx_std_23)
runes_add_test(NAME runes.host_math LABEL host COMMAND runes-host-math-tests)
