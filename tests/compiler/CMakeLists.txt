add_executable(runes-compiler-tests compiler_tests.cpp)
target_link_libraries(runes-compiler-tests PRIVATE Runes::Compiler Runes::DSL)
runes_add_test(NAME runes.compiler LABEL host COMMAND runes-compiler-tests)
