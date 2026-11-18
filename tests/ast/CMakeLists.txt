add_executable(runes-ast-tests ast_tests.cpp)
target_link_libraries(runes-ast-tests PRIVATE Runes::AST)
runes_add_test(NAME runes.ast LABEL host COMMAND runes-ast-tests)
