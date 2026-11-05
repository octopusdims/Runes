add_library(runes_dsl recorder.cpp tile.cpp)
add_library(Runes::DSL ALIAS runes_dsl)
target_link_libraries(runes_dsl PUBLIC Runes::AST)
set_target_properties(runes_dsl PROPERTIES OUTPUT_NAME runes-dsl EXPORT_NAME DSL)
runes_register_component(runes_dsl)

add_library(runes_dollar_syntax INTERFACE)
add_library(Runes::DollarSyntax ALIAS runes_dollar_syntax)
target_link_libraries(runes_dollar_syntax INTERFACE Runes::DSL)
check_cxx_source_compiles([=[
int main() {
    int $runes_value = 0;
    return $runes_value;
}
]=] RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
target_compile_definitions(runes_dollar_syntax INTERFACE
    RUNES_ENABLE_DOLLAR_SYNTAX=1
    RUNES_DOLLAR_SYNTAX_SUPPORTED=$<BOOL:${RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS}>)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(runes_dollar_syntax INTERFACE -Wno-dollar-in-identifier-extension)
endif()
if(MSVC)
    target_compile_options(runes_dollar_syntax INTERFACE /Zc:preprocessor)
endif()
if(NOT RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    message(STATUS
        "Compiler rejects '$' identifiers; Runes::DSL remains available, "
        "but <runes/dsl/sugar.hpp> will issue a targeted diagnostic")
endif()
set_target_properties(runes_dollar_syntax PROPERTIES EXPORT_NAME DollarSyntax)

runes_register_component(runes_dollar_syntax)
