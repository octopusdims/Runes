add_library(runes_codegen_msl ${PROJECT_SOURCE_DIR}/src/codegen/msl.cpp ${PROJECT_SOURCE_DIR}/src/codegen/msl_expression.cpp)
add_library(Runes::CodegenMSL ALIAS runes_codegen_msl)
target_link_libraries(runes_codegen_msl PUBLIC Runes::Core)
set_target_properties(runes_codegen_msl PROPERTIES OUTPUT_NAME runes-codegen-msl EXPORT_NAME CodegenMSL)

runes_register_component(runes_codegen_msl)
