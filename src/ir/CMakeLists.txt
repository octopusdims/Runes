add_library(runes_ir
    ir.cpp
    validation.cpp validation_resources.cpp validation_types.cpp validation_control_flow.cpp validation_uniformity.cpp
)
add_library(Runes::IR ALIAS runes_ir)
target_link_libraries(runes_ir PUBLIC Runes::Core)
set_target_properties(runes_ir PROPERTIES OUTPUT_NAME runes-ir EXPORT_NAME IR)
runes_register_component(runes_ir)

add_subdirectory(passes)
add_subdirectory(translators)
