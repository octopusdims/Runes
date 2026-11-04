add_library(runes_interpreter
    control_flow.cpp
    dispatch.cpp
    evaluation.cpp
    value.cpp
    command.cpp
    device.cpp
    resource.cpp
    stream.cpp)
add_library(Runes::Interpreter ALIAS runes_interpreter)
target_link_libraries(runes_interpreter PUBLIC Runes::Runtime)
target_compile_features(runes_interpreter PUBLIC cxx_std_23)
set_target_properties(runes_interpreter PROPERTIES
    OUTPUT_NAME runes-interpreter
    EXPORT_NAME Interpreter)

runes_register_component(runes_interpreter)
