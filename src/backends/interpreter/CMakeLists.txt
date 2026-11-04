add_library(runes_interpreter
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/control_flow.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/dispatch.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/evaluation.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/value.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/command.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/device.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/resource.cpp
    ${PROJECT_SOURCE_DIR}/src/backends/interpreter/stream.cpp)
add_library(Runes::Interpreter ALIAS runes_interpreter)
target_link_libraries(runes_interpreter PUBLIC Runes::Runtime)
target_compile_features(runes_interpreter PUBLIC cxx_std_23)
set_target_properties(runes_interpreter PROPERTIES
    OUTPUT_NAME runes-interpreter
    EXPORT_NAME Interpreter)

runes_register_component(runes_interpreter)
