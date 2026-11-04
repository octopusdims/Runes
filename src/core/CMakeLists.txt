add_library(runes_core
    ${PROJECT_SOURCE_DIR}/src/ir/ir.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/type.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/aggregate.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/validation.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/validation_resources.cpp ${PROJECT_SOURCE_DIR}/src/ir/validation_types.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/validation_control_flow.cpp ${PROJECT_SOURCE_DIR}/src/ir/validation_uniformity.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/recorded_function.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/pipeline.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/tile.cpp
    ${PROJECT_SOURCE_DIR}/src/ir/tile_native.cpp
    ${PROJECT_SOURCE_DIR}/src/dsl/builder.cpp)
add_library(Runes::Core ALIAS runes_core)
target_compile_features(runes_core PUBLIC cxx_std_23)
if(MSVC)
    target_compile_options(runes_core PUBLIC /Zc:preprocessor)
endif()
target_include_directories(runes_core
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(runes_core PROPERTIES
    OUTPUT_NAME runes-core
    EXPORT_NAME Core)

runes_register_component(runes_core)
