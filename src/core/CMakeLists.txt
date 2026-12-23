add_library(runes_core error.cpp type.cpp shader_disk_cache.cpp artifact_cache.cpp)
add_library(Runes::Core ALIAS runes_core)
set_target_properties(runes_core PROPERTIES OUTPUT_NAME runes-core EXPORT_NAME Core)
runes_register_component(runes_core)
target_compile_features(runes_core PUBLIC cxx_std_23)
target_compile_options(runes_core PUBLIC "$<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>")
target_include_directories(runes_core PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
