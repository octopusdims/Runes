add_library(runes_runtime
    command.cpp device.cpp
    completion.cpp swapchain.cpp resource.cpp
    compiler.cpp compute_features.cpp cooperative_matmul.cpp)
add_library(Runes::Runtime ALIAS runes_runtime)
target_link_libraries(runes_runtime PUBLIC Runes::Core Threads::Threads)
set_target_properties(runes_runtime PROPERTIES OUTPUT_NAME runes-runtime EXPORT_NAME Runtime)

runes_register_component(runes_runtime)
