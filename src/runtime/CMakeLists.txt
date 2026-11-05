add_library(runes_runtime
    device.cpp stream.cpp command_encoder.cpp submission.cpp swapchain.cpp
    compiler.cpp diagnostics.cpp kernel.cpp compute_features.cpp cooperative_matmul.cpp
    rhi/device_interface.cpp rhi/command.cpp rhi/stream_interface.cpp rhi/resource.cpp rhi/completion.cpp)
add_library(Runes::Runtime ALIAS runes_runtime)
target_link_libraries(runes_runtime PUBLIC Runes::DSL Runes::ASTToIR Runes::IR Threads::Threads)
set_target_properties(runes_runtime PROPERTIES OUTPUT_NAME runes-runtime EXPORT_NAME Runtime)
set_property(TARGET runes_runtime PROPERTY RUNES_EXTERNAL_DEPENDENCIES Threads)
runes_register_component(runes_runtime)
