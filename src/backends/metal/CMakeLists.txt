if(RUNES_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "RUNES_ENABLE_METAL requires Apple platforms")
    endif()
    add_library(runes_metal
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_device.mm
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_cooperative_matmul.mm
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_resource.mm
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_compiler.mm
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_command_encoder.mm
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_stream.mm
        ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_swapchain.mm)
    add_library(Runes::Metal ALIAS runes_metal)
    target_link_libraries(runes_metal
        PUBLIC Runes::Runtime
        PRIVATE Runes::CodegenMSL "-framework Foundation" "-framework Metal"
            "-framework AppKit" "-framework QuartzCore")
    target_compile_features(runes_metal PUBLIC cxx_std_23)
    target_compile_options(runes_metal PRIVATE -fobjc-arc)
    set_target_properties(runes_metal PROPERTIES
        OUTPUT_NAME runes-metal
        EXPORT_NAME Metal)
    runes_register_component(runes_metal)
    if(RUNES_ENABLE_NATIVE_INTEROP)
        target_sources(runes_metal PRIVATE ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_interop.mm)
        target_compile_definitions(runes_metal PRIVATE RUNES_ENABLE_NATIVE_INTEROP=1)
        target_link_libraries(runes_metal PRIVATE Runes::NativeInterop)
        add_library(runes_metal_interop INTERFACE)
        add_library(Runes::MetalInterop ALIAS runes_metal_interop)
        target_link_libraries(runes_metal_interop INTERFACE Runes::Metal Runes::NativeInterop)
        set_target_properties(runes_metal_interop PROPERTIES EXPORT_NAME MetalInterop)
        runes_register_component(runes_metal_interop)
    endif()
endif()
