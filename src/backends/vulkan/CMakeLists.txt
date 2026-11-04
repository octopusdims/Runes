if(RUNES_ENABLE_VULKAN)
    include(${PROJECT_SOURCE_DIR}/cmake/RunesVulkanDependencies.cmake)
    add_library(runes_codegen_spirv ${PROJECT_SOURCE_DIR}/src/codegen/spirv.cpp
        ${PROJECT_SOURCE_DIR}/src/codegen/spirv_types.cpp ${PROJECT_SOURCE_DIR}/src/codegen/spirv_expression.cpp
        ${PROJECT_SOURCE_DIR}/src/codegen/spirv_control_flow.cpp ${PROJECT_SOURCE_DIR}/src/codegen/spirv_resources.cpp ${PROJECT_SOURCE_DIR}/src/codegen/spirv_module.cpp)
    add_library(Runes::CodegenSPIRV ALIAS runes_codegen_spirv)
    target_link_libraries(runes_codegen_spirv PUBLIC Runes::Core PRIVATE SPIRV-Tools-static)
    set_target_properties(runes_codegen_spirv PROPERTIES OUTPUT_NAME runes-codegen-spirv EXPORT_NAME CodegenSPIRV)
    add_library(runes_vulkan
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_device.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_cooperative_matmul.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_resource.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_resource_state.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_compiler.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_command_encoder.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_stream.cpp
        ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_swapchain.cpp)
    add_library(Runes::Vulkan ALIAS runes_vulkan)
    target_link_libraries(runes_vulkan PUBLIC Runes::Runtime PRIVATE Runes::CodegenSPIRV SPIRV-Tools-static volk::volk GPUOpen::VulkanMemoryAllocator)
    target_compile_definitions(runes_vulkan PRIVATE VK_NO_PROTOTYPES NOMINMAX)
    if(WIN32)
        target_compile_definitions(runes_vulkan PRIVATE VK_USE_PLATFORM_WIN32_KHR)
    elseif(UNIX AND NOT APPLE)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(RUNES_X11 REQUIRED x11)
        pkg_check_modules(RUNES_WAYLAND REQUIRED wayland-client)
        target_include_directories(runes_vulkan PRIVATE ${RUNES_X11_INCLUDE_DIRS} ${RUNES_WAYLAND_INCLUDE_DIRS})
        target_compile_definitions(runes_vulkan PRIVATE VK_USE_PLATFORM_XLIB_KHR VK_USE_PLATFORM_WAYLAND_KHR)
    else()
        message(FATAL_ERROR "Runes Vulkan currently supports Windows and Linux")
    endif()
    set_target_properties(runes_vulkan PROPERTIES OUTPUT_NAME runes-vulkan EXPORT_NAME Vulkan)
    runes_register_component(runes_codegen_spirv runes_vulkan)
    if(RUNES_ENABLE_NATIVE_INTEROP)
        target_sources(runes_vulkan PRIVATE ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_interop.cpp)
        target_compile_definitions(runes_vulkan PRIVATE RUNES_ENABLE_NATIVE_INTEROP=1)
        target_link_libraries(runes_vulkan PRIVATE Runes::NativeInterop)
        add_library(runes_vulkan_interop INTERFACE)
        add_library(Runes::VulkanInterop ALIAS runes_vulkan_interop)
        target_link_libraries(runes_vulkan_interop INTERFACE Runes::Vulkan Runes::NativeInterop Vulkan::Headers)
        set_target_properties(runes_vulkan_interop PROPERTIES EXPORT_NAME VulkanInterop)
        runes_register_component(runes_vulkan_interop)
    endif()
endif()
