if(RUNES_ENABLE_RAYTRACING)
    add_library(runes_raytracing ${PROJECT_SOURCE_DIR}/src/raytracing/device.cpp)
    add_library(Runes::RayTracing ALIAS runes_raytracing)
    target_link_libraries(runes_raytracing PUBLIC Runes::Runtime)
    set_target_properties(runes_raytracing PROPERTIES OUTPUT_NAME runes-raytracing EXPORT_NAME RayTracing)
    if(RUNES_ENABLE_VULKAN)
        target_sources(runes_vulkan PRIVATE
            ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_ray_mesh.cpp
            ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_ray_accel.cpp
            ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_ray_build.cpp
            ${PROJECT_SOURCE_DIR}/src/backends/vulkan/vulkan_ray_device.cpp)
        target_link_libraries(runes_vulkan PRIVATE Runes::RayTracing)
        target_compile_definitions(runes_vulkan PRIVATE RUNES_BACKEND_RAYTRACING=1)
    endif()
    if(RUNES_ENABLE_METAL)
        target_sources(runes_metal PRIVATE
            ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_ray_mesh.mm
            ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_ray_accel.mm
            ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_ray_build.mm
            ${PROJECT_SOURCE_DIR}/src/backends/metal/metal_ray_device.mm)
        target_link_libraries(runes_metal PRIVATE Runes::RayTracing)
        target_compile_definitions(runes_metal PRIVATE RUNES_BACKEND_RAYTRACING=1)
    endif()
    runes_register_component(runes_raytracing)
endif()
