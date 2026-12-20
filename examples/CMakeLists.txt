function(runes_link_compute_backends target)
    if(TARGET Runes::CPU)
        target_link_libraries(${target} PRIVATE Runes::CPU)
        target_compile_definitions(${target} PRIVATE RUNES_EXAMPLE_CPU=1)
    endif()
    if(TARGET Runes::Vulkan)
        target_link_libraries(${target} PRIVATE Runes::Vulkan)
        target_compile_definitions(${target} PRIVATE RUNES_EXAMPLE_VULKAN=1)
    endif()
    if(TARGET Runes::Metal)
        target_link_libraries(${target} PRIVATE Runes::Metal)
        target_compile_definitions(${target} PRIVATE RUNES_EXAMPLE_METAL=1)
    endif()
endfunction()

function(runes_add_compute_example name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${name} PRIVATE Runes::Interpreter)
    runes_link_compute_backends(${name})
endfunction()

# ---------------------------------------------------------------------------
# Core compute & debugging
# ---------------------------------------------------------------------------

runes_add_compute_example(runes-hello-world hello-world/main.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.hello_world LABEL host COMMAND runes-hello-world --backend interpreter)
endif()

runes_add_compute_example(runes-shader-dispatch shader-dispatch/main.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.shader_dispatch LABEL host
        COMMAND runes-shader-dispatch --backend interpreter --width 32 --height 20)
endif()

runes_add_compute_example(runes-shared-memory shared-memory/main.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.shared_memory LABEL host COMMAND runes-shared-memory --backend interpreter)
endif()

add_executable(runes-gpu-printing gpu-printing/main.cpp)
target_link_libraries(runes-gpu-printing PRIVATE Runes::Interpreter Runes::Debug)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.gpu_printing LABEL host
        COMMAND runes-gpu-printing "${CMAKE_CURRENT_BINARY_DIR}/debug-output")
endif()

# ---------------------------------------------------------------------------
# Graphics, interop & ray tracing
# ---------------------------------------------------------------------------

if(TARGET Runes::Graphics)
    add_executable(runes-triangle triangle/main.cpp)
    target_include_directories(runes-triangle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(runes-triangle PRIVATE Runes::Graphics Runes::Interpreter)

    add_executable(runes-compute-interop compute-interop/main.cpp)
    target_include_directories(runes-compute-interop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(runes-compute-interop PRIVATE Runes::Graphics Runes::Interpreter)

    foreach(backend IN ITEMS Vulkan Metal)
        if(TARGET Runes::${backend})
            string(TOUPPER "${backend}" upper)
            string(TOLOWER "${backend}" lower)
            foreach(target IN ITEMS runes-triangle runes-compute-interop)
                target_link_libraries(${target} PRIVATE Runes::${backend})
                target_compile_definitions(${target} PRIVATE RUNES_EXAMPLE_${upper}=1)
            endforeach()
            if(RUNES_BUILD_TESTS)
                runes_add_test(NAME runes.example.triangle.${lower} LABEL gpu
                    COMMAND runes-triangle --backend ${lower} --width 128 --height 96)
                runes_add_test(NAME runes.example.compute_interop.${lower} LABEL gpu
                    COMMAND runes-compute-interop --backend ${lower} --width 128 --height 96)
                set_tests_properties(runes.example.triangle.${lower} runes.example.compute_interop.${lower}
                    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
            endif()
        endif()
    endforeach()

    runes_add_compute_example(runes-raster-knot ray-tracing/raster.cpp)
    target_link_libraries(runes-raster-knot PRIVATE Runes::Graphics)
endif()

if(TARGET Runes::RayTracing)
    runes_add_compute_example(runes-ray-queries ray-tracing/ray_queries.cpp)
    target_link_libraries(runes-ray-queries PRIVATE Runes::RayTracing)
endif()

if(TARGET Runes::GUI)
    runes_add_compute_example(runes-shader-toy shader-toy/main.cpp)
    target_link_libraries(runes-shader-toy PRIVATE Runes::GUI)
endif()

# ---------------------------------------------------------------------------
# Differentiable programming
# ---------------------------------------------------------------------------

if(TARGET Runes::Autodiff)
    runes_add_compute_example(runes-autodiff-relief autodiff-relief/main.cpp)
    target_link_libraries(runes-autodiff-relief PRIVATE Runes::Autodiff)

    runes_add_compute_example(runes-autodiff-inverse autodiff-inverse/main.cpp)
    target_link_libraries(runes-autodiff-inverse PRIVATE Runes::Autodiff)
    if(RUNES_BUILD_TESTS)
        runes_add_test(NAME runes.example.autodiff_inverse.interpreter LABEL host
            COMMAND runes-autodiff-inverse --backend interpreter --grid 8 --steps 12)
        foreach(backend IN ITEMS Vulkan Metal)
            if(TARGET Runes::${backend})
                string(TOLOWER "${backend}" lower)
                runes_add_test(NAME runes.example.autodiff_inverse.${lower} LABEL gpu
                    COMMAND runes-autodiff-inverse --backend ${lower} --steps 32)
                set_tests_properties(runes.example.autodiff_inverse.${lower} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
            endif()
        endforeach()
    endif()
endif()

# ---------------------------------------------------------------------------
# Standalone renderers & fractals
# ---------------------------------------------------------------------------

add_library(runes-fractal-renderer STATIC fractal/fractal.cpp)
target_include_directories(runes-fractal-renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(runes-fractal-renderer PUBLIC Runes::Runtime)
add_executable(runes-fractal fractal/main.cpp)
target_include_directories(runes-fractal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(runes-fractal PRIVATE runes-fractal-renderer Runes::Interpreter)
runes_link_compute_backends(runes-fractal)

if(TARGET Runes::Vulkan AND RUNES_BUILD_WINDOW_EXAMPLE)
    include(${PROJECT_SOURCE_DIR}/cmake/RunesGLFW.cmake)
    add_library(runes-glfw-window STATIC platform/glfw_window.cpp)
    target_link_libraries(runes-glfw-window PUBLIC Runes::Runtime glfw)
    target_sources(runes-fractal PRIVATE platform/glfw_fractal_window.cpp)
    target_link_libraries(runes-fractal PRIVATE runes-glfw-window)
    target_compile_definitions(runes-fractal PRIVATE RUNES_EXAMPLE_WINDOW=1)
    if(RUNES_BUILD_TESTS)
        add_executable(runes-vulkan-window-tests ../tests/backends/vulkan_window_tests.cpp)
        target_link_libraries(runes-vulkan-window-tests PRIVATE runes-glfw-window Runes::Vulkan Runes::Interpreter)
        target_compile_definitions(runes-vulkan-window-tests PRIVATE RUNES_TEST_VULKAN=1)
        if(WIN32)
            runes_add_test(NAME runes.window.win32.vulkan LABEL gpu COMMAND runes-vulkan-window-tests)
            set_tests_properties(runes.window.win32.vulkan PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        else()
            foreach(platform IN ITEMS x11 wayland)
                runes_add_test(NAME runes.window.${platform}.vulkan LABEL gpu COMMAND runes-vulkan-window-tests ${platform})
                set_tests_properties(runes.window.${platform}.vulkan PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
            endforeach()
        endif()
    endif()
endif()

if(TARGET Runes::Metal AND RUNES_BUILD_WINDOW_EXAMPLE)
    target_sources(runes-fractal PRIVATE platform/cocoa_fractal_window.mm)
    target_compile_definitions(runes-fractal PRIVATE RUNES_EXAMPLE_WINDOW=1)
    target_compile_options(runes-fractal PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(runes-fractal PRIVATE "-framework AppKit")
    set_target_properties(runes-fractal PROPERTIES
        MACOSX_BUNDLE TRUE
        MACOSX_BUNDLE_GUI_IDENTIFIER org.runes.fractal
        MACOSX_BUNDLE_BUNDLE_NAME "Runes Fractal")
endif()

if(RUNES_BUILD_TESTS)
    add_executable(runes-fractal-backend-tests ../tests/backends/fractal_backend_tests.cpp)
    target_link_libraries(runes-fractal-backend-tests PRIVATE runes-fractal-renderer Runes::Interpreter)
    if(TARGET Runes::Metal)
        target_link_libraries(runes-fractal-backend-tests PRIVATE Runes::Metal)
        target_compile_definitions(runes-fractal-backend-tests PRIVATE RUNES_TEST_METAL=1)
    endif()
    runes_add_test(NAME runes.fractal.backends LABEL host COMMAND runes-fractal-backend-tests)
    set_tests_properties(runes.fractal.backends PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    if(TARGET Runes::Vulkan)
        target_link_libraries(runes-fractal-backend-tests PRIVATE Runes::Vulkan)
        target_compile_definitions(runes-fractal-backend-tests PRIVATE RUNES_TEST_VULKAN=1)
        runes_add_test(NAME runes.fractal.backends.vulkan LABEL gpu COMMAND runes-fractal-backend-tests --vulkan)
        runes_add_test(NAME runes.fractal.vulkan LABEL gpu COMMAND runes-fractal --benchmark --backend vulkan
            --width 65 --height 37 --iterations 32 --warmup 1 --frames 3)
        set_tests_properties(runes.fractal.backends.vulkan runes.fractal.vulkan
            PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    if(TARGET Runes::Metal)
        runes_add_test(NAME runes.fractal.backends.metal LABEL gpu COMMAND runes-fractal-backend-tests --metal)
        set_tests_properties(runes.fractal.backends.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    runes_add_test(NAME runes.fractal.interpreter LABEL host COMMAND runes-fractal --benchmark --backend interpreter
        --width 17 --height 19 --iterations 8 --warmup 1 --frames 2)
    set_tests_properties(runes.fractal.interpreter PROPERTIES TIMEOUT 60)
    if(TARGET Runes::Metal)
        runes_add_test(NAME runes.fractal.metal LABEL gpu COMMAND runes-fractal --benchmark --backend metal
            --width 65 --height 37 --iterations 32 --warmup 1 --frames 3)
        set_tests_properties(runes.fractal.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    runes_add_test(NAME runes.fractal.invalid_size LABEL host COMMAND runes-fractal --width 0)
    set_tests_properties(runes.fractal.invalid_size PROPERTIES WILL_FAIL TRUE TIMEOUT 10)
endif()

runes_add_compute_example(runes-seahorse fractal/seahorse.cpp)

if(RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    function(runes_add_image_example name source)
        runes_add_compute_example(runes-${name} ${source})
        target_link_libraries(runes-${name} PRIVATE Runes::DollarSyntax Runes::Debug)
        if(RUNES_BUILD_TESTS)
            foreach(backend IN ITEMS Interpreter CPU Vulkan Metal)
                if(TARGET Runes::${backend})
                    string(TOLOWER "${backend}" lower)
                    set(label host)
                    if(backend MATCHES "Vulkan|Metal")
                        set(label gpu)
                    endif()
                    set(test runes.example.${name}.${lower})
                    runes_add_test(NAME ${test} LABEL ${label}
                        COMMAND runes-${name} --backend ${lower} --width 16 --height 12 --spp 4)
                    set_tests_properties(${test} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
                endif()
            endforeach()
        endif()
    endfunction()
    runes_add_image_example(smallpt smallpt/smallpt.cpp)
    runes_add_image_example(nebula nebula/nebula.cpp)
endif()

if(RUNES_BUILD_TESTS)
    foreach(backend IN ITEMS Vulkan Metal)
        if(TARGET Runes::${backend})
            string(TOLOWER "${backend}" lower)
            foreach(example IN ITEMS autodiff-relief seahorse raster-knot ray-queries)
                if(TARGET runes-${example})
                    runes_add_test(NAME runes.example.${example}.${lower} LABEL gpu
                        COMMAND runes-${example} --backend ${lower} --width 160 --height 100
                            --out "${CMAKE_CURRENT_BINARY_DIR}/${example}-${lower}.ppm")
                    set_tests_properties(runes.example.${example}.${lower} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
                endif()
            endforeach()
        endif()
    endforeach()
endif()
