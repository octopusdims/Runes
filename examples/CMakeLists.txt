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
    target_link_libraries(${name} PRIVATE Runes::Interpreter)
    runes_link_compute_backends(${name})
endfunction()

# 01: First self-contained compute program
runes_add_compute_example(runes-hello-compute 01_hello_compute.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.hello_compute LABEL host COMMAND runes-hello-compute --backend interpreter)
endif()

# 02: Device control flow & optional DollarSyntax (checked by runes-lint)
if(RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    add_executable(runes-control-flow 02_control_flow.cpp)
    target_link_libraries(runes-control-flow PRIVATE
        Runes::Interpreter
        Runes::DollarSyntax)
    if(RUNES_BUILD_TESTS)
        runes_add_test(NAME runes.control_flow.example LABEL host COMMAND runes-control-flow)
    endif()
endif()

# 03: Registered structs, binding groups, immutable buffers, Callables, DispatchTable
runes_add_compute_example(runes-structs-dispatch 03_structs_and_dispatch.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.structs_dispatch LABEL host COMMAND runes-structs-dispatch --backend interpreter)
endif()

# 04: Threadgroup shared memory tree reduction & workgroup histogram
runes_add_compute_example(runes-shared-memory 04_shared_memory_and_reduction.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.shared_memory LABEL host COMMAND runes-shared-memory --backend interpreter)
endif()

# 05: Multi-stream events, UnboundShader rebinding, profiling intervals, async readback
runes_add_compute_example(runes-streams-profiling 05_streams_and_profiling.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.streams_profiling LABEL host COMMAND runes-streams-profiling --backend interpreter)
endif()

# 06: Mipmaps, explicit dynamic LOD, and TextureTable guarded indexing
runes_add_compute_example(runes-textures-mipmaps 06_textures_and_mipmaps.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.textures_mipmaps LABEL host COMMAND runes-textures-mipmaps --backend interpreter)
endif()

# 07: Structured raster pipeline with depth testing
if(TARGET Runes::Graphics)
    add_executable(runes-offscreen-raster 07_offscreen_raster.cpp)
    target_link_libraries(runes-offscreen-raster PRIVATE Runes::Graphics Runes::Interpreter)
    foreach(backend IN ITEMS Vulkan Metal)
        if(TARGET Runes::${backend})
            string(TOUPPER "${backend}" upper)
            string(TOLOWER "${backend}" lower)
            target_link_libraries(runes-offscreen-raster PRIVATE Runes::${backend})
            target_compile_definitions(runes-offscreen-raster PRIVATE RUNES_EXAMPLE_${upper}=1)
            if(RUNES_BUILD_TESTS)
                runes_add_test(NAME runes.example.offscreen_raster.${lower} LABEL gpu
                    COMMAND runes-offscreen-raster --backend ${lower})
                set_tests_properties(runes.example.offscreen_raster.${lower}
                    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
            endif()
        endif()
    endforeach()
endif()

# 08: Mandelbrot renderer (headless benchmark & optional native window)
add_library(runes-fractal-renderer STATIC fractal/fractal.cpp)
target_link_libraries(runes-fractal-renderer PUBLIC Runes::Runtime)
add_executable(runes-fractal 08_fractal.cpp)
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

# 09: Reusable reduction workload
runes_add_compute_example(runes-reduction 09_reduction.cpp)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.example.reduction LABEL host COMMAND runes-reduction --backend interpreter --count 513)
endif()

# 10: Callable automatic differentiation + Algorithms batch execution
if(TARGET Runes::Autodiff AND TARGET Runes::Algorithms)
    runes_add_compute_example(runes-callable-autodiff 10_callable_autodiff.cpp)
    target_link_libraries(runes-callable-autodiff PRIVATE Runes::Autodiff Runes::Algorithms)
    if(RUNES_BUILD_TESTS)
        runes_add_test(NAME runes.callable_math.example LABEL host
            COMMAND runes-callable-autodiff --backend interpreter)
    endif()
endif()

# 11: Compute -> raster -> compute shared resource contracts
if(TARGET Runes::Graphics)
    add_executable(runes-shared-resources 11_shared_resources.cpp)
    target_link_libraries(runes-shared-resources PRIVATE Runes::Graphics Runes::Interpreter)
    foreach(backend IN ITEMS Vulkan Metal)
        if(TARGET Runes::${backend})
            string(TOUPPER "${backend}" upper)
            string(TOLOWER "${backend}" lower)
            target_link_libraries(runes-shared-resources PRIVATE Runes::${backend})
            target_compile_definitions(runes-shared-resources PRIVATE RUNES_EXAMPLE_${upper}=1)
            if(RUNES_BUILD_TESTS)
                runes_add_test(NAME runes.shared_resources.${lower} LABEL gpu COMMAND runes-shared-resources ${lower})
                set_tests_properties(runes.shared_resources.${lower} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
            endif()
        endif()
    endforeach()
endif()

# 12: Self-contained Runes::Debug export, lane trace, and device print
add_executable(runes-debug 12_debug.cpp)
target_link_libraries(runes-debug PRIVATE Runes::Interpreter Runes::Debug)
if(RUNES_BUILD_TESTS)
    runes_add_test(NAME runes.debug.example LABEL host COMMAND runes-debug "${CMAKE_CURRENT_BINARY_DIR}/debug-output")
endif()

# 13: Portable Runes::GUI compute presentation window
if(TARGET Runes::GUI)
    runes_add_compute_example(runes-portable-window 13_portable_window.cpp)
    target_link_libraries(runes-portable-window PRIVATE Runes::GUI)
endif()
