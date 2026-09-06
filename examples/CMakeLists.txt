function(runes_add_example name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE Runes::Interpreter)
endfunction()

runes_add_example(runes-recording 01_recording.cpp)
target_link_libraries(runes-recording PRIVATE Runes::CodegenMSL)
runes_add_example(runes-simt 03_simt.cpp)
runes_add_example(runes-command-system 05_command_system.cpp)
runes_add_example(runes-streams 07_streams.cpp)
if(TARGET Runes::Metal)
    target_link_libraries(runes-streams PRIVATE Runes::Metal)
    target_compile_definitions(runes-streams PRIVATE RUNES_EXAMPLE_METAL=1)
endif()

if(RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS)
    add_executable(runes-control-flow 02_control_flow.cpp)
    target_link_libraries(runes-control-flow PRIVATE
        Runes::Interpreter
        Runes::DollarSyntax)
endif()

if(TARGET Runes::Metal)
    add_executable(runes-metal-compute 04_metal_compute.cpp)
    target_link_libraries(runes-metal-compute PRIVATE Runes::Metal)

endif()

add_library(runes-fractal-renderer STATIC fractal/fractal.cpp)
target_link_libraries(runes-fractal-renderer PUBLIC Runes::Runtime)
add_executable(runes-fractal 08_fractal.cpp)
target_link_libraries(runes-fractal PRIVATE runes-fractal-renderer Runes::Interpreter)
if(TARGET Runes::Metal)
    target_link_libraries(runes-fractal PRIVATE Runes::Metal)
    target_compile_definitions(runes-fractal PRIVATE RUNES_EXAMPLE_METAL=1)
    if(RUNES_BUILD_WINDOW_EXAMPLE)
        target_sources(runes-fractal PRIVATE platform/cocoa_fractal_window.mm)
        target_compile_definitions(runes-fractal PRIVATE RUNES_EXAMPLE_WINDOW=1)
        target_compile_options(runes-fractal PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(runes-fractal PRIVATE "-framework AppKit")
        set_target_properties(runes-fractal PROPERTIES
            MACOSX_BUNDLE TRUE
            MACOSX_BUNDLE_GUI_IDENTIFIER org.runes.fractal
            MACOSX_BUNDLE_BUNDLE_NAME "Runes Fractal")
    endif()
endif()
if(RUNES_BUILD_TESTS)
    add_executable(runes-fractal-backend-tests ../tests/fractal_backend_tests.cpp)
    target_link_libraries(runes-fractal-backend-tests PRIVATE runes-fractal-renderer Runes::Interpreter)
    if(TARGET Runes::Metal)
        target_link_libraries(runes-fractal-backend-tests PRIVATE Runes::Metal)
        target_compile_definitions(runes-fractal-backend-tests PRIVATE RUNES_TEST_METAL=1)
    endif()
    add_test(NAME runes.fractal.backends COMMAND runes-fractal-backend-tests)
    set_tests_properties(runes.fractal.backends PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_test(NAME runes.fractal.interpreter COMMAND runes-fractal --benchmark --backend interpreter
        --width 17 --height 19 --iterations 8 --warmup 1 --frames 2)
    set_tests_properties(runes.fractal.interpreter PROPERTIES TIMEOUT 60)
    if(TARGET Runes::Metal)
        add_test(NAME runes.fractal.metal COMMAND runes-fractal --benchmark --backend metal
            --width 65 --height 37 --iterations 32 --warmup 1 --frames 3)
        set_tests_properties(runes.fractal.metal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endif()
    add_test(NAME runes.fractal.invalid_size COMMAND runes-fractal --width 0)
    set_tests_properties(runes.fractal.invalid_size PROPERTIES WILL_FAIL TRUE TIMEOUT 10)
endif()

if(TARGET Runes::Graphics)
    add_executable(runes-offscreen-triangle 06_offscreen_triangle.cpp)
    target_link_libraries(runes-offscreen-triangle PRIVATE Runes::Graphics)

    if(APPLE AND RUNES_BUILD_WINDOW_EXAMPLE)
        add_executable(runes-cametal-layer 06_cametal_layer.mm)
        target_link_libraries(runes-cametal-layer PRIVATE
            Runes::Graphics
            "-framework AppKit"
            "-framework QuartzCore"
            "-framework Metal")
        target_compile_options(runes-cametal-layer PRIVATE -fobjc-arc)
    endif()
endif()
