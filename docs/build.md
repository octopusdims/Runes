# Build and integration

[Manual index](README.md) · [Examples](examples.md)

## Requirements

- **CMake 3.25+** and **Threads** support.
- **C++23 compiler and standard library** supporting `std::expected`, concepts, and `std::source_location`.
- **Ninja** for all Linux and macOS presets.
- **macOS / Metal:** Xcode 26+ (older Apple SDKs gate `std::jthread` behind experimental flags), Objective-C++, and the Foundation, Metal, AppKit, and QuartzCore frameworks.
- **Windows / MSVC:** run CTest from a Visual Studio Developer shell so compile-fail and public-header tests inherit MSVC and Windows SDK include paths.
- **Linux (Vulkan / GUI):** X11 and Wayland client headers (`pkg-config`, `xrandr`, `xinerama`, `xcursor`, `xi`, `xkbcommon`, `wayland-protocols`, `wayland-scanner`).

## Quick configure with presets

Use a platform preset to get a reproducible standalone build in its own `build/<preset>` directory:

| Preset | Backends & components |
| --- | --- |
| `windows-native` / `linux-native` | Interpreter, Vulkan 1.3, Graphics, RayTracing, GUI |
| `macos-native` | Interpreter, Metal, Graphics, RayTracing, GUI |
| `windows-portable` / `linux-portable` / `macos-portable` | Interpreter only (no GPU SDK or window dependencies) |

```sh
cmake --preset windows-native
cmake --build --preset windows-native
ctest --preset windows-native
```

Test presets run the `host` label (tests that need neither a GPU nor a desktop session). For multi-config generators (Visual Studio, Xcode), pass `--config Release` to `cmake --build`/`cmake --install` and `-C Release` to `ctest`.

Debug builds (`CMAKE_BUILD_TYPE=Debug` / `--config Debug`) enable extra runtime diagnostics controlled by `NDEBUG`: AD consistency checks, LLVM IR verification, barrier-continuation checks, and Interpreter/CPU numeric-domain diagnostics (division by zero, signed overflow, out-of-range float-to-int casts, non-finite UVs). Public descriptor, bounds, and capability checks stay active in both Debug and Release.

## CMake options

| Option | Default | Effect |
| --- | --- | --- |
| `RUNES_ENABLE_VULKAN` | `OFF` | Build the Windows/Linux Vulkan 1.3 backend (requires `RUNES_ENABLE_CODEGEN_SPIRV`) |
| `RUNES_ENABLE_METAL` | `ON` on Apple, `OFF` elsewhere | Build the Metal backend (requires `RUNES_ENABLE_CODEGEN_MSL`) |
| `RUNES_ENABLE_CPU` | `OFF` | Build the LLVM 22 JIT backend (requires `LLVM_DIR`) |
| `RUNES_ENABLE_GRAPHICS` | `ON` | Build portable raster APIs; native execution requires Metal or Vulkan |
| `RUNES_ENABLE_RAYTRACING` | `ON` | Build triangle, B-spline curve, and TLAS ray-query support |
| `RUNES_ENABLE_GUI` | `OFF` | Build the portable `Runes::GUI` window component using GLFW 3.4 |
| `RUNES_ENABLE_CODEGEN_MSL` | `ON` | Build offline compute (and graphics) MSL code generation |
| `RUNES_ENABLE_CODEGEN_SPIRV` | Follows `RUNES_ENABLE_VULKAN` | Build offline SPIR-V generation via SPIRV-Tools (works without Vulkan SDK) |
| `RUNES_ENABLE_AUTODIFF` | `OFF` | Build optional first-order Callable differentiation (`Runes::Autodiff`) |
| `RUNES_ENABLE_ALGORITHMS` | `OFF` | Build optional batch `map`/`gather`/`reduce_*` (`Runes::Algorithms`) |
| `RUNES_ENABLE_NATIVE_INTEROP` | `OFF` | Build Metal/Vulkan buffer and timeline-signal interop adapters |
| `RUNES_ENABLE_LINT` | `OFF` | Register the `runes-lint` Clang AST check target (needs Python 3.9+ and `clang-query`) |
| `RUNES_FETCH_DEPENDENCIES` | `ON` | Download missing pinned optional dependencies automatically |
| `RUNES_BUILD_TESTS` | `ON` | Register the CTest suite |
| `RUNES_BUILD_EXAMPLES` | `ON` | Build executables under `examples/` |
| `RUNES_BUILD_WINDOW_EXAMPLE` | `OFF` | Add native GLFW/Cocoa window support to `runes-fractal` |
| `RUNES_BUILD_BENCHMARKS` | `OFF` | Build hash, DSL cost, interpreter dispatch, and algorithm benchmarks |

CMake probes compiler support for `$` identifiers into `RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS`. Portable builders (`if_`, `for_`, `return_`) always work; linking `Runes::DollarSyntax` enables `$if`/`$for`/`$return` and adds `/Zc:preprocessor` on MSVC.

## Backend and optional dependencies

### Vulkan and GUI

With `RUNES_ENABLE_VULKAN=ON` or `RUNES_ENABLE_GUI=ON`, Runes looks for installed packages first (`VulkanHeaders`, `volk`, `VulkanMemoryAllocator`, `SPIRV-Tools` providing `SPIRV-Tools-static`, and `glfw3`) and falls back to pinned SHA-256-verified downloads when `RUNES_FETCH_DEPENDENCIES=ON`. Building SPIRV-Tools from source also requires Python 3.

| Dependency | Version | Pinned revision | License |
| --- | --- | --- | --- |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | vulkan-sdk-1.4.341.0 | `b5c8f996196ba4aa6d8f97e52b5d3b6e70f7e4e2` | Apache-2.0 / MIT |
| [volk](https://github.com/zeux/volk) | vulkan-sdk-1.4.341.0 | `d979819fd03de3a7606d6e23d6ff4968942599da` | MIT |
| [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | v3.3.0 | `1d8f600fd424278486eade7ed3e877c99f0846b1` | MIT |
| [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers) | vulkan-sdk-1.4.341.0 | `04f10f650d514df88b76d25e83db360142c7b174` | MIT |
| [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | vulkan-sdk-1.4.341.0 | `fbe4f3ad913c44fe8700545f8ffe35d1382b7093` | Apache-2.0 |
| [GLFW](https://github.com/glfw/glfw) | 3.4 | `7b6aead9fb88b3623e3b3725ebb42670cbe4c579` | zlib/libpng |

Third-party license texts live in `third_party/licenses/` and install to `share/doc/Runes/licenses/`. Vulkan loads the runtime loader dynamically via `volk` rather than linking a system loader library.

For offline builds, pass `-DRUNES_FETCH_DEPENDENCIES=OFF` and point to local checkouts with `-DFETCHCONTENT_SOURCE_DIR_<NAME>=/path` (`GLFW`, `VULKANHEADERS`, `VOLK`, `VULKANMEMORYALLOCATOR`, `SPIRV-HEADERS`, `SPIRV-TOOLS`). Embedders can also set `RUNES_FETCH_OPTION_NAME` to customize missing-dependency diagnostics with their own top-level option name.

### LLVM CPU dependencies

This example enables the LLVM 22.x CPU JIT and disables ray tracing so you can build without Embree.

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_ENABLE_CPU=ON \
  -DRUNES_ENABLE_RAYTRACING=OFF \
  -DLLVM_DIR=/path/to/llvm/lib/cmake/llvm
```

- **Windows MSVC CRT:** match your LLVM build's runtime library. Official LLVM 22.1.8 Windows archives use the static release CRT, so configure Release with `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`. If LLVM's CMake config points to a stale DIA SDK path, Runes relocates it from the active Visual Studio installation; with Ninja you can pass `-DRUNES_DIAGUIDS_LIBRARY=/path/to/diaguids.lib`.
- **CPU ray tracing** is enabled by default for the LLVM backend and requires Embree 4.4+. To use it, change the example to `-DRUNES_ENABLE_RAYTRACING=ON` and add `-DCMAKE_PREFIX_PATH=/path/to/embree`. Build Embree with triangle geometry, instances, curves, and ray masks enabled, backface culling off, and the same MSVC CRT as LLVM (`EMBREE_STATIC_LIB=ON`, `CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`, `EMBREE_TASKING_SYSTEM=INTERNAL` avoids TBB). Neither LLVM nor Embree is downloaded by `RUNES_FETCH_DEPENDENCIES`.

### GUI component

`RUNES_ENABLE_GUI=ON` builds `Runes::GUI` independently of examples, graphics, and GPU backends. Windows software presentation links GDI; Linux consumers need X11 and `wayland-client` development libraries.

```cmake
find_package(Runes 0.3 REQUIRED COMPONENTS GUI Vulkan)
target_link_libraries(my-app PRIVATE Runes::GUI Runes::Vulkan)
```

## Components

Every component below is exported as `Runes::<Name>` for both `find_package(Runes)` and `add_subdirectory`.

| Component | Entry header | Depends on / purpose |
| --- | --- | --- |
| `Core` | `runes/core.hpp`, `runes/struct.hpp`, `runes/math/host.hpp` | Host types, canonical layouts, math, errors, version |
| `AST` | `runes/ast/function.hpp` | `Core`; source functions, calls, Tile graphs |
| `IR` | `runes/ir.hpp` | `Core`; executable IR, validation, optimization, structural hashing |
| `ASTToIR` | `runes/ir/translators/ast2ir.hpp` | `AST`, `IR`; symbolic entry layout and call lowering |
| `DSL` | `runes/dsl.hpp` | `AST`; C++ recording and resource lease sidecars |
| `Compiler` | `runes/compiler.hpp` | `ASTToIR`, `IR`; resource-free entry preparation and stage linking |
| `Runtime` | `runes/runtime.hpp` | `DSL`, `Compiler`, `Threads`; devices, resources, commands, streams |
| `Interpreter` | `runes/backends/interpreter.hpp` | `Runtime`; deterministic CPU interpreter |
| `CPU` | `runes/backends/cpu.hpp` | `Runtime`, LLVM 22 (+ optional Embree) |
| `Metal` | `runes/backends/metal.hpp` | `Runtime`, `CodegenMSL`, Apple frameworks (+ optional Graphics/RayTracing) |
| `Vulkan` | `runes/backends/vulkan.hpp` | `Runtime`, `CodegenSPIRV`, `volk`, VMA (+ optional Graphics/RayTracing) |
| `CodegenMSL` | `runes/codegen/msl.hpp` | `IR`; offline compute MSL generation |
| `CodegenMSLGraphics` | `runes/codegen/msl_graphics.hpp` | `Compiler`, `CodegenMSL`; offline raster MSL generation |
| `CodegenSPIRV` | `runes/codegen/spirv.hpp` | `IR`, SPIRV-Tools; offline SPIR-V generation and validation |
| `Graphics` | `runes/graphics.hpp` | `Runtime`; portable raster recording and extension discovery |
| `RayTracing` | `runes/raytracing.hpp` | `Runtime`; triangle/B-spline meshes and TLAS acceleration structures |
| `GUI` | `runes/gui/window.hpp` | `Runtime`, GLFW 3.4; portable window and software presenter |
| `Debug` | `runes/debug.hpp` | `Runtime` + enabled codegen targets; artifact export, trace, `debug_print` |
| `Autodiff` | `runes/autodiff.hpp` | `DSL`; optional first-order JVP/VJP/grad for pure Callables |
| `Algorithms` | `runes/algorithms.hpp` | `Runtime`; optional prepared batch `map`/`gather`/`reduce_*` |
| `NativeInterop` | `runes/interop/common.hpp` | `Runtime`; common native buffer/signal lease types |
| `MetalInterop` / `VulkanInterop` | `runes/interop/{metal,vulkan}.hpp` | Matching backend + `NativeInterop` |
| `DollarSyntax` | `runes/dsl/sugar.hpp` | `DSL`; optional `$if`/`$for`/`$return` macros |

Linking one backend never pulls in another (for instance, `Runes::Metal` does not link `Runes::Interpreter`, and `Runes::Graphics` never links a GPU backend implicitly).

## Installation and consumers

Pass `build/<preset>` to `cmake --install` for a preset build, or the directory you passed to `-B` for a manual build. The following PowerShell command installs the `windows-native` build from the quick start.

```powershell
cmake --install build/windows-native --config Release --prefix "$PWD/build/install"
```

Using `GNUInstallDirs`, installation lays out:

```text
<prefix>/
  include/runes/           Public headers
  lib/                     Static libraries
  lib/cmake/Runes/         RunesConfig.cmake and per-component target files
  share/doc/Runes/         README.md, LICENSE, licenses/, and docs/
```

Examples and tests are source-checkout targets and are not installed.

`RunesConfig.cmake` imports only the components you request plus their transitive dependencies—requesting `COMPONENTS Core` or `Interpreter` never searches for Vulkan or GLFW even if the prefix includes them. Use `OPTIONAL_COMPONENTS Vulkan` to detect optional backends gracefully. Package compatibility follows CMake's `SameMinorVersion` policy for `0.3.0`.

## Running tests and validation

Tests are tagged with three CTest labels:

| Label | Command | Scope |
| --- | --- | --- |
| `host` | `ctest --test-dir build -L host --output-on-failure` | Core DSL, IR, math, structs, autodiff, algorithms, interpreter, CPU, offline codegen, compile-fail, public-header, boundary, and host examples |
| `gpu` | `ctest --test-dir build -L gpu --output-on-failure` | Vulkan/Metal compute, raster, ray tracing, B-spline curves, presentation, and window tests (exit code `77` marks skipped when no hardware/display is present) |
| `extended` | `ctest --test-dir build -L extended --output-on-failure` | End-to-end `cmake --install` + external `find_package(Runes)` consumer matrix (`runes.install_consumer`) |

Useful targeted runs:

```sh
# DSL semantics across all enabled backends
ctest --test-dir build --output-on-failure \
  -R '^runes\.(dsl_value|math|bit|dsl_control_flow|callable|capture|resource_arguments)(\.|$)'

# LLVM CPU suite
ctest --test-dir build -C Release -R 'runes\.(cpu$|.*\.cpu$)' --output-on-failure
```

### Vulkan validation

Enable Vulkan validation layers (including synchronization validation) when running GPU tests; CTest fails automatically on validation layer errors:

```sh
RUNES_VULKAN_VALIDATION=1 VK_LAYER_VALIDATE_SYNC=1 \
  ctest --test-dir build -L gpu --output-on-failure
```

On older Vulkan SDK layers, set `VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` instead of `VK_LAYER_VALIDATE_SYNC=1`.

### Metal validation

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  ctest --test-dir build --output-on-failure \
  -R '(^runes\.(metal|graphics|graphics_validation|ray_ir)$|\.metal($|\.))'
```

### Headless Linux GUI tests

To validate `Runes::GUI` and CPU software presentation on Linux without a GPU or desktop session (requires `Xvfb` and `weston`):

```sh
python3 tests/gui/software_window_linux.py \
  --window-test build/tests/runes-window-tests \
  --cpu-test build/tests/runes-cpu-window-tests \
  --log-directory out/software-window
```
