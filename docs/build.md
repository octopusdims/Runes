# Build and integration

[Manual index](README.md)

## Requirements

- CMake 3.25 or newer.
- A C++23 compiler and standard library with `std::expected`, concepts, and
  `std::source_location`. A C++23 language flag alone does not guarantee the
  required library facilities.
- System thread support, discovered through CMake's `Threads` package.
- For Metal: an Apple platform, an Objective-C++ compiler, the Foundation,
  Metal, AppKit, and QuartzCore frameworks used by this implementation, and a
  Metal-capable device for execution. The current native window integration is
  macOS Cocoa.

Missing optional dependencies are downloaded from pinned, SHA256-verified sources
by default. `RUNES_FETCH_DEPENDENCIES=OFF` permits only installed or cached sources.
Vulkan requires Vulkan-Headers, volk, VMA and SPIRV-Tools; see [Vulkan dependencies](build.md#vulkan-dependencies).
Backends are independently linked. MSL text generation can be used
without an Apple SDK or an active GPU.

## Configure and build

Run these commands in a source checkout:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

For a portable interpreter configuration:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_ENABLE_METAL=OFF -DRUNES_ENABLE_GRAPHICS=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Use separate build directories for different configurations. With a
multi-configuration generator, select a configuration with `--config Release`
for build/install and `-C Release` for CTest instead of relying on
`CMAKE_BUILD_TYPE`.

Debug builds enable internal AD consistency assertions, LLVM IR verification,
CPU and Interpreter numeric-domain diagnostics, and barrier-continuation checks.
Configure with `-DCMAKE_BUILD_TYPE=Debug`, or use `--config Debug` with a
multi-configuration generator. These checks follow `NDEBUG` and are absent from
Release builds.
Public descriptor, type, capability, and dispatch validation remains enabled
in every configuration; see the [CPU numeric contract](backends.md#llvm-cpu-backend).

With MSVC, run CTest from a Visual Studio Developer Command Prompt for the
configured architecture. The compile-fail and public-header tests invoke the
compiler directly and need the toolchain's standard-library and Windows SDK
include paths in the environment.

## Vulkan dependencies

Vulkan is opt-in; automatic downloads of missing dependencies default to ON:

```sh
cmake -S . -B build-vk -DRUNES_ENABLE_VULKAN=ON
cmake --build build-vk --parallel 2
```

This configuration finds installed CMake packages `VulkanHeaders`, `volk`,
`VulkanMemoryAllocator`, and `SPIRV-Tools`. Add their prefixes to `CMAKE_PREFIX_PATH`
when necessary. SPIRV-Tools must provide `SPIRV-Tools-static`. A Vulkan loader and
driver are required at runtime, rather than a link-time dependency on a loader library.
Linux development builds also need the X11 and Wayland client headers and pkg-config.

With `-DRUNES_FETCH_DEPENDENCIES=ON`, missing packages are downloaded from immutable
upstream revisions. Building SPIRV-Tools also needs Python 3 and SPIRV-Headers.
Installed packages take precedence over downloads.
Window examples require `RUNES_BUILD_WINDOW_EXAMPLE=ON`; portable Window
component tests require `RUNES_ENABLE_GUI=ON`. Both use GLFW 3.4.
On Linux, its X11/Wayland builds additionally need xrandr, xinerama, xcursor, xi,
xkbcommon, wayland-protocols and wayland-scanner development packages.

| Dependency | Release | Pinned commit | License |
| --- | --- | --- | --- |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | vulkan-sdk-1.4.341.0 | `b5c8f996196ba4aa6d8f97e52b5d3b6e70f7e4e2` | Apache-2.0 / MIT |
| [volk](https://github.com/zeux/volk) | vulkan-sdk-1.4.341.0 | `d979819fd03de3a7606d6e23d6ff4968942599da` | MIT |
| [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | v3.3.0 | `1d8f600fd424278486eade7ed3e877c99f0846b1` | MIT |
| [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers) | vulkan-sdk-1.4.341.0 | `04f10f650d514df88b76d25e83db360142c7b174` | MIT |
| [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | vulkan-sdk-1.4.341.0 | `fbe4f3ad913c44fe8700545f8ffe35d1382b7093` | Apache-2.0 |
| [GLFW](https://github.com/glfw/glfw) | 3.4 | `7b6aead9fb88b3623e3b3725ebb42670cbe4c579` | zlib/libpng |

License notices are retained in `third_party/licenses` and installed under
`share/doc/Runes/licenses`. Vulkan-disabled configurations do not discover or fetch
any Vulkan dependencies. Graphics can be disabled independently, including when
building Vulkan presentation and the fractal window.

## LLVM CPU dependencies

Configure with `RUNES_ENABLE_CPU=ON` and `LLVM_DIR` pointing to the CMake
package directory of LLVM 22.x. Link `Runes::CPU` and include `<runes/backends/cpu.hpp>`.
The backend is independent of Vulkan, Metal, graphics, and the Interpreter.

On Windows, use the same MSVC runtime as the LLVM distribution. The official
22.1.8 development archive uses the static release CRT; configure Release
with `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`. For distributions with a
stale DIA library path, Runes searches the selected Visual Studio DIA SDK;
`RUNES_DIAGUIDS_LIBRARY` can explicitly select the installed library. This
relocation also applies to Clang's GNU-style driver targeting the Windows
MSVC ABI. With Ninja, pass the installed DIA library explicitly when neither
the generator nor `VSINSTALLDIR` identifies a Visual Studio instance.

CPU ray tracing requires an installed Embree 4.4 or newer 4.x package:

```sh
cmake -S . -B build-embree -DRUNES_ENABLE_CPU=ON \
  -DRUNES_ENABLE_RAYTRACING=ON \
  -DLLVM_DIR=/path/to/llvm/lib/cmake/llvm \
  -DCMAKE_PREFIX_PATH=/path/to/embree
```

Embree owns CPU BLAS/TLAS construction and traversal. It must enable
triangle geometry, instances and ray masks, with backface culling disabled.
Use the same MSVC CRT as LLVM and Runes; a source build with
`EMBREE_STATIC_LIB=ON`, `CMAKE_POLICY_DEFAULT_CMP0091=NEW` and
`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` matches the official LLVM 22.1.8
Release archive. Embree's `INTERNAL` tasking system can be used without TBB.
Disable its tutorials, ISPC and SYCL support when building only the CPU library.
Embree is discovered only for CPU ray tracing and is a private link dependency.
An installed consumer linking `Runes::CPU` also needs that Embree package;
Core, Runtime and GUI consumers remain independent of it. Embree is installed
separately, like LLVM, and is not fetched by `RUNES_FETCH_DEPENDENCIES`.
With `RUNES_ENABLE_RAYTRACING=OFF`, a compute-only CPU build requires no Embree.

## CMake options

These are the project-defined build options:

| Option | Default | Effect |
| --- | --- | --- |
| `RUNES_ENABLE_CPU` | `OFF` | Build the LLVM 22 JIT backend; requires `LLVM_DIR` |
| `RUNES_ENABLE_AUTODIFF` | `OFF` | Build pure Callable JVP, VJP and gradient transforms over DSL |
| `RUNES_ENABLE_ALGORITHMS` | `OFF` | Export explicit prepared batch map, gather and reductions over Runtime |
| `RUNES_ENABLE_NATIVE_INTEROP` | `OFF` | Build common native buffer contracts and adapters for enabled Metal/Vulkan backends |
| `RUNES_ENABLE_METAL` | `ON` on Apple; `OFF` elsewhere | Build the Metal backend; enabling it on a non-Apple platform is a configuration error |
| `RUNES_ENABLE_GRAPHICS` | `ON` | Build portable raster interfaces; native execution needs Metal or Vulkan |
| `RUNES_ENABLE_RAYTRACING` | `ON` | Build static triangle, B-spline and instance resources; execution needs CPU/Embree, Vulkan or supported Metal ray queries |
| `RUNES_ENABLE_VULKAN` | `OFF` | Build the Windows/Linux Vulkan 1.3 backend; requires CodegenSPIRV |
| `RUNES_ENABLE_CODEGEN_MSL` | `ON` | Build offline MSL generation and, with Graphics enabled, graphics MSL generation |
| `RUNES_ENABLE_CODEGEN_SPIRV` | Initial Vulkan option | Build offline SPIR-V generation; requires SPIRV-Tools, independently of Vulkan SDK packages |
| `RUNES_ENABLE_GUI` | `OFF` | Build the portable GUI component with GLFW 3.4, independently of examples and backends |
| `RUNES_FETCH_DEPENDENCIES` | `ON` | Download pinned missing optional dependencies |
| `RUNES_BUILD_TESTS` | `ON` | Register the library's CTest suite |
| `RUNES_BUILD_EXAMPLES` | `ON` | Build the example targets; also enables fractal tests when tests are on |
| `RUNES_BUILD_BENCHMARKS` | `OFF` | Build hash, DSL cost, interpreter dispatch and enabled Algorithms benchmarks, independently of examples |
| `RUNES_BUILD_WINDOW_EXAMPLE` | `OFF` | Enable native window examples when examples and their platform/module requirements are enabled |

Graphics can be enabled without a native backend for shader recording and offline
MSL emission. Native raster needs Metal or Vulkan. The fractal window requires a
native backend and the window option, independently of Graphics.
See [example target conditions](examples.md#targets).

CMake probes `$` identifier support in
`RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS`. This is a detected compiler
property, not a feature switch to force on. Portable DSL builders are always
available. DollarSyntax adds the opt-in definitions, the Clang warning option,
and MSVC's `/Zc:preprocessor` for its `__VA_OPT__` macros; its header diagnoses
unsupported compilers. The control-flow example
and DollarSyntax execution tests are conditional on the probe.

## GUI component

`RUNES_ENABLE_GUI=ON` builds the optional `Runes::GUI` component using
GLFW 3.4, independently of examples, graphics and native backends. Install GLFW
or keep `RUNES_FETCH_DEPENDENCIES=ON`. Fetched GLFW is installed with
Runes; an external GLFW installation must remain discoverable by consumers.
Windows software presentation links GDI. Linux Window builds and installed
consumers also require pkg-config, X11 and wayland-client development libraries.

```cmake
find_package(Runes REQUIRED COMPONENTS GUI Metal)
target_link_libraries(my-app PRIVATE Runes::GUI Runes::Metal)
```

## Components

Every component below is exported as `Runes::<component>` and can be requested
with `find_package`. The matching build option controls optional components.

| Component | Header entry | Library dependencies and purpose |
| --- | --- | --- |
| `Core` | `runes/core.hpp`, `runes/struct.hpp`, `runes/math/host.hpp` | Host types/layouts/math, errors and version |
| `IR` | `runes/ir.hpp` | Core; executable representation, validation, optimization and hashing |
| `AST` | `runes/ast/function.hpp` | Core; independent source functions and validation |
| `ASTToIR` | `runes/ir/translators/ast2ir.hpp` | AST and IR; symbolic entry layouts and executable lowering |
| `DSL` | `runes/dsl.hpp` | AST; C++ recording and resource lease sidecars |
| `Compiler` | `runes/compiler.hpp` | ASTToIR and IR; resource-free preparation and stage linking |
| `Runtime` | `runes/runtime.hpp` | DSL, Compiler and Threads; resources, compilation and submission |
| `CodegenMSL` | `runes/codegen/msl.hpp` | IR; offline MSL generation |
| `CodegenSPIRV` | `runes/codegen/spirv.hpp` | IR and SPIRV-Tools; offline SPIR-V generation |
| `Graphics` | `runes/graphics.hpp` | Runtime; portable raster recording, validation and extension discovery |
| `CodegenMSLGraphics` | `runes/codegen/msl_graphics.hpp` | Compiler and CodegenMSL; offline graphics MSL |
| `Interpreter` | `runes/backends/interpreter.hpp` | Runtime; deterministic execution |
| `Debug` | `runes/debug.hpp` | Runtime and enabled offline generators for [diagnostics and device printing](debugging.md) |
| `CPU` | `runes/backends/cpu.hpp` | Runtime and LLVM 22; optional Embree ray tracing |
| `Metal` | `runes/backends/metal.hpp` | Runtime, CodegenMSL, Apple frameworks; optional Graphics/CodegenMSLGraphics and RayTracing |
| `Vulkan` | `runes/backends/vulkan.hpp` | Runtime, CodegenSPIRV, volk and VMA; optional Graphics and RayTracing |
| `Autodiff` | `runes/autodiff.hpp` | DSL; optional first-order transforms for pure Callables |
| `Algorithms` | `runes/algorithms.hpp` | Runtime; optional batch algorithms |
| `NativeInterop` | `runes/interop/common.hpp` | Runtime; common native buffer contracts |
| `MetalInterop` / `VulkanInterop` | `runes/interop/metal.hpp` / `runes/interop/vulkan.hpp` | Matching backend and NativeInterop; VulkanHeaders for VulkanInterop |
| `GUI` | `runes/gui/window.hpp` | Runtime and GLFW |
| `RayTracing` | `runes/raytracing.hpp` | Runtime; meshes and instances on an existing compute device |
| `DollarSyntax` | `runes/dsl/sugar.hpp` | DSL; optional `$` macros |

`RUNES_ENABLE_CODEGEN_MSL` defaults to ON. `RUNES_ENABLE_CODEGEN_SPIRV`
defaults to the Vulkan option when first configured. Metal requires MSL and
Vulkan requires SPIR-V; explicitly disabling a required generator is a configuration
error. SPIR-V can be built with Vulkan disabled, without VulkanHeaders, volk or VMA.
The recording conformance suites that assert MSL output require CodegenMSL;
independent IR, Runtime, public-header, compile-fail and package checks remain
available when it is disabled.

Linking Metal does not link Interpreter. Standard DSL and runtime entry points
do not include the sugar header. C++23 and public include directories propagate
from Core through the exported targets. Core, IR and DSL are independent libraries.
For an in-tree dependency, `add_subdirectory` exposes the same target names.

Private source splits do not add components or change their dependencies.
The CPU compiler and lowering translation units both use LLVM's RTTI setting;
that source-level option does not disable RTTI in the CPU runtime, which uses
`dynamic_cast` for concrete resource validation.

## Installation

```sh
cmake --install build --prefix "$PWD/build/install"
```

Installation uses GNUInstallDirs, including its configurable library/include
locations. With their usual defaults, it produces:

```text
<prefix>/
  include/runes/             headers
  lib/                      libraries
  lib/cmake/Runes/           package configuration and exported targets
  share/doc/Runes/
    README.md
    LICENSE
    docs/                   this manual
```

Examples and tests are source-checkout targets; their executables and source
files are not installed. A fresh prefix is useful when inspecting packaging:
`cmake --install` does not remove obsolete files from an older installation.

## Consumer projects

The [project README](../README.md#install-and-integrate) provides a complete
Interpreter consumer. A Metal consumer uses:

```cmake
find_package(Runes 0.3 REQUIRED COMPONENTS Metal)
target_link_libraries(app PRIVATE Runes::Metal)
```

The `app` target must already exist. Set `CMAKE_PREFIX_PATH` to the installation
prefix when configuring the consumer. Requesting a required component absent
from that install makes `find_package` fail. To use optional sugar, request and
link `Runes::DollarSyntax` as well as the execution backend, and explicitly
include `runes/dsl/sugar.hpp`.

`RunesConfig.cmake` imports one export file per requested component, followed by
its transitive dependencies. `COMPONENTS Core` does not discover Threads or GPU
packages, even when the installation includes Vulkan. Interpreter and Graphics
also work without a GPU SDK. Use `OPTIONAL_COMPONENTS Vulkan` to probe native support
without failing an otherwise usable portable package. Omitting the component list
preserves the original behavior of requesting every installed component.

For a custom graphics backend, request Graphics and the backend's own target,
then call `graphics::create_device(compute_device)`. Graphics never chooses or links
a native backend implicitly.

Version compatibility follows CMake's `SameMinorVersion` rule for version 0.3.0.
The package rejects requests for older minor versions.

## Verification

Run the existing suite with `ctest --test-dir build --output-on-failure`.
The suite covers the following contracts:

| Test group | Coverage |
| --- | --- |
| `runes.core`, `runes.regressions`, `runes.dollar_syntax` | Recording, interpreter semantics, numeric/layout regressions and optional syntax |
| `runes.dsl_value`, `runes.dsl_control_flow`, backend variants | Value snapshots, independent variable copies, predicate execution and frozen loop bounds |
| `runes.variable`, `runes.struct_value`, `runes.struct_contract`, `runes.struct_storage`, backend variants | Assignment and compound updates, named/nested records, calls, alias snapshots, canonical layout, transfers and immutable caches |
| `runes.math`, `runes.bit`, backend variants | Scalar/vector math, bitcasts, masked shifts and exact IEEE float stepping |
| `runes.ray_ir`, `runes.ray.metal`, `runes.ray.vulkan` | Query recording/lowering, shared ray scenes, hit snapshots, masks, IDs, barycentrics, clipping and resource lifetime |
| `runes.ray.metal.build` | Native BLAS/TLAS construction, transforms, limits and input lifetime, checked with an independent native shader |
| `runes.callable`, `runes.capture`, backend variants | Independent function recording, scoped returns, value/reference arguments and captured resource ownership/binding |
| `runes.resource_arguments`, backend variants | Resource argument acceptance, checked host indices, literal lowering, saved reads and atomic effects |
| `runes.ir_contracts`, backend variants | Lexical scope and cycle rejection, shared DAG growth, saved reads and loop predicate recomputation |
| `runes.extensions` | Custom backend raster discovery, device identity and extension lifetime through Graphics alone |
| `runes.runtime`, `runes.submission`, `runes.presentation` | Ownership, dependencies, transfers, completion, timing and mock presentation |
| `runes.metal`, `.metal` variants, `runes.graphics` | Native compute, runtime/completion behavior and raster execution |
| `runes.compile_fail.*` | Programs that must fail to compile with the expected diagnostic |
| `runes.backend_boundaries` | Separation between portable code, Cocoa adaptation and native backend code |
| `runes.public_headers` | Independent syntax compilation of public headers |
| `runes.install_consumer` | Installed consumers, component isolation with GPU packages disabled, optional/missing components and repeated package lookup |
| `runes.fractal.*` | Shared renderer, scalar-reference comparison, backend execution and CLI validation |
| `runes.dsl_benchmark.smoke` | Optional benchmark execution, JSONL schema, samples and paired semantic equality; no timing thresholds |
| `runes.example_workloads`, backend variants | Shared fractal/reduction/shader factories, exact partial sums, scalar pixels, generated MSL/SPIR-V and native textured pixels |

Enabled tests depend on the build options and compiler probe. GPU tests that
use skip return code 77 are reported as skipped when a native device is
unavailable; a skip is not verification of GPU execution. The mock presentation
test does not create a native window. Fractal tests require examples to be on.

To run the DSL semantics suites on all enabled backends:

```sh
ctest --test-dir build --output-on-failure \
  -R '^runes\.(dsl_value|math|bit|dsl_control_flow|callable|capture|resource_arguments)(\.|$)'
```

Metal and Vulkan run the same ray-query scenarios and expected results, including
asymmetric barycentrics, instance and primitive ordering, query snapshots and
cross-stream events. Interval bounds straddle exact plane-hit distances by one
representable float without specifying behavior exactly on an endpoint. Metal
ray queries require macOS 12 or later and `supportsRaytracing`.

The `runes.curves.cpu`, `runes.curves.vulkan` and `runes.curves.metal` tests use
the same analytic cases and 68 Embree 4.4.0 reference rays, repeated under a
nonuniform affine transform. They cover round/ribbon curves, varying radii,
twisting normals, open endpoints, near tangency, interval clipping, masks,
mixed geometry and resource ownership. Metal curves require macOS 14/MSL 3.1.
`runes.curve_program` compares the procedural math directly with the installed
Embree library; `runes.curve_geometry` checks the basis and conservative bounds.
To regenerate the checked-in GPU references from their explicit input data:

```sh
build/tests/runes-curve-program-tests --write-embree-reference tests/common/curve_embree_reference.inc
```

Review reference changes against the Embree version and source inputs before
accepting them. The GPU tests do not require Embree installed on the test machine.

`runes.curves.vulkan.partitioned` and `runes.curves.metal.partitioned` run the same suite with backend-private caps
of one primitive and two instances per native structure. An additional 35 rays
check seven triangle primitives across five instances, preserving global IDs
and barycentrics. These caps only lower the real device limits; ordinary device
creation always uses the hardware limits.
The tests also inspect the actual native part counts. Metal uses Tier 2 argument
buffers for these groups; the Metal API and shader validation layers check the
indirect acceleration and primitive-offset resources.

For Metal API and GPU Validation on a system with a usable device:

```sh
env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ctest --test-dir build --output-on-failure \
  -R '(^runes\.(metal|graphics|graphics_validation|ray_ir)$|\.metal($|\.))'
```

`runes.install_consumer` recreates `external-consumer-test` inside its build
directory. To keep an existing build and its install staging untouched, perform
verification in a new build directory. Window checks and benchmark commands are
in [examples and benchmarks](examples.md).

### Vulkan validation

The Vulkan test suite covers numeric/layout parity with Interpreter, partial 3D
groups with multiple barriers, atomic side effects, cross-stream events, resource
lifetime, callback reentry, failed encoding/submission, device-loss rejection,
compute→raster→compute sharing, depth/blend/culling, packed and matrix vertices,
matrix/integer/bool varyings, instancing, viewport/scissor and window lifecycle.
CTest fails on validation error output. Set `RUNES_VULKAN_VALIDATION=1` for backend
tests and `VK_LAYER_VALIDATE_SYNC=1` for recent validation layers (older layers use
`VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`).
Use `VK_LAYER_PATH` when the layer is not installed in a default search location.

Native GPU/window tests require a suitable device and desktop session.
CTest return code 77 reports unavailable hardware as a skip, not a pass.

### GUI validation

`runes.window` covers shared lifetime, surfaces, sizes, moves, hidden windows and
thread constraints. On macOS `runes.window.cocoa` adds backing pixels,
minimize/restore, close, posted Escape and application Quit. The install suite
checks a GUI-only consumer, presentation with installed native backends, and
Core/Interpreter with GLFW discovery disabled.
Native tests require a desktop session. On Linux run `runes-window-tests x11`
and `runes-window-tests wayland` in the corresponding sessions.
Software presentation checks verify bilinear scaling, row padding, frame ownership,
retained resize frames and native GDI/X11 pixel readback. `runes.gui.presenter`
covers frame capacity, ordered worker handoffs, painting errors and UI cleanup.
`runes.cpu.presentation` runs without GUI and checks texture consumption, reuse,
quantization, handoff errors and closed targets. `runes.cpu.window` adds native
CPU Swapchain integration, initial Wayland mapping and retained resize frames.
To validate Linux without a GPU, install Xvfb and Weston and run:

```sh
python3 tests/gui/software_window_linux.py --window-test build/tests/runes-window-tests \
  --cpu-test build/tests/runes-cpu-window-tests \
  --log-directory out/software-window
```

This starts a private Xvfb server and a native Wayland Weston compositor using
Pixman at scale 2. GLFW 3.4 requires a Wayland seat during initialization, so
the compositor uses its X11 backend for virtual input and display.
WSLg can reserve `/tmp/.X11-unix` for its own server. In that environment run
the validation inside a private mount namespace with a writable tmpfs mounted
at that path; the host desktop socket directory stays untouched.

### LLVM CPU validation

```sh
cmake --build build --config Release
ctest --test-dir build -C Release -R 'runes.(cpu$|.*\.cpu$)' --output-on-failure
```

### Reproducible standalone builds

Use `windows-native`, `linux-native`, or `macos-native` to build the platform GPU
backend and GUI. The corresponding `*-portable` presets build Interpreter without
a native backend or window library. Each preset owns a separate build directory.
For example, from the Runes directory:

```sh
cmake --preset windows-native
cmake --build --preset windows-native
ctest --preset windows-native
```

Test presets select `host`: these tests do not create GPU devices or windows.
`gpu` requires hardware or a desktop session; `extended` covers installed consumers,
including optional native components. MSVC compiler-invoking tests still require a
Visual Studio Developer shell. Windows source dependencies inherit
`CMAKE_MSVC_RUNTIME_LIBRARY`, defaulting to `/MD` (Release) and `/MDd` (Debug).
Explicit values are preserved; see the LLVM section before enabling CPU.

For offline reuse, reconfigure the same directory with
`-DRUNES_FETCH_DEPENDENCIES=OFF`. A fresh build can reuse sources with
`-DFETCHCONTENT_SOURCE_DIR_GLFW=/path/to/glfw` (similarly `VULKANHEADERS`, `VOLK`,
`VULKANMEMORYALLOCATOR`, `SPIRV-HEADERS`, and `SPIRV-TOOLS`). Source overrides must
match the pinned revision. Downloads verify SHA256 in the CMake recipes; overrides
are user-managed. Missing offline dependencies stop configuration with the exact
source override and fetch option. Embedders can set `RUNES_FETCH_OPTION_NAME` to
name their top-level fetch option in diagnostics; Sowilo uses this integration.
Existing cached OFF choices remain OFF. Configuration never clears build folders.

macOS CI selects Xcode 26.3 on macOS 15 explicitly. Use Xcode 26 or newer:
older Apple standard libraries keep `std::jthread` behind experimental flags.
The workflow pins the compiler rather than relying on the runner image default.
See [Apple's C++ library release notes](https://developer.apple.com/documentation/xcode-release-notes/xcode-26-release-notes).
