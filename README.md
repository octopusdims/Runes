# Runes

Runes is a C++23 embedded language for compute kernels, with Interpreter,
LLVM CPU, Metal and Vulkan backends. C++ expressions record typed, structured GPU IR;
the same kernel can run on the interpreter or compile through LLVM, MSL or
native SPIR-V.
An optional graphics module adds typed raster shaders and
shares resources and command submission with compute.

## Capabilities

- Explicit 1D, 2D, and 3D SIMT dispatch, structured control flow, and reusable
  independently recorded callables with value/reference parameters and scoped returns.
- Immutable `Value` snapshots for expressions and resource reads; explicit
  mutable `Var` positions with value assignment, compound updates and `load/store`.
- Registered [C++ structs](docs/structs.md) with named fields, nested records and
  fixed arrays across values, callables, buffers, uniforms and private storage.
  Runes owns device layout, upload/download conversion and immutable resource facts.
- 32-bit integer and floating-point values, booleans, vectors, square float
  matrices, private arrays, threadgroup memory, barriers, and integer atomic add.
  Compute kernels also support FP32 buffer atomic add with host reference and
  capability-gated native GPU execution.
- Device buffers, uniforms, RGBA32F mip chains, dynamic explicit LOD, read-only texture tables, ordered
  streams, events, and asynchronous readback.
- Header-only [host math](docs/dsl.md#standalone-host-math), optional
  [explicit batch algorithms](docs/algorithms.md), and pure Callable
  [first-order differentiation](docs/autodiff.md).
- Portable strict FP16/BF16 storage conversions, queried native subgroup
  primitives and optional prepared FP16 matrix commands. See
  [precision](docs/precision.md), [subgroups](docs/subgroups.md) and
  [native compute contracts](docs/compute.md).
- Deterministic interpreter execution with source-located diagnostics; runtime
  MSL compilation and device-local pipeline caching on Metal.
- Optional indexed raster drawing, typed stage I/O, named resource contracts,
  compute/render resource sharing, and runtime swapchain presentation.

See [writing shaders](docs/shader-writing.md) for value operations,
[typed dispatch](docs/dispatch.md), [texture tables](docs/textures.md) and
[shader debugging](docs/debugging.md).

The current version is **0.3.0**. Supported backends are Interpreter, LLVM CPU, Metal and Vulkan.
Language and backend limits are documented in the [developer manual](docs/README.md).

## Build and test

Requires CMake 3.25+ and a compiler **and standard library** with C++23 support,
including `std::expected`. Metal requires an Apple platform with the native
frameworks and a usable Metal device. The macOS window examples also require
AppKit. The interpreter can be built without Metal or Graphics.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Metal is enabled by default on Apple platforms. Graphics, tests, and examples
are enabled by default; window examples and microbenchmarks are opt-in.
For an interpreter-only build, add
`-DRUNES_ENABLE_METAL=OFF -DRUNES_ENABLE_GRAPHICS=OFF` when configuring.
See [build and integration](docs/build.md) for all options and components.

On Windows or Linux, enable Vulkan 1.3 with `-DRUNES_ENABLE_VULKAN=ON`.
Installed dependencies are preferred; missing packages use pinned, SHA256-verified
sources by default. Set `-DRUNES_FETCH_DEPENDENCIES=OFF` for installed/cached sources
only. Platform `*-native` and `*-portable` presets are described in [the build guide](docs/build.md#reproducible-standalone-builds).
Add `-DRUNES_BUILD_WINDOW_EXAMPLE=ON` for GLFW windows. See [build dependencies](docs/build.md#vulkan-dependencies),
[backend contracts](docs/backends.md#vulkan-implementation), and
[validation setup](docs/build.md#vulkan-validation).

Enable `RUNES_ENABLE_CPU=ON` with LLVM 22 to use the native
[CPU backend](docs/backends.md#llvm-cpu-backend); see its
[build requirements](docs/build.md#llvm-cpu-dependencies).

## Example

This complete program doubles four values on the CPU and checks the result.
Save it as `main.cpp` in a separate application directory, such as
`../runes-app` relative to the Runes source directory.

```cpp
#include <runes/backends/interpreter.hpp>

#include <array>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

int main() {
    using namespace runes;

    Kernel1D double_values = [](BufferRead<float> input,
                                BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        if_(i < output.size(), [&] {
            output.write(i, input.read(i) * 2.0f);
        });
    };

    auto device = interpreter::create_device();
    const std::array<float, 4> values{1.0f, 2.0f, 3.0f, 4.0f};
    auto input = device.create_buffer<float>(std::span{values});
    if (!input) { return 1; }
    auto output = device.create_buffer<float>(values.size());

    auto pipeline = device.compile(double_values);
    if (!pipeline) {
        std::cerr << pipeline.error().describe() << '\n';
        return 2;
    }
    CommandEncoder commands;
    if (!commands.dispatch((*pipeline)(*input, output), 4u)) { return 3; }
    auto submission = device.submit(std::move(commands));
    if (!submission || !submission->wait()) { return 4; }

    auto result = output.download();
    if (!result) { return 5; }
    for (float value : *result) { std::cout << value << ' '; }
    std::cout << '\n';
    return *result == std::vector<float>{2.0f, 4.0f, 6.0f, 8.0f} ? 0 : 6;
}
```

`if_` records device control flow. Ordinary C++ `if` and `for` execute while
recording the kernel. Optional `$if`, `$for`, and related macros require both
`<runes/dsl/sugar.hpp>` and `Runes::DollarSyntax`; this example needs neither.
See [DSL reference](docs/dsl.md) for their semantics and compiler requirements.

## Install and integrate

From the Runes source directory, install the build:

```sh
cmake --install build --prefix "$PWD/build/install"
```

Place this `CMakeLists.txt` beside the example's `main.cpp`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(RunesExample LANGUAGES CXX)

find_package(Runes 0.3 REQUIRED COMPONENTS Interpreter)
add_executable(runes-example main.cpp)
target_link_libraries(runes-example PRIVATE Runes::Interpreter)
```

Then, from the Runes source directory:

```sh
cmake -S ../runes-app -B ../runes-app/build \
  -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build ../runes-app/build --parallel
../runes-app/build/runes-example
```

The program prints `2 4 6 8` and exits successfully. Exported targets carry the
C++23 requirement and their dependencies. Other targets include `Runes::DSL`,
`Runes::Core`, `Runes::IR`, `Runes::Runtime`, `Runes::CodegenMSL`, `Runes::CodegenSPIRV`, `Runes::Metal`,
`Runes::CPU`, `Runes::Vulkan`, `Runes::Graphics`, `Runes::CodegenMSLGraphics`, `Runes::Autodiff`, and
`Runes::DollarSyntax`; optional targets must be enabled in the installed build.

## Documentation

The [developer manual](docs/README.md) covers the [API index](docs/api.md),
[DSL](docs/dsl.md), [runtime](docs/runtime.md), [graphics](docs/graphics.md),
[architecture and IR](docs/architecture.md), and
[backend implementation](docs/backends.md).
Optional [Callable automatic differentiation](docs/autodiff.md) provides host-side
JVP, VJP and gradient transforms whose generated DSL executes on the existing backends.
[Examples and benchmarks](docs/examples.md) describes the existing executables,
including the live fractal window and its headless benchmark.

The optional [GUI component](docs/runtime.md#portable-windows) provides a portable C++ window
and event interface for Runtime swapchains. Enable `RUNES_ENABLE_GUI=ON` and
link `Runes::GUI`; public headers expose neither GLFW nor Objective-C types.

Runes is distributed under the [MIT License](LICENSE).
