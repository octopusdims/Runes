# Runes

Runes is a personal toy project: a C++23 embedded language for writing portable compute and raster kernels. You write ordinary C++ expressions that record typed, structured IR once on the host, then run the same program on the built-in interpreter or compile it through LLVM (CPU), Metal (MSL), or Vulkan (SPIR-V).

Built as a learning and experimentation playground for compiler and GPU internals, so expect APIs to evolve without stability guarantees. The current version is **0.3.0**, licensed under the [MIT License](LICENSE).

## What Runes gives you

- **One kernel, four backends:** deterministic CPU interpreter for testing and debugging, LLVM 22 JIT for native CPU execution, Metal on macOS, and Vulkan 1.3 on Windows and Linux.
- **Explicit value semantics:** immutable `Value<T>` snapshots for expressions and loads, noncopyable mutable `Var<T>` locals with writable vector lanes and swizzles, plus `if_value` and guarded `read_or`.
- **Structured data and modularity:** `RUNES_STRUCT` for plain C++ records with canonical device layouts, `RUNES_BINDING_GROUP` for bundled pass arguments, reusable `Callable`s, and tag-based `DispatchTable` polymorphism.
- **SIMT and GPU resources:** 1D/2D/3D dispatches with fixed block shapes, threadgroup shared memory and uniform barriers, integer and FP32 buffer atomics, RGBA32F mip chains, read-only texture tables, ordered streams, events, and async readback.
- **Optional modules:** structured raster shaders sharing resources with compute (`Runes::Graphics`), static triangle and B-spline curve ray queries (`Runes::RayTracing`), portable swapchain windows (`Runes::GUI`), first-order Callable autodiff (`Runes::Autodiff`), batch algorithms (`Runes::Algorithms`), debug artifact exports and lane tracing (`Runes::Debug`), and native Metal/Vulkan buffer interop (`Runes::MetalInterop` / `Runes::VulkanInterop`).

## Quick start

Runes requires CMake 3.25+ and a C++23 compiler **and standard library** with `std::expected` and `std::source_location`. The Linux and macOS presets also require Ninja.

Configure, build, and run host tests from a checkout using the preset for your platform (`windows-native`, `linux-native`, `macos-native`, or `*-portable` for an interpreter-only build):

```sh
cmake --preset linux-native
cmake --build --preset linux-native
ctest --preset linux-native
```

Or configure manually (for example, interpreter-only with no GPU dependencies):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_ENABLE_METAL=OFF -DRUNES_ENABLE_VULKAN=OFF -DRUNES_ENABLE_GRAPHICS=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Missing optional dependencies (Vulkan headers, volk, VMA, SPIRV-Tools, GLFW) are downloaded from pinned, SHA-256-verified revisions by default; pass `-DRUNES_FETCH_DEPENDENCIES=OFF` for offline builds. See [Build and integration](docs/build.md) for all options, LLVM/Embree CPU setup, and validation layers.

## Minimal example

This standalone program doubles four floats on the CPU interpreter and checks the result:

```cpp
#include <runes/backends/interpreter.hpp>

#include <array>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

int main() {
    using namespace runes;

    // `if_` records device control flow; plain C++ `if`/`for` execute on the host
    // while recording. `scale` is passed directly per dispatch without a uniform buffer.
    Kernel1D scale_values = [](BufferRead<float> input, BufferWrite<float> output, Float scale) {
        const auto i = dispatch_id().x;
        if_(i < output.size(), [&] {
            output.write(i, input.read(i) * scale);
        });
    };

    auto device = interpreter::create_device();
    const std::array<float, 4> values{1.0f, 2.0f, 3.0f, 4.0f};
    auto input = device.create_buffer<float>(std::span{values});
    if (!input) { return 1; }
    auto output = device.create_buffer<float>(values.size());

    auto shader = device.compile(scale_values);
    if (!shader) {
        std::cerr << shader.error().describe() << '\n';
        return 2;
    }

    CommandEncoder commands;
    if (!commands.dispatch((*shader)(*input, output, 2.0f), 4u)) { return 3; }
    auto submission = device.submit(std::move(commands));
    if (!submission || !submission->wait()) { return 4; }

    auto result = output.download();
    if (!result) { return 5; }
    for (float v : *result) { std::cout << v << ' '; }
    std::cout << '\n';
    return *result == std::vector<float>{2.0f, 4.0f, 6.0f, 8.0f} ? 0 : 6;
}
```

Want `$if`, `$for`, and `$return` instead of `if_`/`for_`/`return_`? Include `<runes/dsl/sugar.hpp>` and link `Runes::DollarSyntax`. See [the DSL guide](docs/dsl.md#optional-dollarsyntax).

## Install and use with CMake

The following command installs the `linux-native` build from the quick start. For other presets, use `build/<preset>`. For a manual build, use the directory you passed to `-B` (`build` above).

```sh
cmake --install build/linux-native --prefix "$PWD/build/install"
```

Then find only the components you need in a downstream `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(RunesApp LANGUAGES CXX)

find_package(Runes 0.3 REQUIRED COMPONENTS Interpreter)
add_executable(runes-app main.cpp)
target_link_libraries(runes-app PRIVATE Runes::Interpreter)
```

Set `CMAKE_PREFIX_PATH` to the absolute path you passed to `--prefix` when configuring the consumer. Exported targets carry their C++23 requirements and transitive dependencies automatically. The complete list of exported `Runes::*` components is in [Build and integration](docs/build.md#components).

## Documentation

Start with the [developer manual](docs/README.md):

- **Getting started:** [Build and integration](docs/build.md) · [Examples and benchmarks](docs/examples.md) · [Debugging](docs/debugging.md)
- **Core language & runtime:** [DSL reference](docs/dsl.md) · [Runtime reference](docs/runtime.md) · [API index](docs/api.md)
- **Optional modules:** [Graphics](docs/graphics.md) · [Automatic differentiation](docs/autodiff.md) · [Batch algorithms](docs/algorithms.md) · [Native buffer interop](docs/native-interop.md)
- **Internals:** [Architecture and IR](docs/architecture.md) · [Backends](docs/backends.md)
