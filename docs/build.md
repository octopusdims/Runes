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

No third-party library is fetched during configuration. Metal and the
interpreter are independently linked backends. MSL text generation can be used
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

## CMake options

These are the project-defined build options:

| Option | Default | Effect |
| --- | --- | --- |
| `RUNES_ENABLE_METAL` | `ON` on Apple; `OFF` elsewhere | Build the Metal backend; enabling it on a non-Apple platform is a configuration error |
| `RUNES_ENABLE_GRAPHICS` | `ON` | Build raster interfaces and code generation; native raster execution also needs Metal |
| `RUNES_BUILD_TESTS` | `ON` | Register the library's CTest suite |
| `RUNES_BUILD_EXAMPLES` | `ON` | Build the example targets; also enables fractal tests when tests are on |
| `RUNES_BUILD_BENCHMARKS` | `OFF` | Build `runes-hash-benchmark`, independently of examples |
| `RUNES_BUILD_WINDOW_EXAMPLE` | `OFF` | Enable native window examples when examples and their platform/module requirements are enabled |

Graphics can be enabled with Metal disabled: shader recording and offline MSL
emission remain available, but the bundled native raster implementation is
unavailable. The fractal window requires Metal and the window option; it does
not require Graphics. See [example target conditions](examples.md#targets).

CMake probes `$` identifier support in
`RUNES_COMPILER_SUPPORTS_DOLLAR_IDENTIFIERS`. This is a detected compiler
property, not a feature switch to force on. Portable DSL builders are always
available. DollarSyntax adds the opt-in definitions and the Clang warning
option; its header diagnoses unsupported compilers. The control-flow example
and DollarSyntax execution tests are conditional on the probe.

## Components

Every component below is exported as `Runes::<component>` and can be requested
with `find_package`. The matching build option controls optional components.

| Component | Header entry | Library dependencies and purpose |
| --- | --- | --- |
| `Core` | `runes/dsl.hpp`, `runes/ir.hpp` | DSL recording, IR, diagnostics, validation and hashing |
| `Runtime` | `runes/runtime.hpp` | Core and Threads; resources, submission and backend contracts |
| `CodegenMSL` | `runes/codegen/msl.hpp` | Core; MSL source and binding reflection |
| `Interpreter` | `runes/interpreter.hpp` | Runtime; CPU execution |
| `Metal` | `runes/metal.hpp` | Runtime; internally CodegenMSL and Apple frameworks |
| `Graphics` | `runes/graphics.hpp` | Runtime; internally CodegenMSL and, when enabled, Metal |
| `DollarSyntax` | `runes/dsl/sugar.hpp` | Interface target over Core; enables optional `$` macros |

Linking Metal does not link Interpreter. Standard DSL and runtime entry points
do not include the sugar header. C++23 and public include directories propagate
from the exported targets. `Runes::Core` is not a header-only implementation.
For an in-tree dependency, `add_subdirectory` exposes the same target names.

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
find_package(Runes 0.1 REQUIRED COMPONENTS Metal)
target_link_libraries(app PRIVATE Runes::Metal)
```

The `app` target must already exist. Set `CMAKE_PREFIX_PATH` to the installation
prefix when configuring the consumer. Requesting a required component absent
from that install makes `find_package` fail. To use optional sugar, request and
link `Runes::DollarSyntax` as well as the execution backend, and explicitly
include `runes/dsl/sugar.hpp`.

`RunesConfig.cmake` discovers Threads and imports the installed targets. Version
compatibility follows CMake's `SameMajorVersion` rule for the package version
0.1.0. This package lookup rule does not establish a stable RHI plugin ABI.

## Verification

Run the existing suite with `ctest --test-dir build --output-on-failure`.
The suite covers the following contracts:

| Test group | Coverage |
| --- | --- |
| `runes.core`, `runes.regressions`, `runes.dollar_syntax` | Recording, interpreter semantics, numeric/layout regressions and optional syntax |
| `runes.runtime`, `runes.submission`, `runes.presentation` | Ownership, dependencies, transfers, completion, timing and mock presentation |
| `runes.metal`, `.metal` variants, `runes.graphics` | Native compute, runtime/completion behavior and raster execution |
| `runes.compile_fail.*` | Programs that must fail to compile with the expected diagnostic |
| `runes.backend_boundaries` | Separation between portable code, Cocoa adaptation and native backend code |
| `runes.public_headers` | Independent syntax compilation of public headers |
| `runes.install_consumer` | Install, configure, build and run independent consumers against the installed package |
| `runes.fractal.*` | Shared renderer, scalar-reference comparison, backend execution and CLI validation |

Enabled tests depend on the build options and compiler probe. GPU tests that
use skip return code 77 are reported as skipped when a native device is
unavailable; a skip is not verification of GPU execution. The mock presentation
test does not create a native window. Fractal tests require examples to be on.

For Metal API Validation on a system with a usable device:

```sh
env MTL_DEBUG_LAYER=1 ctest --test-dir build --output-on-failure \
  -R '^runes\.(metal|runtime\.metal|submission\.metal|regressions\.metal|graphics|fractal\.)'
```

`runes.install_consumer` recreates `external-consumer-test` inside its build
directory. To keep an existing build and its install staging untouched, perform
verification in a new build directory. Window checks and benchmark commands are
in [examples and benchmarks](examples.md).
