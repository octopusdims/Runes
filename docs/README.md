# Runes developer manual

Documentation for **Runes 0.3.0**, organized by topic. For a runnable quickstart and CMake consumer snippet, see the [project README](../README.md).

## Getting started

| Guide | What it covers |
| --- | --- |
| [Build and integration](build.md) | Toolchains, presets, CMake options, exported components, LLVM/Embree setup, installation, test suites |
| [Examples and benchmarks](examples.md) | 13 topic-based example directories, interactive Mandelbrot renderer, and cost/dispatch benchmarks |
| [Debugging](debugging.md) | Exporting AST/IR/MSL/SPIR-V artifacts, tracing one interpreter lane, device printing, and `runes-lint` |

## Core reference

| Reference | What it covers |
| --- | --- |
| [DSL](dsl.md) | Writing shaders, `Value` vs `Var`, `RUNES_STRUCT`, control flow, `Callable`, `DispatchTable`, `RUNES_BINDING_GROUP`, SIMT/shared memory, atomics, subgroups, FP16/BF16, ray queries, host math |
| [Runtime](runtime.md) | `Context` and `Device`, buffers and immutable buffers, mipmaps and `TextureTable`, ray tracing, compilation and `UnboundShader` rebinding, commands, streams, profiling, swapchains and `Runes::GUI`, optional native compute |
| [API index](api.md) | Quick map from public headers and symbols to their reference sections |

## Optional modules

| Module | What it covers |
| --- | --- |
| [Graphics](graphics.md) | `Runes::Graphics` structured vertex/fragment shaders, `PipelineDesc`, render passes, compute/raster sharing |
| [Automatic differentiation](autodiff.md) | `Runes::Autodiff` first-order `jvp`, `vjp`, and `grad` over pure Callables |
| [Batch algorithms](algorithms.md) | `Runes::Algorithms` prepared `map`, `gather`, `reduce_*`, `SoAView`, and header-only `host_map` |
| [Native buffer interop](native-interop.md) | `Runes::MetalInterop` and `Runes::VulkanInterop` buffer/signal leases, native compute hooks, two-way handoffs |

## Internals

| Reference | What it covers |
| --- | --- |
| [Architecture and IR](architecture.md) | Module layers, AST/IR representation, validation, shared IR preparation and optimization, data layout, structural hashing, MSL lowering |
| [Backends](backends.md) | Capability matrix, Interpreter, LLVM CPU, Metal, and Vulkan implementation details, RHI contracts |

## Quick lookup

| Task | Where to look |
| --- | --- |
| Pick headers and CMake targets | [API entry points](api.md#entry-headers) · [Components](build.md#components) |
| Understand host recording vs device execution | [Writing shaders](dsl.md#writing-shaders) · [Recording model](dsl.md#recording-model) |
| Pass C++ structs or groups of resources to a kernel | [Registered structs](dsl.md#registered-structs) · [Dispatch values and binding groups](dsl.md#dispatch-values-and-binding-groups) |
| Reuse one compiled shader across different buffer sets | [Rebinding resource banks](runtime.md#rebinding-resource-banks) |
| Sample mipmaps or index a texture array per lane | [Textures, mipmaps, and texture tables](runtime.md#textures-mipmaps-and-texture-tables) |
| Mix compute passes and raster draws in one submission | [Shared command submission](graphics.md#shared-command-submission) |
| Present a compute texture in a portable window | [Presentation and portable windows](runtime.md#presentation-and-portable-windows) |
| Trace a failing lane or dump generated MSL/SPIR-V | [Debugging](debugging.md) |
| Add or extend a backend | [Backend contracts](backends.md#backend-contracts) |

## Conventions

- Application-facing types live in `runes`; recording builders live in `runes::dsl` and are re-exported into `runes`; raster APIs live in `runes::graphics`.
- Code snippets without `main` focus on the operation being described and assume surrounding device setup and error checks.
- Relative links inside this manual only target other pages in `docs/`, `../README.md`, or `../LICENSE`, so navigation continues working when installed under `share/doc/Runes`.
- Headers under `detail` and `runtime/rhi` are source-level implementation interfaces, not a stable binary plugin ABI.
- When adding or removing a manual page, update both this index and the install file list in `cmake/RunesInstall.cmake`.
