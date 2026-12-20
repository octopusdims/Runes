# Runes Examples

Standalone programs organized by topic showing how to use the Runes C++23 DSL, compiler, runtime, and optional modules across **Interpreter**, **LLVM CPU**, **Metal**, and **Vulkan**.

Build all enabled examples from the repository root with `-DRUNES_BUILD_EXAMPLES=ON`. Omit `--backend` to use the default compiled backend for your platform (Metal on macOS, Vulkan on Windows/Linux, falling back to LLVM CPU or Interpreter), or pass `--backend <name>` explicitly. Visual examples write PPM images when given `--out <path.ppm>`.

## Core compute & debugging

| Directory | Target | Backends | What it demonstrates |
| --- | --- | --- | --- |
| [`hello-world/`](hello-world/) | `runes-hello-world` | Interpreter, CPU, Metal, Vulkan | Minimal single-source `Kernel1D` vector add across backends, plus `--dump` AST/codegen |
| [`shader-dispatch/`](shader-dispatch/) | `runes-shader-dispatch` | Interpreter, CPU, Metal, Vulkan | Polymorphic GPU materials (`Matte`, `Metal`, `Ceramic`) with `RUNES_STRUCT`, `RUNES_BINDING_GROUP`, and `DispatchTable` |
| [`shared-memory/`](shared-memory/) | `runes-shared-memory` | Interpreter, CPU, Metal, Vulkan | 64-lane `ThreadgroupArray` parallel reduction with `threadgroup_barrier()` and workgroup-staged atomic histogram |
| [`gpu-printing/`](gpu-printing/) | `runes-gpu-printing` | Interpreter (+ offline MSL/SPIR-V) | Self-contained `Runes::Debug`: `debug_print`, single-lane CPU trace, `record_region`, and AST/IR/MSL/SPIR-V export |

## Graphics, interop & ray tracing

| Directory | Target(s) | Backends | What it demonstrates |
| --- | --- | --- | --- |
| [`triangle/`](triangle/) | `runes-triangle` | Metal, Vulkan | Smooth RGB triangle with `RUNES_STRUCT` vertex/fragment shaders and `DepthTarget` |
| [`compute-interop/`](compute-interop/) | `runes-compute-interop` | Metal, Vulkan | Single-submission compute (procedural texture) → raster (3D card) → compute (vignette + ACES tone map) |
| [`shader-toy/`](shader-toy/) | `runes-shader-toy` | CPU, Metal, Vulkan | Real-time animated procedural shader presented via `Runes::GUI` (`runes::Window` + `Swapchain`) |
| [`ray-tracing/`](ray-tracing/) | `runes-ray-queries`, `runes-raster-knot` | Ray queries: CPU (Embree), Metal, Vulkan · Raster: Metal, Vulkan | Fluted bronze trefoil studio rendered with ray queries (floor/self reflections, soft shadows, AO) vs. depth-tested rasterization |

## Differentiable programming

| Directory | Target | Backends | What it demonstrates |
| --- | --- | --- | --- |
| [`autodiff-relief/`](autodiff-relief/) | `runes-autodiff-relief` | Interpreter, CPU, Metal, Vulkan | Analytic surface normals from differentiating a procedural height field with reverse-mode `ad::grad` |
| [`autodiff-inverse/`](autodiff-inverse/) | `runes-autodiff-inverse` | Interpreter, CPU, Metal, Vulkan | Reverse-mode `ad::grad` through a 3-bounce Monte Carlo Cornell box path tracer recovering albedos and ceiling radiance |

## Standalone renderers & fractals

| Directory | Target(s) | Backends | What it demonstrates |
| --- | --- | --- | --- |
| [`smallpt/`](smallpt/) | `runes-smallpt` | Interpreter, CPU, Metal, Vulkan | 99-line path tracer with mirror/glass caustics, Russian roulette, and progressive film |
| [`nebula/`](nebula/) | `runes-nebula` | Interpreter, CPU, Metal, Vulkan | 96-line volumetric gas emission with RGB residual ratio tracking |
| [`fractal/`](fractal/) | `runes-fractal`, `runes-seahorse` | Interpreter, CPU, Metal, Vulkan (window: Metal, Vulkan) | Interactive/benchmark Mandelbrot renderer + smooth escape-time deep zoom |

See [`docs/examples.md`](../docs/examples.md) for full build flags, CLI options, and benchmark executables.
