# Examples and benchmarks

[Manual index](README.md) · [Build options](build.md#cmake-options)

Runes ships 13 topic-based example directories under `examples/` (built by default when `RUNES_BUILD_EXAMPLES=ON`) and four opt-in benchmark executables under `benchmarks/` (`RUNES_BUILD_BENCHMARKS=ON`). Each example directory includes its own `README.md`. Examples are checkout targets and are not installed.

## Example directory

Most compute examples accept `--backend interpreter|cpu|vulkan|metal` (or a bare backend name), and visual examples write PPM images when given `--out <path.ppm>`. Requesting an unavailable GPU backend exits with code `77` (CTest skip).

### Core compute & debugging

| Target | Source | Requirements | What it demonstrates |
| --- | --- | --- | --- |
| `runes-hello-world` | `examples/hello-world/main.cpp` | Always | Minimal single-source `Kernel1D` vector add, typed `Float` dispatch arg, `--dump` for AST/generated code |
| `runes-shader-dispatch` | `examples/shader-dispatch/main.cpp` | Always | Three-sphere studio (`Matte`, `Metal`, `Ceramic`) using `RUNES_STRUCT`, `RUNES_BINDING_GROUP`, `Callable`, and tag-based `DispatchTable` (`--out`) |
| `runes-shared-memory` | `examples/shared-memory/main.cpp` | Always | 64-lane `ThreadgroupArray` parallel tree reduction with `threadgroup_barrier()` + workgroup-staged histogram with `atomic_fetch_add` |
| `runes-gpu-printing` | `examples/gpu-printing/main.cpp` | Always | Self-contained `Runes::Debug`: `compile_debug` artifact export, `record_region`, single-lane interpreter trace, `DebugPrintBuffer` |

### Graphics, interop & ray tracing

| Target | Source | Requirements | What it demonstrates |
| --- | --- | --- | --- |
| `runes-triangle` | `examples/triangle/main.cpp` | `Graphics` + Metal/Vulkan | Smooth RGB triangle with `RUNES_STRUCT` vertex/fragment shaders and `DepthTarget` (`--out`) |
| `runes-compute-interop` | `examples/compute-interop/main.cpp` | `Graphics` + Metal/Vulkan | Single-submission compute (procedural marble texture) → raster (3D card) → compute (vignette + ACES tone map) (`--out`) |
| `runes-shader-toy` | `examples/shader-toy/main.cpp` | `RUNES_ENABLE_GUI=ON` | Real-time animated procedural shader presented via `runes::Window` + `Swapchain` (`--frames N` for bounded runs) |
| `runes-ray-queries` | `examples/ray-tracing/ray_queries.cpp` | `RayTracing` + Metal/Vulkan/CPU (Embree) | Fluted bronze trefoil on a reflective slate floor with ray queries (reflections, soft shadows, AO) (`--out`) |
| `runes-raster-knot` | `examples/ray-tracing/raster.cpp` | `Graphics` + Metal/Vulkan | Same trefoil scene rendered with depth-tested vertex/fragment shaders for side-by-side comparison (`--out`) |

### Differentiable programming

| Target | Source | Requirements | What it demonstrates |
| --- | --- | --- | --- |
| `runes-autodiff-relief` | `examples/autodiff-relief/main.cpp` | `Autodiff` | Analytic surface normals by differentiating a procedural height field with reverse-mode `ad::grad` (`--out`) |
| `runes-autodiff-inverse` | `examples/autodiff-inverse/main.cpp` | `Autodiff` | Reverse-mode `ad::grad` through a 3-bounce differentiable Cornell box path tracer recovering albedos and light radiance (`--out`, `--steps`, `--grid`) |

### Standalone renderers & fractals

| Target | Source | Requirements | What it demonstrates |
| --- | --- | --- | --- |
| `runes-smallpt` | `examples/smallpt/smallpt.cpp` | `$` identifiers | 99-line path tracer with mirror/glass caustics, Russian roulette, and progressive film (`--spp`, `--out`) |
| `runes-nebula` | `examples/nebula/nebula.cpp` | `$` identifiers | 96-line volumetric gas emission with RGB residual ratio tracking (`--spp`, `--out`) |
| `runes-fractal` | `examples/fractal/main.cpp` | Always (+ window opt) | Full Mandelbrot renderer: headless `--benchmark` on Interpreter/CPU/Vulkan/Metal or interactive Cocoa/GLFW window |
| `runes-seahorse` | `examples/fractal/seahorse.cpp` | Always | Smooth escape-time Mandelbrot deep zoom rendered into a PPM image (`--out`) |

Quick runs from a `macos-native`, `linux-native`, or `windows-native` build (omit `--backend` to auto-select Metal on macOS or Vulkan on Linux/Windows, or pass `metal`, `vulkan`, `cpu`, or `interpreter` explicitly):

```sh
./build/<preset>/examples/runes-hello-world --dump
./build/<preset>/examples/runes-shader-dispatch --backend metal --out materials.ppm
./build/<preset>/examples/runes-triangle --backend vulkan --out triangle.ppm
./build/<preset>/examples/runes-compute-interop --out interop.ppm
./build/<preset>/examples/runes-ray-queries --backend cpu --out trefoil.ppm
./build/<preset>/examples/runes-autodiff-inverse --out inverse.ppm
./build/<preset>/examples/runes-shader-toy --frames 60
```

`examples/common/compute_workloads.hpp`, `graphics_workloads.hpp`, and `reduction.hpp` are shared internal factories reused by `runes-fractal`, `runes.example_workloads`, and the DSL/interpreter benchmarks.

## Interactive fractal renderer (`runes-fractal`)

`runes-fractal` computes an FP32 Mandelbrot set (16×8 threadgroups) in headless benchmark mode or a native window (`-DRUNES_BUILD_WINDOW_EXAMPLE=ON`, using Cocoa on macOS or GLFW on Windows/Linux). On Linux, set `RUNES_GLFW_PLATFORM=x11` or `wayland` to force a window system.

```sh
# Headless benchmark
./build/linux-native/examples/runes-fractal --benchmark --backend vulkan \
  --width 1920 --height 1080 --iterations 256 --warmup 10 --frames 120

# Interactive window (requires RUNES_BUILD_WINDOW_EXAMPLE=ON)
./build/linux-native/examples/runes-fractal --backend vulkan
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--backend NAME` | First compiled of `metal`, `vulkan`, `cpu`, `interpreter` | Backend to run (`interpreter` is headless only) |
| `--benchmark` | Off | Fixed-view headless run printing compile, GPU/wall median & P95, and pixel checksum |
| `--width N`, `--height N` | `960`, `640` | Window size (or compute pixels in benchmark mode), `16..4096` |
| `--iterations N` | `256` | Escape iteration cap, `1..4096` |
| `--frames N`, `--warmup N` | `0` (`120` in benchmark), `10` | Measured frames (`0..10000`) and warmup frames (`0..1000`) |
| `--vsync` / `--uncapped` | `--uncapped` | Enable or disable display sync |
| `--validation` | Off | Enable Vulkan validation layer (`RUNES_VULKAN_VALIDATION` also enables it) |

Interactive controls: **Mouse drag** pan, **Scroll** zoom, **Space** pause/resume tour, **`+`/`-`** double/halve iterations, **`[`/`]`** scale compute resolution (25%–100%), **`V`** toggle VSync, **`R`** reset view, **Esc** close.

## Benchmarks (`RUNES_BUILD_BENCHMARKS=ON`)

Build in **Release** mode and write output logs under the ignored `out/` directory:

| Executable | Source | What it measures | Key flags |
| --- | --- | --- | --- |
| `runes-dsl-benchmark` | `benchmarks/dsl_cost.cpp` | Recording, AST→IR lowering, MSL/SPIR-V codegen, device compile (fresh device, released and retained pipelines), and `CallPolicy` batch execution | `--backend`, `--filter TEXT`, `--output PREFIX` (writes `.jsonl` + `.md`), `--smoke`, `--cpu`, `--driver`, `--environment` |
| `runes-interpreter-benchmark` | `benchmarks/interpreter_dispatch.cpp` | Interpreter dispatch latency (`submit` → `wait`) across arithmetic, fractal, reduction, barriers, and texture sampling | `--filter TEXT`, `--warmup N`, `--samples N`, `--smoke` (outputs JSONL to stdout) |
| `runes-hash-benchmark` | `benchmarks/stable_hash.cpp` | Structural `ir::stable_hash` vs textual IR hashing (µs/hash) | None |
| `runes-algorithms-benchmark` | `benchmarks/algorithms.cpp` | Separate vs fused `Runes::Algorithms` maps (requires `RUNES_ENABLE_ALGORITHMS=ON`) | `--backend cpu\|vulkan` |

### Repeated compilation

Run `runes-dsl-benchmark --backend vulkan --filter fractal --output fractal` in a Release build. Replace `vulkan` with `metal`, `cpu` or `interpreter` for the other backends. The JSONL metadata uses schema 2. The three timing arrays in `timings_us` describe the lifetimes of the objects in the test.

| Field | What the benchmark times |
|---|---|
| `device_first_compile_api` | First compile on a fresh device, using `first_compile_samples` independent fixtures |
| `released_compile_api` | Compile the same recording again after the previous pipeline goes out of scope |
| `retained_compile_api` | Compile again while a pipeline is still alive |

All three measure the compile API. Device creation and recording are outside the timer. A fresh device can still benefit from driver caches. For an application startup comparison, launch separate processes and report disk cache state, device initialization and time to first result separately. The smoke mode checks the measurement harness and uses too few samples for a performance comparison.

Example Release run for `runes-dsl-benchmark`:

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_BUILD_BENCHMARKS=ON -DRUNES_ENABLE_VULKAN=ON
cmake --build build-bench --config Release --target runes-dsl-benchmark
./build-bench/benchmarks/runes-dsl-benchmark --backend vulkan \
  --filter call_policy --output out/benchmarks/policy-vulkan
```

For a shorter comparison on one device, use `--policy-batches`. Add `--trial-auto` to apply the experimental sharing profile to the Auto dispatches. Replace `vulkan` with `cpu` or `metal` for a build that includes that backend.

```sh
./build-bench/benchmarks/runes-dsl-benchmark --backend vulkan \
  --policy-batches --trial-auto --output out/benchmarks/trial-vulkan
```

The scalar and six-field record cases vary repeated calls and nesting. The arithmetic, cold-branch and mixed-branch cases vary calls and arithmetic steps inside a single helper. On 4096 lanes the expensive arm initially runs on no lanes or about half the lanes, respectively. After each case the harness checks every output lane against a host reference. Compare `runtime_ir` with `batch_gpu` on GPUs and `batch_submit_wait` on CPU. Repeat runs with validation disabled and the same power profile.

### Timing metrics summary

- **Compile** measures each API separately. `construction`, `finalize_inclusive`, `compiler_prepare_api`, `msl_api` and `spirv_api` overlap, so adding them double-counts work. Use the device measurements above for end-to-end compile time.
- **Call policy** reports `batch_submit_wait` from submit through wait. Command recording and readback are outside that interval. `batch_gpu` uses device timestamps when available.
- **Fractal** reports `Record/submit-to-complete ms` from command recording through the completion callback. `GPU command-buffer ms` measures device time on Vulkan and Metal. The benchmark reports readback separately.
- Every compute benchmark verifies its output against a host reference before timing. Reconfigure after committing if you want the JSONL Git revision metadata to reflect the latest commit.
