# Examples and benchmarks

[Manual index](README.md) · [Build options](build.md#cmake-options)

Runes ships 13 progressive examples under `examples/` (built by default when `RUNES_BUILD_EXAMPLES=ON`) and four opt-in benchmark executables under `benchmarks/` (`RUNES_BUILD_BENCHMARKS=ON`). Examples are checkout targets and are not installed.

## Example progression

Most compute examples accept `--backend interpreter|cpu|vulkan|metal` (or a bare backend name) and verify their own output against a host reference. Requesting an unavailable GPU backend exits with code `77` (CTest skip).

| Target | Source | Requirements | What it demonstrates |
| --- | --- | --- | --- |
| `runes-hello-compute` | `examples/01_hello_compute.cpp` | Always | Self-contained first kernel: `Kernel1D`, `set_block_size`, typed `Float` dispatch arg, `Shader1D`, `--dump` for AST/generated code |
| `runes-control-flow` | `examples/02_control_flow.cpp` | `$` identifiers | `Runes::DollarSyntax` (`$if`, `$for`, `$return`), `read_or`, `if_value`, `snapshot`/`clone`, writable lanes, `set_swizzle`, linted by `runes-lint` |
| `runes-structs-dispatch` | `examples/03_structs_and_dispatch.cpp` | Always | `RUNES_STRUCT`, `RUNES_BINDING_GROUP`, `create_immutable_buffer`, `Callable` with `Var<T>&`, tag-based `DispatchTable` + `DispatchCandidates` |
| `runes-shared-memory` | `examples/04_shared_memory_and_reduction.cpp` | Always | 64-lane `ThreadgroupArray` parallel tree reduction with `threadgroup_barrier()` + workgroup-staged histogram with `atomic_fetch_add` |
| `runes-streams-profiling` | `examples/05_streams_and_profiling.cpp` | Always | Two `Stream`s synchronized via `Event`, `UnboundShader` + `BindingTable` rebinding, `begin_interval`/`end_interval`, `Submission::profile()`, async `Readback` |
| `runes-textures-mipmaps` | `examples/06_textures_and_mipmaps.cpp` | Always | `generate_mip_chain`, `upload_level`, linear mip `SamplerDesc`, explicit dynamic LOD `sample_level`, capability-gated `TextureTable` + `sample_level_or`, optional `--out` |
| `runes-offscreen-raster` | `examples/07_offscreen_raster.cpp` | `Graphics` + Metal/Vulkan | Structured `RUNES_STRUCT` vertex/fragment shaders, `DepthTarget` + `PipelineDesc` depth testing, textured sampling, optional `--out` |
| `runes-fractal` | `examples/08_fractal.cpp` | Always (+ window opt) | Full Mandelbrot renderer: headless `--benchmark` on Interpreter/CPU/Vulkan/Metal or interactive Cocoa/GLFW window |
| `runes-reduction` | `examples/09_reduction.cpp` | Always | Reusable `common/reduction.hpp` integer sum (64-lane group partials + exact `uint64_t` host sum) |
| `runes-callable-autodiff` | `examples/10_callable_autodiff.cpp` | `Autodiff` + `Algorithms` | `ad::grad` and `ad::jvp` on a pure vector-math `Callable`, batched with `algorithms::prepare_map`, checked against central finite differences |
| `runes-shared-resources` | `examples/11_shared_resources.cpp` | `Graphics` + Metal/Vulkan | Compute → raster → compute pipeline in one `CommandEncoder` sharing a `Callable` and `ResourceContract`s |
| `runes-debug` | `examples/12_debug.cpp` | Always | Self-contained `Runes::Debug`: `compile_debug` artifact export, `record_region`, single-lane interpreter trace, `DebugPrintBuffer` |
| `runes-portable-window` | `examples/13_portable_window.cpp` | `RUNES_ENABLE_GUI=ON` | Real-time animated compute shader presented via `runes::Window` + `Swapchain` with zero platform-specific code (`--frames N` for bounded runs) |

Quick runs from a `windows-native` or `linux-native` build:

```sh
./build/linux-native/examples/runes-hello-compute --backend vulkan --dump
./build/linux-native/examples/runes-structs-dispatch --backend vulkan
./build/linux-native/examples/runes-streams-profiling --backend vulkan
./build/linux-native/examples/runes-textures-mipmaps --backend vulkan --out mips.ppm
./build/linux-native/examples/runes-offscreen-raster --backend vulkan --out raster.ppm
./build/linux-native/examples/runes-portable-window --backend vulkan --frames 60
```

`examples/common/compute_workloads.hpp`, `graphics_workloads.hpp`, and `reduction.hpp` are shared internal factories reused by `runes-fractal`, `runes-reduction`, `runes.example_workloads`, and the DSL/interpreter benchmarks.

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
| `runes-dsl-benchmark` | `benchmarks/dsl_cost.cpp` | Recording, AST→IR lowering, MSL/SPIR-V codegen, device compile (cache miss & hit), and `CallPolicy` batch execution | `--backend`, `--filter TEXT`, `--output PREFIX` (writes `.jsonl` + `.md`), `--smoke`, `--cpu`, `--driver`, `--environment` |
| `runes-interpreter-benchmark` | `benchmarks/interpreter_dispatch.cpp` | Interpreter dispatch latency (`submit` → `wait`) across arithmetic, fractal, reduction, barriers, and texture sampling | `--filter TEXT`, `--warmup N`, `--samples N`, `--smoke` (outputs JSONL to stdout) |
| `runes-hash-benchmark` | `benchmarks/stable_hash.cpp` | Structural `ir::stable_hash` vs textual IR hashing (µs/hash) | None |
| `runes-algorithms-benchmark` | `benchmarks/algorithms.cpp` | Separate vs fused `Runes::Algorithms` maps (requires `RUNES_ENABLE_ALGORITHMS=ON`) | `--backend cpu\|vulkan` |

Example Release run for `runes-dsl-benchmark`:

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_BUILD_BENCHMARKS=ON -DRUNES_ENABLE_VULKAN=ON
cmake --build build-bench --config Release --target runes-dsl-benchmark
./build-bench/benchmarks/runes-dsl-benchmark --backend vulkan \
  --filter call_policy --output out/benchmarks/policy-vulkan
```

### Timing metrics summary

- **Compile (`construction`, `finalize_inclusive`, `msl_api`, `spirv_api`, `runes_cache_{miss,hit}_compile_api`):** measures host API/driver cost; keep `construction` and `finalize_inclusive` separate (they overlap on validation).
- **Execution (`batch_submit_wait`, `batch_gpu`, fractal `Wall ms` / `GPU ms`):** `Wall ms` spans command recording/submission through completion callback; `GPU ms` comes from backend command-buffer timestamps (absent on CPU/Interpreter).
- Every compute benchmark verifies its output against a host reference before timing. Reconfigure after committing if you want the JSONL Git revision metadata to reflect the latest commit.
