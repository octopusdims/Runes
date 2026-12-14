# Examples and benchmarks

[Manual index](README.md) · [Build options](build.md#cmake-options)

Examples are runnable source-checkout targets. All paths below are
relative to the checkout, and commands assume a single-configuration build.

## Targets

Unless stated otherwise, targets require `RUNES_BUILD_EXAMPLES=ON` and are
created under the build directory's `examples` subdirectory.

| Executable | Source | Additional condition / behavior |
| --- | --- | --- |
| `runes-recording` | `examples/01_recording.cpp` | Print compute IR and generated MSL; no native GPU needed |
| `runes-control-flow` | `examples/02_control_flow.cpp` | DollarSyntax and Interpreter. Guard a padded dispatch, classify signed values with writable RGB channels, and check the resulting colors |
| `runes-simt` | `examples/03_simt.cpp` | Interpreter histogram with shared memory/barrier and atomic operations |
| `runes-metal-compute` | `examples/04_metal_compute.cpp` | Metal target enabled and a native device available |
| `runes-command-system` | `examples/05_command_system.cpp` | Interpreter dispatch/copy dependencies and asynchronous submission |
| `runes-offscreen-triangle` | `examples/06_offscreen_triangle.cpp` | Graphics and Metal/Vulkan; UV interpolation and a sample callable capturing a checker texture, sampler and tint; write `triangle.ppm` |
| `runes-cametal-layer` | `examples/06_cametal_layer.mm` | Apple, Graphics and window option; native execution needs Metal |
| `runes-streams` | `examples/07_streams.cpp` | Explicit backend selection, streams/events and readback; defaults to Interpreter |
| `runes-fractal` | `examples/08_fractal.cpp` | Headless Interpreter/Metal/Vulkan; optional Cocoa or GLFW window |
| `runes-reduction` | `examples/09_reduction.cpp` | Interpreter/Metal/Vulkan; exact integer group partials with host aggregation |
| `runes-callable-math` | `examples/10_callable_math.cpp` | Autodiff and Algorithms enabled; explicit batch evaluation of a pure vector-math gradient |
| `runes-shared-resources` | `examples/11_shared_resources.cpp` | Graphics and Metal/Vulkan. Share resources between compute and a structured raster pipeline |
| `runes-debug` | `examples/12_debug.cpp` | [Export diagnostics](debugging.md), trace one interpreter lane and read a bounded device print log |
| `runes-algorithms-benchmark` | `benchmarks/algorithms.cpp` | Algorithms and benchmarks enabled; two rounds of seven alternating separate/fused map pairs on CPU or Vulkan |
| `runes-dsl-benchmark` | `benchmarks/dsl_cost.cpp` | `RUNES_BUILD_BENCHMARKS=ON`; Release cost measurements and JSONL/Markdown reports under `benchmarks` |
| `runes-interpreter-benchmark` | `benchmarks/interpreter_dispatch.cpp` | `RUNES_BUILD_BENCHMARKS=ON`; dispatch latency, built at build root |
| `runes-hash-benchmark` | `benchmarks/stable_hash.cpp` | `RUNES_BUILD_BENCHMARKS=ON`; independent of the examples option, built at build root |

With tests and examples enabled, the build also produces
`runes-fractal-backend-tests`. It is test infrastructure for the shared
`runes-fractal-renderer` helper library, not a separate example application.

Common invocations after building:

```sh
./build/examples/runes-recording
./build/examples/runes-simt
./build/examples/runes-command-system
./build/examples/runes-streams interpreter
```

Use `./build/examples/runes-streams metal` when Metal is enabled and available.
With Vulkan enabled, use `runes-streams vulkan`, `runes-offscreen-triangle vulkan`,
or `runes-fractal --backend vulkan`. The window option builds the GLFW 3.4 adapter
on Windows/Linux; `RUNES_GLFW_PLATFORM=x11` or `wayland` selects a Linux platform.
See [Vulkan dependencies](build.md#vulkan-dependencies) for build requirements.
The source examples illustrate local error handling; they do not all use the
same exit code for an unavailable GPU. Follow CTest's skip reporting when
interpreting automated checks.

The triangle example interpolates UV coordinates and records a sampling Callable
that captures an 8x8 checker texture, sampler and tint uniform. The fragment
calls it with the interpolated coordinates. `bind(vb, ib)` automatically binds
those retained resources. The default white tint preserves the checker colors.
Run the example from a writable directory; it writes `triangle.ppm` there.

The fractal factory records separate escape-count and palette Callables. Its
predicate-lambda `while_` updates explicit state variables; `next_y` remains a
snapshot of the old x/y values. Captured camera/iteration uniforms are read
once per pixel. Their contents can change per frame, while the output texture
remains an explicit argument so resizing does not require recording a new kernel.

The renderer, semantic tests and cost benchmark use the same internal factories
in `examples/common/compute_workloads.hpp` and `graphics_workloads.hpp`. These
headers are source-checkout example helpers, not installed public APIs.

## Integer reduction

```sh
./build/examples/runes-reduction --backend interpreter --count 4097
./build/examples/runes-reduction --backend vulkan --count 4097
./build/examples/runes-reduction --backend metal --count 4097
```

`runes-reduction` defaults to Interpreter and 4097 values; `--count 0` returns
zero without a dispatch. A captured-input Callable reads each `u32` value or
returns zero for a tail lane. All 64 lanes write their value to threadgroup
memory and reach one top-level barrier. Lane zero then adds the 64 shared
values and writes one `u32` partial. After readback the host combines the
partials into a `uint64_t` result and checks a scalar reference.

The helper rejects a group whose sum exceeds `u32` capacity before dispatch;
it does not silently wrap. The host total can exceed 32 bits. This example
illustrates capture ownership, bounds handling and group synchronization; its
serial per-group sum is not intended as a tuned parallel reduction.

## Fractal configuration

The fractal executable renders an FP32 Mandelbrot kernel with a 16x8
threadgroup. Renderer state and submission code live in
`examples/fractal/fractal.cpp`; the kernel factory is in
`examples/common/compute_workloads.hpp`; Cocoa window/input adaptation lives in
`examples/platform/cocoa_fractal_window.mm`. The renderer depends on Runtime;
window display uses the public swapchain API and does not require Graphics.

```sh
cmake -S . -B build-fractal -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_BUILD_WINDOW_EXAMPLE=ON -DRUNES_ENABLE_GRAPHICS=OFF
cmake --build build-fractal --target runes-fractal --parallel
open build-fractal/examples/runes-fractal.app
```

This configuration needs Metal on macOS. Its command-line executable is
`build-fractal/examples/runes-fractal.app/Contents/MacOS/runes-fractal`.
Without the window option, the executable is `build/examples/runes-fractal`
for a build named `build`. With Metal disabled, use `--benchmark` to run on the
interpreter.

## Fractal command line

| Option | Default | Meaning / accepted range |
| --- | --- | --- |
| `--help` | Off | Print available options and exit |
| `--backend NAME` | First compiled backend in order: `metal`, `vulkan`, `interpreter` | Select a registered backend; Interpreter requires headless mode |
| `--benchmark` | Off | Fixed-view headless workload; no drawable or display synchronization |
| `--width N`, `--height N` | 960, 640 | 16..4096; Cocoa points in window mode, compute pixels in benchmark mode |
| `--iterations N` | 256 | Escape iteration cap, 1..4096 |
| `--frames N` | 0 | 0..10000; zero means unlimited window mode or 120 measured benchmark frames |
| `--warmup N` | 10 | 0..1000 frames excluded from reported measurements |
| `--vsync` | Off | Enable display synchronization in window mode |
| `--uncapped` | On | Disable display synchronization; the later VSync flag wins if both are supplied |

Invalid integers, unknown numeric options and out-of-range settings fail with
an error. An unavailable/unregistered requested backend exits with code 77.
Window mode fails when the backend cannot present or window support was not
compiled in. The parser still validates numeric options supplied with `--help`.

## Window behavior

The window begins a repeating camera tour and palette animation immediately.
Dragging or scrolling takes over the camera and pauses animation. Texture
extents track backing pixels, scaled by the resolution setting and clamped to
16..4096 per axis. Ordinary frames reuse the existing pipeline and texture;
resize allocates a texture for the new extent. FP32 arithmetic limits useful
deep-zoom precision.

| Input | Action |
| --- | --- |
| Space | Pause/resume tour and palette; compute continues |
| Mouse drag | Pan and pause the automatic animation |
| Scroll wheel | Zoom around the cursor and pause animation |
| `+` / `-` | Double/halve the iteration cap, clamped to 1..4096 |
| `[` / `]` | Change compute resolution by 25 percentage points, within 25%..100% |
| `V` | Toggle VSync |
| `R` | Reset the view and restart animation |
| Escape | Close the window |

At most two frames remain in flight. Completion notifications drive active
frames; a 0.25-second timer also retries when the window becomes visible or a
drawable becomes available. Rendering pauses while minimized or fully
occluded. VSync is off by default, but actual throughput is still limited by
execution, the compositor and drawable availability.

For a bounded native window check, run the bundle executable directly:

```sh
env MTL_DEBUG_LAYER=1 \
  ./build-fractal/examples/runes-fractal.app/Contents/MacOS/runes-fractal \
  --width 320 --height 240 --iterations 32 --warmup 2 --frames 8 --uncapped
```

Use `--vsync` to exercise synchronized presentation. A working desktop session
is required; the mock presentation test does not replace this native check.

## Headless benchmarks

For a small CPU run with no Metal dependency:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_ENABLE_METAL=OFF -DRUNES_ENABLE_GRAPHICS=OFF
cmake --build build-cpu --target runes-fractal --parallel
./build-cpu/examples/runes-fractal --benchmark --backend interpreter \
  --width 32 --height 32 --iterations 16 --warmup 1 --frames 3
```

For Metal using the window-enabled build:

```sh
./build-fractal/examples/runes-fractal.app/Contents/MacOS/runes-fractal \
  --benchmark --backend metal --width 1920 --height 1080 \
  --iterations 256 --warmup 10 --frames 120
```

Benchmark mode keeps the initial view/palette fixed and waits for completion
and statistics callbacks after each frame. Each frame contains uniform update
and compute, with no drawable acquisition or display pass. One explicit
readback after measurement checks finite pixels, color range and written alpha,
and prints a weighted RGB checksum. Compare runs with the same view, resolution,
iteration count, backend, build configuration and other GPU load.

## Timing definitions

| Metric | Definition |
| --- | --- |
| Compile | Time for constructing/compiling the renderer's pipeline, reported separately from frames |
| GPU ms | Optional backend whole-command-buffer time; window frames include transfer, compute and display, benchmark frames include transfer and compute |
| Wall ms | From start of frame command recording to its completion callback; includes record/submit, queueing and execution |
| Completed FPS | Command-buffer completions per elapsed time; not display presentation timestamps |
| GPU throughput | Pixels divided by median GPU milliseconds, reported as Mpixel/s |
| Explicit readback | Time for the final transfer/submission/wait outside measured frames |

The HUD averages GPU/wall values over at most 120 recent frames. Measured runs
report post-warmup median and P95. Window wall time includes drawable acquisition
at present recording, but excludes preceding texture rebuilds and is not full
input-to-display latency. Runtime `SubmissionProfile::elapsed_ms` begins later,
at backend enqueue; it differs from the example's wall metric.

Interpreter output marks GPU time unavailable. The serial headless loop measures
per-frame latency, not maximum pipelined throughput. Animated window workloads
change over time, so their HUD is not a fixed-work performance comparison.

See [DSL cost measurements](examples.md#dsl-recording-and-compilation) for construction, finalization, generated
code and pipeline cache measurements using the same real-workload factories.

## Structural hash benchmark

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DRUNES_BUILD_BENCHMARKS=ON
cmake --build build-bench --target runes-hash-benchmark --parallel
./build-bench/runes-hash-benchmark
```

The executable compares text-based and structural hashing on the same generated
IR, reporting microseconds per hash and their ratio. It measures hashing alone;
it does not measure complete pipeline compilation or kernel execution. The
text hash is a benchmark reference implementation. Record fresh results for
the environment being evaluated rather than treating a previous run as a
project performance guarantee.

## Interpreter dispatch

`runes-interpreter-benchmark`, built from `benchmarks/interpreter_dispatch.cpp`,
measures CPU execution from `Stream::submit` through successful completion of
`Submission::wait`. Kernel compilation, resource preparation, command recording
and readback verification are outside the timer. Every warmup and measured
dispatch is checked against an independent host reference.

```sh
cmake -S . -B build-dispatch -DCMAKE_BUILD_TYPE=Release -DRUNES_BUILD_BENCHMARKS=ON
cmake --build build-dispatch --config Release --target runes-interpreter-benchmark
cmake -E make_directory out/benchmarks
build-dispatch/runes-interpreter-benchmark > out/benchmarks/dispatch.jsonl
```

The executable is at the build root, or its `Release/` subdirectory for
multi-configuration generators; Windows adds `.exe`. Use the platform compiler
and dependency setup in [Build](build.md).

The default is three warmups and thirty samples per case: one-lane and
4,096-lane arithmetic/DAG evaluation, fractal, shared-memory reduction, nested
workgroup barriers and linear/repeating texture sampling. JSONL contains the
configure-time Git revision and dirty state, compiler/configuration, dispatch/group dimensions,
all raw microsecond samples, median, nearest-rank P95 and verification status.
Record the machine and operating system alongside the output when the CPU
environment variable is unavailable.

`--smoke` uses smaller workloads, one warmup and two samples. `--filter TEXT`
selects case names. `--warmup N` and `--samples N` override the counts; for
example, `--filter arithmetic_1 --warmup 100 --samples 10000` helps distinguish
short-dispatch effects from host scheduling noise. These diagnostic settings
must be applied equally to both versions and reported separately from default
measurements.

Compare baseline and candidate on the same device/compiler in alternating
pairs. Keep raw samples and same-binary controls, verify output equivalence,
and report distributions across repeated runs. Prepare both executables
before timing, reconfigure after commits to refresh provenance, and avoid
concurrent builds during measurements.

## DSL recording and compilation

`runes-dsl-benchmark` measures the current DSL and shader compilation APIs. The call-policy workloads also compare execution batches on the selected backend.

Build the optional target in Release mode. The default runtime is the Interpreter; graphics code generation is included when Graphics is enabled. SPIR-V and native backend measurements are available only when those components were built. Shared example factories are header-only, so `RUNES_BUILD_EXAMPLES=OFF` does not disable the benchmark's real workloads.

```sh
cmake -S . -B build-cost -DCMAKE_BUILD_TYPE=Release -DRUNES_BUILD_BENCHMARKS=ON
cmake --build build-cost --config Release --target runes-dsl-benchmark
build-cost/benchmarks/runes-dsl-benchmark --output out/benchmarks/interpreter --cpu "CPU model"
```

On multi-configuration generators the executable is in `build-cost/benchmarks/Release/`. Windows adds `.exe`. Enable Vulkan with `RUNES_ENABLE_VULKAN=ON` and the project's documented dependency prefix, then run with `--backend vulkan`. A build with the LLVM CPU backend accepts `--backend cpu` and disables persistent object caching for this benchmark. On macOS, a Metal build accepts `--backend metal`. Supply `--driver "version"` to preserve the driver version alongside the device name. Use `--environment "OS version; run conditions"` to record the operating system version and any known power/load settings. Each run also records its start time as Unix seconds. Missing CPU, driver or environment information is explicitly reported as unspecified/unreported.

`--smoke` reduces workload sizes and uses one warmup, two samples, and two Runes-cache misses. It checks the harness and output format; its timings are not performance evidence. `--filter TEXT` selects workload names for diagnosis. Full runs use three warmups, thirty CPU/API samples, and seven Runes-cache misses. Progress goes to stderr, and each completed workload is flushed to JSONL.

### What is measured

| Field | Boundary |
|---|---|
| construction | Complete kernel/shader factory call. Includes any Callable definitions made by that factory, entry recording, and source-graph validation. Graphics shaders also finalize; compute expansion for inspection occurs outside this timer. |
| callable_setup_us | One-time preparation of the deliberately pre-recorded synthetic Callable. Excluded from repeated construction and reported separately. |
| finalize_inclusive | Repeated `ir::lower_entry` on the same immutable source graph: source validation, expansion, and flat validation. Repeats validation and, for graphics, finalization already measured during construction; do not add these times. |
| msl_api | Complete compute `compile_msl` or linked graphics `compile_graphics_msl`, including validation, bindings and generation. |
| spirv_api | Complete `compile_spirv` API, including IR validation, generation, assembly, SPIR-V validation and disassembly. Graphics includes both stages with the same layout/varying map as native compilation. |
| device_compile_uncached_api | Interpreter or LLVM CPU `Device::compile` with no persistent object cache. These backends have no graphics compiler. |
| batch_submit_wait | Wall time from `Device::submit` through successful completion of `Submission::wait` on the call-policy workloads. |
| batch_gpu | Optional whole-batch GPU interval from `Submission::profile().gpu_ms` converted to microseconds. Recorded only when every measured submission provides a valid timestamp. |
| runes_cache_miss_compile_api | Native public device compile on a separate, unexecuted fixture. Each returned pipeline is released before the next sample, expiring the backend's weak cache entry. |
| runes_cache_hit_compile_api | Repeated public device compile while the first compiled pipeline remains alive. |

Resources, devices, semantic verification, result destruction and report formatting are outside the relevant timed calls. Returned codegen artifacts remain alive until after the timestamp. Native timings include the complete API path, not just driver compilation. Driver caches are not cleared or controlled. Call-policy execution uses a single compiled shader across warmup and measured batches. Kernel compilation, uploads, command encoding, profile retrieval and readback stay outside the batch timers.

### Workloads and equivalence

- Arithmetic chains of 64, 512 and 4096 steps compare compound assignment with an explicit copy of each intermediate result.
- Read-only reuse compares equivalent immutable Value handles. Copies record no IR.
- One, eight and sixty-four Callable invocations at depths one and four compare pre-recorded device functions with the same handwritten arithmetic.
- Six-field Struct round trips include a float4 and float2x2, comparing direct construction with value parameters and multiple Callable results.
- `--filter call_policy` compares `Inline`, `Auto` and `Preserve` on scalar and six-field helpers. The full run uses one, eight and sixty-four call sites at depths one and four. The smoke run uses four sites at depth two. Each level increments one scalar. The struct also carries the other fields, including its vector and matrix, across each call. Each policy must match the host result and the Inline baseline.
- Fractal, integer reduction and textured triangle use the factories in `examples/common/`. These are the same algorithms used by the real examples, not benchmark-only substitutes.
- `multi_texture` alternates direct reads and sampling across 8, 32 and 128 distinct textures, with 16 reads per texture and an exact host sum. Use `--filter multi_texture` to examine how resource count affects `msl_api`, including the transition to argument buffers.

Every compute workload executes once against a host reference before timing. Paired outputs are also compared before collecting the second variant's timing samples. Integer reduction checks all partial sums and a uint64 host total. The native graphics run checks two textured interior pixels and the untouched background. Portable graphics explicitly records `semantic_verification: null`, because Interpreter has no raster execution; linked MSL and optional SPIR-V validation still run. Compilation success is not reported as pixel correctness.

Source graph counts deduplicate shared Callable objects by pointer identity. The historical `flat_ir` field covers all nodes and statements in the lowered graph, including any retained definitions. Policy workloads use the selected policy for lowering, preparation, offline code generation and device compilation. `source_graph.calls` counts recorded sites. `prepared_ir.calls` counts executable call statements, and `prepared_ir.retained_functions` counts helper bodies. The per-policy fields `inline_decisions`, `retained_decisions` and `call_reasons` report offline compiler preparation decisions. Device compilation also applies [backend qualification](backends.md#compute-callables), so runtime Auto currently inlines calls retained in the offline measurements. A nested site can produce multiple decisions when its caller is inlined. These are static counts. MSL and SPIR-V sizes use lowered IR before shared optimization. Local-to-local initializers and assignments are recorded as **copy candidates**: required snapshots and value parameters also appear in these counts. Generated sizes are UTF-8 MSL bytes, SPIR-V word bytes, and diagnostic SPIR-V assembly bytes. They are not resident memory or native binary size.

### Comparing call policy execution

```sh
build-cost/benchmarks/runes-dsl-benchmark --backend vulkan --filter call_policy --output out/benchmarks/policy-vulkan
build-cost/benchmarks/runes-dsl-benchmark --backend cpu --filter call_policy --output out/benchmarks/policy-cpu
```

Each sample uses one submission containing four dispatches of 4,096 items
on native backends or 128 on Interpreter. Smoke uses two dispatches of
64 items. The input includes the lane index and each lane writes a separate
record. The final readback checks every field against the host reference.
Each dispatch overwrites the same output buffer, so the batch includes
ordered writes and their synchronization costs.

The JSONL includes `runtime_ir` from the actual shader, `items_per_dispatch`
and `dispatches_per_batch`. Multiply those counts and divide by the batch
duration in microseconds for millions of items per second. Compare the same
metric and workload on one backend. Host duration includes queueing and
completion overhead. An unavailable GPU duration is omitted, including on CPU
and Interpreter. Optional `artifact_bytes` measures the LLVM object, SPIR-V
binary or MSL source reported during device compilation, depending on backend.

### Reports

`--output PREFIX` creates `PREFIX.jsonl` and `PREFIX.md`. JSONL records the source revision and dirty state at CMake configure time, compiler, build type, NDEBUG, platform, CPU, device, driver, options, sample counts, verification inputs/outputs, graph statistics, and every timed sample. Reconfigure after committing before recording a published result so this provenance describes the binary that was built.

Markdown reports CPU/API median and P95, native cache-miss median and range, and paired structural/code-size differences. The generated observations are evidence, not an automatic optimization recommendation. Review full Release measurements for the real examples before deciding whether a measured copying cost warrants a later optimization task. An older revision comparison requires equivalent verified workloads and the same machine, compiler and options; these current-only pairs do not estimate the old DSL's performance.

When tests and benchmarks are both enabled, `runes.dsl_benchmark.smoke` runs the portable harness and validates its JSONL schema, sample counts, semantic results and paired equivalence. Missing optional backends are represented as unavailable metrics, not zero-cost measurements.

## Verification coverage

`runes.example_workloads` checks the shared fractal factory against independent
FP32 scalar pixels across changing uniforms and output extents. It checks exact
reduction totals and each group partial for empty, singleton, 63/64/65-element,
multi-group and tail inputs, including a host total above 32 bits. Native
`.vulkan`/`.metal` variants render the same textured shaders and verify two
interior texels multiplied by tint, plus an untouched background pixel.
The portable variant validates the graphics recording when Graphics is built.

`runes.fractal.interpreter` exercises the portable path;
`runes.fractal.metal` checks a non-divisible dispatch, timestamps and pixel
validity. `runes.fractal.backends` compares both available backends with an
independent scalar reference on three bounded low-iteration views (tolerance
`1e-6`). `runes.fractal.invalid_size` checks rejected dimensions. These cases
are bounded correctness checks, not a precision proof for every Mandelbrot
boundary point.

`runes.presentation` checks mock surface ownership, drawable absence,
configuration, lifetimes and compute/present dependencies.
`runes.submission` and its Metal variant cover completion/timing behavior.
Full configuration and skip semantics are in [verification](build.md#verification).
