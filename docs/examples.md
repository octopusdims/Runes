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
| `runes-control-flow` | `examples/02_control_flow.cpp` | Compiler must accept DollarSyntax; run control flow on Interpreter |
| `runes-simt` | `examples/03_simt.cpp` | Interpreter histogram with shared memory/barrier and atomic operations |
| `runes-metal-compute` | `examples/04_metal_compute.cpp` | Metal target enabled and a native device available |
| `runes-command-system` | `examples/05_command_system.cpp` | Interpreter dispatch/copy dependencies and asynchronous submission |
| `runes-offscreen-triangle` | `examples/06_offscreen_triangle.cpp` | Graphics and Metal/Vulkan; UV interpolation and a sample callable capturing a checker texture, sampler and tint; write `triangle.ppm` |
| `runes-cametal-layer` | `examples/06_cametal_layer.mm` | Apple, Graphics and window option; native execution needs Metal |
| `runes-streams` | `examples/07_streams.cpp` | Explicit backend selection, streams/events and readback; defaults to Interpreter |
| `runes-fractal` | `examples/08_fractal.cpp` | Headless Interpreter/Metal/Vulkan; optional Cocoa or GLFW window |
| `runes-reduction` | `examples/09_reduction.cpp` | Interpreter/Metal/Vulkan; exact integer group partials with host aggregation |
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
| `--backend NAME` | `metal` if compiled in, otherwise `interpreter` | Select a registered backend; Interpreter requires headless mode |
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
