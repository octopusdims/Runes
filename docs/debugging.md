# Debugging compute kernels

## Run the example

Link `Runes::Debug` and the execution backend. The [example](../examples/12_debug.cpp)
uses `Runes::Interpreter` and needs no GPU. From the Runes checkout, run

```sh
cmake -S . -B build/debug-tools -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug-tools --config Debug --target runes-debug runes-debug-tests
ctest --test-dir build/debug-tools -C Debug -V -R '^runes[.]debug'
```

Open the Runes directory in VS Code and run **Runes export diagnostics and trace**
for the same build and tests. The example prints events for dispatch ID
`(1,0,0)`, limits device printing to three messages and reports one dropped
message. CTest writes its artifacts to `build/debug-tools/examples/debug-output`.
When running `runes-debug` directly, pass an output directory as its first argument.

## Choose artifacts

```cpp
#include <runes/debug.hpp>
#include <runes/backends/interpreter.hpp>
using namespace runes;

DebugOptions debug{.ast = true, .ir_before = true, .ir_after = true,
                   .msl = debug_msl_available(), .spirv = debug_spirv_available(),
                   .timings = true, .regions = true, .trace_id = DispatchSize{1, 0, 0}};
auto trace = debug.make_trace();
auto device = interpreter::create_debug_device(trace);
auto pipeline = compile_debug(device, kernel, "debug/transform", debug);
```

`compile_debug` returns the same typed pipeline result as `device.compile`.
Pass ordinary `CompileOptions` as the fifth argument. Selected files are
overwritten, so give concurrent compilations separate directories. Export
failures propagate through the result. For an already compiled pipeline,
pass its recording, prepared IR and original compile options to
`export_diagnostics(directory, debug, kernel.recording(), *pipeline.prepared_ir(), options)`.
To export timings or regions after compilation, supply `options.diagnostics`
before compiling and keep the sink alive through export.

| Option | Output | Meaning |
| --- | --- | --- |
| `ast` | `kernel.ast` | Recorded functions and call sites |
| `ir_before` | `before.ir` | Separate lowering with the same call policy and optimization disabled |
| `ir_after` | `after.ir` | Prepared IR of the actual pipeline |
| `msl` | `kernel.metal` | Offline Metal source from the prepared IR |
| `spirv` | `kernel.spv`, `kernel.spvasm` | Offline SPIR-V binary and assembly |
| `timings` | `timings.txt` | Recording, validation, optimization passes, backend lowering and cache status |
| `regions` | `regions.txt` | Inclusive host time and node count for each `record_region("name", [&] { ... });` |

Enable generators at configure time with `RUNES_ENABLE_CODEGEN_MSL` and
`RUNES_ENABLE_CODEGEN_SPIRV`. Requesting an unavailable generator returns
`ErrorCode::unsupported`. Offline output uses the generators' portable
resource limits. A native pipeline may use different binding layouts or
device-specific specialization. Compilation timings exclude diagnostic export.

## Follow one interpreter lane

Set `trace_id` to a zero-based global dispatch coordinate. Specify all three
coordinates, using zero for inactive axes. Wait for submission completion,
then inspect `trace->events()` or print `trace->format()`. Each event contains
its coordinate, source location, operation, target ID, optional index and value.
Branches record the chosen condition. Resource operations use parameter IDs.
Locals use IR IDs, which can be looked up in `after.ir`. Optimizations may
remove intermediate values or branches. For a closer view of the recorded
program pass `{.optimize_ir = false}` to `compile_debug`. Generated statements
can lack a source position and arithmetic may inherit the operand location.
Use `variable.store(value)` when the exact assignment line matters. C++
assignment operators cannot accept a default source location parameter.

The sink records successive dispatches on that device up to `trace_limit`
(4096 events by default). Formatted output reports truncation. Call
`trace->clear()` after waiting to isolate the next dispatch. Concurrent
submissions can interleave. Without `trace_id`, `make_trace()` returns null.

## Print values from a device

```cpp
DebugPrintBuffer log{device, {.print_capacity = 128}};
Kernel1D inspect = [log](BufferRead<float3> colors) {
    const auto i = dispatch_id().x;
    if_(i < colors.size(), [&] { debug_print(log, colors.read(i)); });
};
// Compile, dispatch, then wait for the submission.
auto report = log.read();
if (report) std::cout << report->format();
```

The log captures a 32-bit atomic counter and two `uint4` rows per message.
It supports scalar and vector float, signed integer, unsigned integer and
boolean values. Each entry includes dispatch coordinates and the calling
line. Ordering follows atomic reservations, which can differ across GPU runs.
When the capacity is exhausted, later messages only increment the counter.
`report->dropped` exposes the overflow count. Call `log.reset()` after completion
to reuse the storage. Keep the number of attempted prints between resets below
2³² to avoid counter wraparound.

`DebugOptions{}` selects no exports, no trace and zero print capacity.
With zero capacity the log allocates no resources and `debug_print` records
no instructions. C++ still evaluates function arguments. Guard debug-only
computations with `if (log.enabled())` at recording time.

## Check plain returns in device branches

Inside a DollarSyntax body, C++ `return;` exits the host lambda. Write
`$return();` to exit the device function. The optional AST check examines
`$if`, `$elif`, `$else`, `$while`, `$for` and `$loop`. It ignores returns
owned by a nested ordinary lambda.

```sh
cmake -S . -B build/lint -DRUNES_ENABLE_LINT=ON
cmake --build build/lint --target runes-lint
ctest --test-dir build/lint --output-on-failure -R '^runes[.]lint'
python3 tools/runes-lint.py examples/02_control_flow.cpp
python3 tools/runes-lint.py -p build/with-compile-commands path/to/kernel.cpp
```

Only the lint workflow requires Python 3.9+ and `clang-query` with C++23
headers. Set `RUNES_CLANG_QUERY` if the executable has a version suffix.
Configure `RUNES_LINT_SOURCES` with a semicolon-separated list of absolute
paths to replace the example and syntax test checked by the target. The
VS Code **Runes lint active C++ file** task uses the standalone flags.
Use `-p` with a compilation database for application-specific include paths
and defines. Lint checks the selected translation units and active preprocessor
configuration. Exit codes are 0 for clean input, 1 for findings, 2 for tool errors.
