# Debugging compute kernels

[Manual index](README.md) · [Examples](examples.md)

`Runes::Debug` gives you three tools to diagnose a kernel without changing backend code: exporting compilation artifacts (AST, IR, MSL, SPIR-V, and pass timings), tracing a single lane on the interpreter, and printing values from any device backend into a bounded log buffer.

For DollarSyntax users, Runes also ships `runes-lint` to catch accidental C++ `return` statements inside `$if`/`$for`/`$while` blocks.

## Exporting compilation artifacts

Link `Runes::Debug` alongside your backend and pass `DebugOptions` to `compile_debug`:

```cpp
#include <runes/backends/interpreter.hpp>
#include <runes/debug.hpp>

using namespace runes;

DebugOptions options{
    .ast = true,
    .ir_before = true,
    .ir_after = true,
    .msl = debug_msl_available(),
    .spirv = debug_spirv_available(),
    .timings = true,
    .regions = true,
    .trace_id = DispatchSize{1, 0, 0},
};
auto trace = options.make_trace();
auto device = interpreter::create_debug_device(trace);
auto shader = compile_debug(device, kernel, "out/debug/transform", options);
```

`compile_debug` returns the same `std::expected<Shader, Error>` as `device.compile` and accepts `CompileOptions` as an optional fifth argument. Selected files in the target directory are overwritten, so give concurrent compilations separate directories.

| Option | File written | Contents |
| --- | --- | --- |
| `ast` | `kernel.ast` | Recorded source functions and call sites |
| `ir_before` | `before.ir` | Lowered IR with optimization disabled (same call policy) |
| `ir_after` | `after.ir` | Final prepared IR compiled by the backend |
| `msl` | `kernel.metal` | Offline MSL source (requires `RUNES_ENABLE_CODEGEN_MSL=ON`) |
| `spirv` | `kernel.spv`, `kernel.spvasm` | Offline SPIR-V binary and disassembly (requires `RUNES_ENABLE_CODEGEN_SPIRV=ON`) |
| `timings` | `timings.txt` | Recording, validation, optimization pass, and backend timings + cache status |
| `regions` | `regions.txt` | Host recording time and node count for each `record_region("name", ...)` |

For an already-compiled pipeline, call `export_diagnostics(directory, options, kernel.recording(), *pipeline.prepared_ir(), compile_options)`. Requesting `msl` or `spirv` when that codegen target was not built returns `ErrorCode::unsupported`.

See `examples/gpu-printing/main.cpp` (`runes-gpu-printing`) for a self-contained runnable walkthrough.

## Tracing a single interpreter lane

Set `DebugOptions::trace_id` to any zero-based 3D coordinate (use `0` for unused axes) and create the device with `interpreter::create_debug_device(trace)`. After `submission->wait()`, inspect `trace->events()` or print `trace->format()`.

Each event records the dispatch coordinate, source location, operation, target ID, optional index, and resulting value:
- Branches record which arm was taken; resource accesses log their logical parameter ID; locals log IR IDs that match `after.ir`.
- Because C++ `operator=` cannot take a default `std::source_location`, call `var.store(value)` when you need the exact assignment line in the trace.
- Pass `{.optimize_ir = false}` to `compile_debug` if you want the trace to follow the unoptimized program closely.
- The trace accumulates across dispatches up to `trace_limit` (default 4,096 events) and marks truncation in its output. Call `trace->clear()` after waiting to isolate the next dispatch.

## Printing values from a device

`DebugPrintBuffer` works on every compute backend (Interpreter, CPU, Metal, and Vulkan):

```cpp
DebugPrintBuffer log{device, {.print_capacity = 128}};
Kernel1D inspect = [log](BufferRead<float3> colors) {
    const auto i = dispatch_id().x;
    if_(i < colors.size(), [&] {
        debug_print(log, colors.read(i));
    });
};
// Compile, dispatch, and wait for completion, then read on the host:
if (auto report = log.read()) {
    std::cout << report->format();
}
```

- Supported types: scalar and vector `float`, `int32_t`, `uint32_t`, and `bool`.
- Each record stores dispatch coordinates and the source line. Entries are reserved with a 32-bit atomic counter, so ordering can vary across GPU runs.
- Overflow entries increment the counter without writing past capacity and are reported in `report->dropped`. Call `log.reset()` after completion to reuse the buffer.
- When `print_capacity == 0` (the default in `DebugOptions{}`), `DebugPrintBuffer` allocates nothing and `debug_print` records no IR. Guard expensive debug-only expressions with host `if (log.enabled())`.

## Linting DollarSyntax returns (`runes-lint`)

Inside `$if`, `$elif`, `$else`, `$for`, `$while`, and `$loop`, a plain C++ `return` exits the host recording lambda instead of emitting a device return. Always write `$return()` or `$return(value)`.

Enable the optional Clang AST check (`RUNES_ENABLE_LINT=ON`; requires Python 3.9+ and `clang-query`):

```sh
cmake -S . -B build/lint -DRUNES_ENABLE_LINT=ON
cmake --build build/lint --target runes-lint
ctest --test-dir build/lint --output-on-failure -R '^runes[.]lint'
```

Or run the script directly on individual files or against a compilation database:

```sh
python3 tools/runes-lint.py examples/smallpt/smallpt.cpp
python3 tools/runes-lint.py -p build/with-compile-commands path/to/kernel.cpp
```

Set `RUNES_CLANG_QUERY` if your executable has a version suffix, and override `RUNES_LINT_SOURCES` with a semicolon-separated list of absolute paths to lint application files via the CMake target. Returns `0` when clean, `1` on findings, and `2` on tool errors.
