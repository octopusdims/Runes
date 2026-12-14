# Batch algorithms

[Manual index](README.md) · [API index](api.md#entry-headers)

`Runes::Algorithms` provides prepared, explicit-submission batch primitives (`map`, `gather`, and `reduce_sum`/`min`/`max`) built on top of `Runes::Runtime`. Enable `-DRUNES_ENABLE_ALGORITHMS=ON`, include `<runes/algorithms.hpp>`, and link `Runes::Algorithms` plus your backend.

For CPU spans with no Runtime dependency at all, `<runes/algorithms/host.hpp>` is header-only and provides `algorithms::host_map`.

## Views and quick example

Views wrap a retained buffer slice (`offset`, `count`) and validate bounds, device ownership, and aliasing up front during `prepare_*`:

- `ArrayView<T, Access>` — created with `algorithms::read_view(buf[, off, count])` or `algorithms::write_view(buf[, off, count])`.
- `SoAView<N, Access>` — bundles `N` separate `float` component buffers sharing the same logical slice.

```cpp
#include <runes/algorithms.hpp>
#include <runes/backends/interpreter.hpp>

using namespace runes;

auto device = interpreter::create_device();
auto xs = *device.create_buffer<float>(std::array{1.f, 2.f, 3.f, 4.f});
auto ys = device.create_buffer<float>(4u);
auto sum_out = device.create_buffer<float>(1u);
auto scratch = device.create_buffer<float>(algorithms::reduction_workspace_size(4u));

// 1. Prepare pipelines once (compiles the 64-lane shader up front; executes nothing yet).
auto mapped = *algorithms::prepare_map(
    device,
    std::tuple{algorithms::read_view(xs)},
    std::tuple{algorithms::write_view(ys)},
    [](Float x) { return std::tuple{x * 2.f + 1.f}; });

auto reduced = *algorithms::prepare_reduce_sum(
    device,
    algorithms::read_view(ys),
    algorithms::write_view(sum_out),
    algorithms::write_view(scratch));

// 2. Encode into any CommandEncoder, then submit and wait as usual.
CommandEncoder commands;
(void)mapped.encode(commands);
(void)reduced.encode(commands);
(void)device.submit(std::move(commands))->wait();
```

## Available operations

### `prepare_map` and `host_map`

`prepare_map(device, inputs_tuple, outputs_tuple, fn)` records a pointwise transform returning a `std::tuple` of output values.
- All input views are read before any output is written. Exact in-place ranges (`input == output`) are allowed; partial overlaps and overlapping outputs are rejected.
- Input views must have equal lengths (shorter inputs do not auto-broadcast; scalar values can multiply vectors inside `fn`, e.g. `color * exposure`).
- `algorithms::host_map` applies the same pointwise contract directly to tuples of `std::span`s on the host.

### `prepare_gather`

`prepare_gather(device, inputs_tuple, indices, outputs_tuple, status)` gathers multiple input views using one `uint32_t` index per output element.
- `status` is a caller-owned `uint32_t` write view: `0` means valid gather; `1` means index out of bounds (destination outputs left untouched).
- All source, index, output, and status views must be disjoint.

### `prepare_reduce_sum`, `prepare_reduce_min`, `prepare_reduce_max`

Reduces a `float` or `uint32_t` view down to a single element using a fixed 64-element adjacent-pair tree (shared memory on Metal/Vulkan, scalar passes on CPU/Interpreter).
- Allocate the workspace buffer with `algorithms::reduction_workspace_size(count)` elements; concurrent reductions need distinct workspaces.
- Empty input identities: `0` for sum, `+inf`/`UINT32_MAX` for min, `-inf`/`0` for max. Float min/max keep the left operand on ties or NaN; `uint32_t` sum wraps modulo 2³².

## Lifetime and scope

`prepare_*` returns `std::expected<Prepared, Error>` and never submits work. The prepared handle retains its compiled pipeline and bound views, so you can call `prepared.encode(encoder)` repeatedly for the same buffers.

There is no lazy execution graph, implicit synchronization, cross-kernel fusion, scan, scatter, or stream compaction—encode multiple prepared steps into one `CommandEncoder` and submit explicitly.
