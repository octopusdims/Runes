# Explicit batch algorithms

Enable `RUNES_ENABLE_ALGORITHMS` and link `Runes::Algorithms`. Include
`runes/algorithms.hpp`. This optional component depends on Runtime, not on a
particular backend. `runes/algorithms/host.hpp` is independently header-only.

`ArrayView<T, Access>` describes a retained buffer, element offset and count.
`SoAView<N, Access>` describes N retained float component buffers with the same
logical offset/count. Views are checked during preparation: lengths, u32 index
range, storage bounds, device identity, and output aliasing must agree.

`prepare_map(device, inputs_tuple, outputs_tuple, function)` records a pointwise
function returning a tuple of values. All reads are snapshots before any output
write. Exact in-place ranges are supported; partial overlaps and overlapping
outputs are rejected. `host_map` uses tuples of spans with the same length and
aliasing rules, without Runtime dependencies.
The function must be pointwise: use its supplied values for input and return all
outputs in the tuple. Captured resources are outside the view/alias contract;
the caller is responsible for their bounds, lifetime and read/write hazards.

`prepare_gather(device, inputs_tuple, indices, outputs_tuple, status)` gathers
multiple fields using one u32 index per output. Status is a caller-owned u32
output view: 0 means success; 1 means out of bounds, with destination values left
unchanged. Status checking requires the caller's explicit completion/readback.
Gather rejects all source/output overlap, including indices and status.

`prepare_reduce_sum/min/max(device, input, output, workspace)` supports float
and u32, producing one element. Allocate the workspace explicitly using
`reduction_workspace_size(count)` elements. Sum's empty identity is zero;
min/max use positive/negative infinity for float and the integer limits for u32.
Floating extremes select the left operand on ties/unordered comparisons.
Reduction uses a fixed adjacent-pair tree in chunks of 64. CPU/interpreter use
scalar expressions; Metal/Vulkan use shared memory and full groups. Additional
passes use disjoint workspace ranges. Integer sum wraps modulo 2^32.

Factories return `expected<Prepared, Error>` and do not execute device work.
Prepared objects retain their bound resources and compiled pipelines. Reuse
them for the same buffers, or prepare a new object for different bindings.
Preparation compiles the 64-thread variant used by encoding, so the first
submission does not defer compilation of that workgroup variant.
`prepared.encode(encoder)` only appends dispatches; the caller submits and waits.
An empty map/gather appends nothing. An empty reduction still writes its identity.
Concurrent reductions must use distinct workspaces and output ranges.

Within a map, a DSL scalar can multiply a vector element directly, as in
`color * exposure`. Views still require matching element counts. Shorter
inputs do not repeat across a batch. This component has no lazy graph, implicit
synchronization, cross-kernel fusion, scan, scatter, or compaction.
