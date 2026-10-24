# Native subgroup primitives

`<runes/dsl/subgroup.hpp>` provides `subgroup_size()`,
`subgroup_lane_id()` and `subgroup_sum(Float)`. They are compute-only advanced
operations. Query `ComputeFeatures::subgroup.size_query`, `lane_id_query` and
`sum_f32` before selecting them; each operation requires known, supported,
enabled and lowered support. CPU, Interpreter and custom backends without the
extension reject compilation with `unsupported`. Ordinary kernels do not query
these optional capabilities.

The size query reports the native subgroup width; it is not the count of active
invocations. Lane IDs index that width. Width is not fixed across devices, and
Metal reports it per pipeline. Query-only kernels can use partial threadgroups.
The API does not promise a mapping from local invocation IDs to subgroup lanes.
See Apple's [threadgroup and SIMD-group documentation](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)
and the [Vulkan subgroup guide](https://docs.vulkan.org/guide/latest/subgroups.html).

`subgroup_sum` adds participating invocations' FP32 values within one subgroup.
Reduction order is backend-dependent and may reassociate floating-point sums.
It returns a snapshot: reusing the result does not execute another reduction.
It is not a memory barrier and does not provide ordering for shared or storage
memory accesses.

Every sum must execute under provably **workgroup-uniform control flow**.
Validation checks the recorded Callable graph with actual argument and reference
alias information, then checks the expanded entry during compilation.
Constants, uniforms and group IDs can control enclosing
branches and loops. Memory reads, invocation IDs and subgroup query/reduction
results are conservatively divergent for this analysis. Divergent exits that
can skip a collective are rejected. Kernels containing a collective cannot use
early return. Mask data loads into a local initialized with zero, reconverge,
and call the sum unconditionally. This stronger workgroup requirement uses the
core convergence rule; it does not promise subgroup-only convergence from
`VK_KHR_shader_subgroup_uniform_control_flow`.
[The official guide explains that distinction](https://docs.vulkan.org/guide/latest/extensions/VK_KHR_shader_subgroup_uniform_control_flow.html).

Kernels with sums require complete threadgroups. Round the dispatch up and mask
data accesses, without branching around the sum. This requirement does not
guarantee that the threadgroup is an integer multiple of native subgroup width;
a subgroup may still contain fewer participating lanes than its reported width.
Legacy flat-barrier kernels retain their existing partial-group behavior.

The IR has dedicated subgroup node kinds. A sum is an anchored effect with a
scoped result, so dead-expression removal, copy propagation and expression
memoization cannot move, duplicate or drop it as ordinary math. MSL lowers it to
`simd_sum`; SPIR-V uses `OpGroupNonUniformFAdd` with subgroup scope and reduction
operation. Sum kernels bypass the legacy generated lane-bounds selection;
runtime validation enforces complete groups at record and submit. Subgroup nodes
and compile options participate in structural cache keys. Ordinary
MSL kernel signatures gain no subgroup parameters.
