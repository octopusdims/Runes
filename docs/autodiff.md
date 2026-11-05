# Pure Callable automatic differentiation

`Runes::Autodiff` is an optional, host-side transform of recorded pure Callables.
It generates ordinary Runes Callable IR for first-order forward and reverse
derivatives; the resulting Callable is then used inside a normal kernel. The
transform neither executes a device workload nor uploads, submits, or waits.
It does not rerun the original C++ recording lambda.

Enable `RUNES_ENABLE_AUTODIFF=ON` when building Runes. Consumers include
`<runes/autodiff.hpp>` and link `Runes::Autodiff` in addition to their execution
backend. Installed consumers can request `find_package(Runes CONFIG REQUIRED
COMPONENTS Autodiff Interpreter)` and link `Runes::Autodiff` and
`Runes::Interpreter`. The component defaults to off and depends only on
`Runes::DSL`; ordinary kernel compilation does not invoke the AD transform.

## Public interface

Call `runes::ad::jvp`, `vjp`, or `grad` outside active DSL recording. Each returns
`std::expected<Wrapper, runes::Error>`. Inspect the error before constructing a
kernel that uses the wrapper.

```cpp
#include <runes/autodiff.hpp>
#include <runes/compute.hpp>
#include <stdexcept>
#include <utility>

using namespace runes;

Callable<float(float)> square = [](Float x) { return x * x; };
auto transformed = ad::grad(square);
if (!transformed) {
    // Handle transformed.error() before recording any dependent kernel.
    throw std::runtime_error(transformed.error().describe());
}
auto derivative = std::move(*transformed);
Kernel1D kernel = [derivative](BufferRead<float> input,
                             BufferWrite<float> output) {
    auto i = dispatch_id().x;
    output.write(i, derivative(input.read(i)).get<0>());
};
// Compile, encode, and submit kernel through the usual device API.
```

For a source `Callable<R(A...)>`, the supported public types `R` and `A` are
`float`, `float2`, `float3`, and `float4`, including their DSL Value spellings.
Factories canonicalize these to native types in the wrapper signature.
References, `Var` signature types, resources, integers, booleans, matrices,
`void`, and Struct signature types are excluded by the public constraints.

| Factory | Invocation inside DSL recording | Result |
| --- | --- | --- |
| `jvp(source, options)` | All primal arguments, then all matching tangent arguments | `Struct<R, R>`: primal, directional derivative |
| `vjp(source, options)` | All primal arguments, then one output cotangent of type `R` | `Struct<R, A...>`: primal, each input cotangent |
| `grad(source, options)` | All primal arguments; scalar `float` output required | `Struct<A...>`: input gradients, with an internal `+1` seed |

Zero-argument Callables are valid. JVP returns a zero tangent, VJP returns only
the primal, and grad returns `Struct<>`. A vector output requires JVP or VJP;
VJP uses the componentwise inner product with its supplied output cotangent.
Repeated vector components accumulate contributions to the original input
lane. `float3` contributes three logical lanes, without differentiating padding.

Wrappers are copyable and movable, have no default constructor, and expose
`operator()`, `call_at(std::source_location, ...)`, `report()`, and `dump_ast()`.
They retain their generated immutable recording, so a compiled kernel does not
depend on the lifetime of the wrapper variable or original Callable variable.
They do not expose a raw Callable adoption API. DSL values still obey the
ordinary recording-context lifetime rules.

## Accepted source language

The first-order transform accepts primitive scalar/vector expressions, local
variables, assignment, nested pure calls, vector construction/extraction, and
structured `if`/`else`. Differentiable float operations are negation,
addition, subtraction, multiplication, division, `sqrt`, `sin`, `cos`, `exp`,
`exp2`, `log2`, `fma`, `acos`, `atan2`, positive-base `pow`, and semantic
`min`/`max`/`abs`. `clamp`, dot/cross products, lengths and normalization
compose these rules. Comparisons, boolean/integer expressions and
`isfinite` can form passive control flow. Pure helpers may have primitive
boolean or integer signatures even though the public differentiated signature
must contain only supported float values.

Default-initialized local variables have explicit zero values. Each assignment
creates a new logical value: old snapshots and repeated uses of the same
recorded expression are resolved at their respective statement positions.
Nested pure calls preserve argument and result evaluation order. The source
must have one terminal return at the callable entry level; early returns and
returns inside branches or loops are rejected.

`for_` loops must have statically known `u32` begin and end, with a positive
constant step node as required by ordinary Runes validation. Begin and end
can come from constant expressions and inlined pure helpers. The transform
fully unrolls accepted loops, including nested loops,
subject to per-loop and cumulative limits. Zero-trip loops are allowed, but a
zero step and an overflowing final induction increment are rejected even if
the intended loop would otherwise exit. Dynamic loops, `break`, `continue`,
and mutation of the induction variable are unsupported. Loop bodies remain
subject to source purity checks even when their trip count is zero.
For raw recorded IR, an end expression that reads a local mutated anywhere
inside the loop is also rejected. This avoids freezing a bound whose ordinary
backend evaluation can differ. Public DSL loads normally materialize a separate
immutable snapshot, which remains accepted.

The source and all transitive callees are checked before eliminating unused
work. Resource parameters/captures, buffer or texture operations, private or
shared allocations, atomics, barriers, subgroup operations, dispatch builtins,
and reference parameters are rejected, including unused occurrences. Bitcasts,
casts crossing the float/integer/boolean boundary, and intrinsics outside the
listed rule set (`floor` and `nextafter`, for example) are also
rejected. In particular, placing an unsupported intrinsic only in a predicate
does not make it acceptable.

This is a first-order interface. Direct transformation of a derivative wrapper
is excluded, and embedding a generated derivative in an ordinary Callable does
not bypass this restriction: transitive generated-function provenance is
checked by the AD transform. Provenance checks are not added to ordinary
kernel compilation.

## Numerical and control-flow semantics

Derivatives follow elementary real-valued rules evaluated with FP32 device
arithmetic. They are not derivatives of IEEE rounding, and there is no promise
of bitwise agreement across backends. Original `fma` remains a fused primal
operation; derivative expressions use the implemented elementary rules.
Backend compile options still determine permitted arithmetic transformations;
the AD factory does not enable fast math.

Branch predicates are treated as passive decisions. The forward execution
saves the decision, and reverse execution follows that same branch. It does
not evaluate derivative expressions from an untaken arm, so an inactive
`sqrt` or `log2` domain does not contaminate the selected branch. At a branch
boundary the reported derivative is that of the selected path; it does not
differentiate the decision or resolve nondifferentiability.

`min(a,b)` and `max(a,b)` propagate through the first operand on a tie or
unordered comparison, matching their primal semantics. `clamp(x,lo,hi)` is
`min(max(x,lo),hi)` and inherits those decisions (including equality at either
bound). Ordinary `abs` clears the primal sign bit and has derivative +1 for
positive input, -1 for negative input, and zero at both signed zeros. Reverse
mode sends no contribution into an unselected min/max operand; a singular
derivative in that operand cannot contaminate an otherwise finite gradient.

For `atan2(y,x)` the partials are `x/(x*x+y*y)` and `-y/(x*x+y*y)`;
the origin and branch cut have no finite derivative guarantee. `acos` uses
`-1/sqrt(1-x*x)` and is singular at +/-1. `pow(x,y)` differentiates on `x>0`,
using `y*pow(x,y)/x` and `pow(x,y)*log(x)`; other bases are outside this AD
contract even when the primal happens to exist. Ordinary normalization is
singular at zero; `normalize_safe` only changes the squared-length denominator
according to its explicit lower bound. None of these APIs promises finite
derivatives at invalid domains or differentiates IEEE rounding/bit operations.

Activity is structural and lane-specific. An unused vector lane contributes
zero without evaluating its derivative rule. This differs from supplying a
runtime zero tangent or seed to a structurally active singular operation:
expressions such as `0 * infinity` can still produce NaN. No general derivative
guarantees are made at invalid domains, singularities, infinities or NaNs.
The first reverse contribution is assigned directly, preserving a seed's sign
of zero for an identity derivative. Further contributions are added in the
transform's deterministic traversal order, with branch-aware tracking of
whether a contribution has occurred. Active cancellation and general
signed-zero derivative expressions have no cross-backend bitwise promise.

## Limits, diagnostics, and reports

`TransformOptions::primal_storage` selects `PrimalStorage::save_all` (the
default) or `PrimalStorage::recompute_bounded`. The latter emits computed
non-boolean primals as pure expressions when their expanded tree contains at
most eight operations. Repeated operands count separately toward this bound;
longer chains materialize a new snapshot rather than expanding exponentially.
Inputs and materialized snapshots remain immutable. Branch predicates and
merge snapshots are always saved, so reverse traversal follows the original
control decisions and only evaluates the selected branch. The policy also
applies to JVP. It trades logical local storage for possible repeated arithmetic;
it does not guarantee fewer physical registers or faster device execution.
Unknown policies fail before publishing a derivative. Generated recordings
retain their derivative mode and provenance.

`TransformOptions` bounds expansion before backend compilation:

| Option | Default |
| --- | ---: |
| `max_source_nodes` | 65,536 |
| `max_generated_nodes` | 262,144 |
| `max_generated_statements` | 262,144 |
| `max_call_depth` | 64 |
| `max_loop_iterations` | 64 |
| `max_total_unrolled_iterations` | 4,096 |
| `max_normalized_values` | 262,144 |
| `max_saved_bytes` | 1,048,576 |

The call-depth hard limit is 64 even if the configured value is larger. Source
expression and structured-control depth also have a hard limit of 512.
`max_generated_statements` additionally bounds source statements, normalized
instructions, and expansion bookkeeping. Exceeding a budget returns an error;
the transform does not silently truncate a loop or partially publish a
wrapper. Existing source recording errors are preserved. Unsupported constructs
report `ErrorCode::unsupported`; malformed recordings report validation errors.
Source positions and nested-call context are attached where available.

`report()` describes one host transform, not device execution. It records the
mode, distinct source function/node counts, expanded
calls, unrolled loop iterations, normalized scalar values, active float lanes,
generated nodes/statements, and wall-clock `transform_ms`.
It also records `primal_storage` and `recomputed_primal_lanes`, the number of
normalized computed values represented by replayable expressions. This count
is not a runtime arithmetic counter; backend optimization may change execution.

`saved_primal_lanes` counts saved non-boolean normalized computed scalar slots,
including passive integer slots. `saved_predicates` counts saved boolean
slots, including reverse contribution tracking flags. `saved_bytes` is four
times the logical local-slot count, including primal, tangent, adjoint and
tracking slots. It enforces the transform budget; it is
**not** a measurement of physical registers, stack usage, GPU allocations, or
device scratch memory. Those depend on subsequent optimization and backend
compilation.

## Validation and remaining M7 work

`tests/autodiff/autodiff_tests.cpp` compares analytic FP64 derivatives and independent
FP64 finite differences with JVP/VJP/grad results, checks the JVP/VJP inner
product identity, and covers mutable snapshots, nested calls, branches,
unrolled loops, repeated vector lanes, inactive singular lanes, diagnostics,
budgets, provenance, recording contexts, and retained generated recordings.
The suite runs on enabled execution backends; installed consumers also exercise
JVP/VJP/grad and verify that Autodiff imports DSL and IR without unrelated backends.
Machine-specific acceptance and timing records remain under the ignored `out/`
directory, separately from this API contract.

This component does not differentiate arbitrary kernels, global memory,
rendering visibility, texture sampling, ray traversal, or native external
resources. A differentiable graphics example and an Ansuz custom-VJP bridge
can compose these pure local derivatives with explicit surrounding operations.
External resource ownership and bidirectional synchronization require separate
backend-specific interop contracts. Those integrations are not supplied by
this pure Callable API.
