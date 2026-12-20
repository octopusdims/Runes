# Automatic differentiation

[Manual index](README.md) · [API index](api.md#entry-headers)

`Runes::Autodiff` is an optional host-side IR transform for pure `Callable`s. It turns a recorded scalar/vector `Callable` into a new `Callable` computing first-order forward (`jvp`) or reverse (`vjp`, `grad`) derivatives, which you then invoke inside ordinary kernels on any backend.

Enable `-DRUNES_ENABLE_AUTODIFF=ON`, include `<runes/autodiff.hpp>`, and link `Runes::Autodiff` alongside your backend.

## Usage

Call `ad::jvp`, `ad::vjp`, or `ad::grad` **outside** active kernel recording; each returns `std::expected<Wrapper, Error>`:

```cpp
#include <runes/autodiff.hpp>
#include <runes/compute.hpp>

using namespace runes;

Callable<float(float3)> energy = [](Float3 v) {
    return pow(length(v), 2.5f);
};

auto grad_res = ad::grad(energy);
if (!grad_res) { throw std::runtime_error{grad_res.error().describe()}; }
const auto grad_energy = std::move(*grad_res);

Kernel1D eval_grad = [grad_energy](BufferRead<float3> pts, BufferWrite<float3> out) {
    const auto i = dispatch_id().x;
    if_(i < out.size(), [&] {
        out.write(i, grad_energy(pts.read(i)).get<0>());
    });
};
```

| Transform | Invocation inside a kernel | Return type |
| --- | --- | --- |
| `ad::jvp(fn[, opts])` | `(primals..., tangents...)` | `Struct<R, R>` — `(primal, directional derivative)` |
| `ad::vjp(fn[, opts])` | `(primals..., out_cotangent)` | `Struct<R, A...>` — `(primal, input cotangents...)` |
| `ad::grad(fn[, opts])` | `(primals...)` (requires `float` return) | `Struct<A...>` — input gradients seeded with `+1.f` |

Supported signature types (`R` and `A...`) are `float`, `float2`, `float3`, and `float4` (including their `Value<T>` spellings). References, `Var`, resources, integers, booleans, matrices, structs, and `void` are not supported in differentiated public signatures. Wrappers are copyable, keep their generated IR alive independently of the source `Callable`, and expose `operator()`, `call_at(...)`, `report()`, and `dump_ast()`.

See `examples/autodiff-relief/main.cpp` for analytic height-field normals via `ad::grad`, and `examples/autodiff-inverse/main.cpp` for inverse rendering through a differentiable 3-bounce Cornell box path tracer.

## Supported constructs inside the Callable

- **Differentiable FP32 ops:** unary `-`, `+`, `-`, `*`, `/`, `sqrt`, `sin`, `cos`, `exp`, `exp2`, `log2`, `fma`, `acos`, `atan2`, positive-base `pow`, `min`, `max`, `abs`, and helpers built from them (`clamp`, `dot`, `cross`, `length`, `normalize`, `normalize_safe`, `lerp`, `saturate`, `smoothstep`).
- **Locals & passive values:** mutable `Var`s, assignments, nested pure Callables (internal helpers may take/return passive integers or booleans), vector construction/extraction, comparisons, and `isfinite`.
- **Structured control flow:**
  - `if_` / `if_else`: predicates are treated as passive; reverse mode replays the saved branch decision without evaluating derivatives from the untaken arm.
  - `for_` loops with statically known `uint32_t` bounds and positive constant step: fully unrolled during the transform (subject to loop budgets below).
  - One terminal return at the top level of the Callable (no early returns inside branches/loops).
- **Rejected constructs:** resources, captures, buffer/texture ops, private/shared arrays, atomics, barriers, subgroups, dispatch builtins, reference parameters, `while_`/`loop_`/`break_`/`continue_`, bitcasts, float↔int/bool casts, non-differentiable intrinsics (`floor`, `nextafter`), and higher-order differentiation (re-differentiating a generated derivative wrapper).

## Numerical rules

- Derivatives use standard elementary calculus rules evaluated in FP32 (following the backend's `CompileOptions::fast_math` setting).
- `min`/`max`/`clamp` propagate derivatives through the first operand on ties/unordered comparisons, and reverse mode sends zero contribution into the unselected operand so an unselected singularity cannot poison the gradient.
- Singular points stay singular as expected: `atan2` at `(0, 0)`, `acos` at `±1`, `pow(x, y)` for `x <= 0`, `sqrt`/`normalize` at `0`.
- Activity analysis is lane-specific: unused vector lanes emit no derivative operations.

## Options, budgets, and reports

`TransformOptions::primal_storage` chooses between:
- `PrimalStorage::save_all` (default) — save computed primals in locals.
- `PrimalStorage::recompute_bounded` — recompute small pure primal expressions (up to 8 ops) instead of saving them (branch predicates and merge snapshots are still saved).

Default expansion limits in `TransformOptions` prevent runaway unrolling before backend compilation:

| Option | Default |
| --- | ---: |
| `max_source_nodes` | 65,536 |
| `max_generated_nodes` / `max_generated_statements` | 262,144 |
| `max_call_depth` | 64 (hard cap) |
| `max_loop_iterations` / `max_total_unrolled_iterations` | 64 / 4,096 |
| `max_normalized_values` | 262,144 |
| `max_saved_bytes` | 1,048,576 |

Exceeding a budget returns an error rather than silently truncating. `wrapper.report()` summarizes the host transform: source/generated node counts, expanded calls, unrolled iterations, active float lanes, saved/recomputed primal counts, logical `saved_bytes`, and `transform_ms`.

## Scope and limits

`Runes::Autodiff` differentiates pure local math Callables only. Kernel-level reverse mode, buffer/texture/scatter differentiation, ray visibility discontinuities, and custom VJP hooks are outside this module—compose generated derivative Callables manually with your own compute passes when building differentiable pipelines.
