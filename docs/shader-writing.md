# Writing shaders

Runes records a C++ lambda when you construct a kernel or a Callable.
Use ordinary C++ for choices that you know at recording time. Use DSL
expressions for input data and choices that can differ between device lanes.

## A guarded color transform

Link `Runes::DollarSyntax` together with your execution backend and include
`<runes/dsl/sugar.hpp>`. The [portable builders](dsl.md#control-flow) work on
compilers that reject dollar signs in identifiers. The standard DSL headers
keep these macros opt-in.

```cpp
#include <runes/dsl/sugar.hpp>

using namespace runes;

Kernel1D expose = [](BufferRead<float3> input, BufferWrite<float3> output,
                     Float exposure) {
    const auto i = dispatch_id().x;
    $if (i >= output.size()) { $return(); };

    auto color = clone(input.read_or(i, float3{}));
    color *= exposure;
    $if (all(isfinite(color))) {
        output.write(i, saturate(color));
    } $else {
        output.write(i, Float3{0.f});
    };
};
```

`read_or` supplies black for a missing input pixel. The output guard keeps
padded lanes from writing. `all` reduces a three-lane boolean vector to a
single `Bool`. See the [complete Interpreter
example](../examples/02_control_flow.cpp) for compilation, dispatch and readback.

## Keep snapshots where you need them

`float3` is host data. `Float3` is an immutable device value. `Var` deduces
the type of a mutable device local from its initializer. Inside a kernel,
you can read variables in expressions, pass them to functions and write
them to buffers without a manual load.

```cpp
Var color = Float3{1.f};
const auto red = color.r;
const auto rg = color.xy();
Float3 original = color;

color.r *= 0.5f;
color.g = color.r;
color.b += red;
// color now holds (0.5, 0.5, 2). All three snapshots retain their original values.
```

Use `def(1.f)` to turn a host constant into a device value.
Use `const auto saved = snapshot(color)` for the current immutable value.
Use `auto copy = clone(color)` for an independent mutable copy or
`auto channel = clone(color.b)` for a mutable copy of one lane.
Both operations also accept readable storage fields, such as
`snapshot(particles[i].position)`. Each reads the field once.
Single-lane updates also work on vector fields in mutable records.
Swizzles such as `color.zyx()` return values. Exchange red and green with
`color.set_swizzle<0, 1>(color.yx())`. Each destination must be unique.

Numeric vectors support both `color * 0.5f` and `0.5f * color`. Match the
element type exactly, including host literal suffixes. Use `UInt3{1u}`
for three unsigned ones and `Float3{1.f}` for three floating-point ones.

## Choose the execution point

Combine safe predicates with `all`, `any` or `none`, for example
`any(color > 1.f)`. Choose between two already valid values with
`select(test, yes, no)`. All arguments are evaluated. Use `if_value` for a
conditional read or division. The host records both lambdas once. A device
lane executes only its selected branch.

```cpp
Callable<float(float, float)> ratio = [](Float value, Float weight) -> Float {
    return if_value(weight > 0.f, [&] { return value / weight; }, [] { return 0.f; });
};
```

Both callbacks produce floats. The same pattern works with vectors,
matrices and records. Return `snapshot(local)` for a mutable local.
For a simple guarded buffer access, `input.read_or(i, 0.f)` is shorthand for
`if_value(i < input.size(), [&] { return input.read(i); }, [] { return 0.f; })`.
The fallback argument to `read_or` is evaluated before the call.

To leave a device
function early, use `$return(value)` in a Callable or `$return()` in a kernel.
End the complete branch or loop expression with a semicolon.

```cpp
Var remaining = 3u;
Var active = true;
$while (active) {
    remaining -= 1u;
    active = remaining > 0u;
};
```

The device rereads `active` before every iteration. A saved
comparison such as `const auto active = remaining > 0u` keeps its initial
result. Use `$for (i, count) { ... };` for a fixed iteration range.

## Common diagnostics

| Symptom | What to change |
| --- | --- |
| Copying a `Var` in `auto previous = value` fails | Use `snapshot(value)` for a saved value and `clone(value)` for a mutable copy. |
| An assignment to a `Value` fails | Declare mutable state with `Var` or initialize it with `clone`. |
| Reading or writing a buffer fails to compile | Check the access mode. Use `BufferReadWrite<T>` for both operations and match the element type or cast explicitly. |
| A loop or buffer index is rejected | Pass a nonnegative host integer in the 32-bit unsigned range or a device `UInt`. |
| A copied component rejects assignment during recording | Assign the original lane directly, or declare a mutable copy with `Var`. |
| An assignment to a swizzle fails | Use `set_swizzle` with distinct destination indices. |
| A scalar DSL `&&` or `\|\|` is rejected | Combine safe predicates with `all` or `any`. Use nested device branches when the second operation requires a guard. |
| A recording context expires | Pass values and resources as arguments to the new kernel or Callable. Recreate local variables inside its body. |

See the [DSL reference](dsl.md) for signatures.
