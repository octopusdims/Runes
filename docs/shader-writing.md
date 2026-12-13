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
    $if (!all(i < input.size(), i < output.size())) { $return(); };

    Var color = input.read(i);
    color *= exposure;
    $if (all(isfinite(color))) {
        output.write(i, clamp(color, 0.f, 1.f));
    } $else {
        output.write(i, Float3{0.f});
    };
};
```

The first `all` combines two conditions. The second reduces a three-lane
boolean vector. Both return a single `Bool`. See the [complete Interpreter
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

Use `Var copy = def(color)` for an independent mutable copy of the full
vector. Use `Var channel = color.b` for a mutable copy of one lane.
Single-lane updates also work on vector fields in mutable records.
Swizzles such as `color.zyx()` return values. To exchange lanes, save the
old values first, or replace the vector with `color = color.yxz()`.

Numeric vectors support both `color * 0.5f` and `0.5f * color`. Match the
element type exactly, including host literal suffixes. Use `UInt3{1u}`
for three unsigned ones and `Float3{1.f}` for three floating-point ones.

## Choose the execution point

Combine safe predicates with `all`, `any` or `none`. Choose between two
already valid values with `select(test, yes, no)`. All arguments are
evaluated. Put an access or calculation inside the branch that makes it safe.

```cpp
Callable<float(float, float)> ratio = [](Float value, Float weight) -> Float {
    Var result = 0.f;
    $if (weight > 0.f) {
        result = value / weight;
    };
    return result;
};
```

A typed C++ return reads the final value of `result`. To leave a device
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
| Copying a `Var` in `auto previous = value` fails | Use a typed snapshot such as `Float previous = value`, or `def(value)`. |
| A copied component rejects assignment during recording | Assign the original lane directly, or declare a mutable copy with `Var`. |
| An assignment to a swizzle fails | Reconstruct the vector or assign individual lanes. |
| A scalar DSL `&&` or `\|\|` is rejected | Combine safe predicates with `all` or `any`. Use nested device branches when the second operation requires a guard. |
| A recording context expires | Pass values and resources as arguments to the new kernel or Callable. Recreate local variables inside its body. |

See the [DSL reference](dsl.md) for signatures.
