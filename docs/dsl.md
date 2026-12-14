# DSL reference

[Manual index](README.md) · [API index](api.md#dsl)

Include `runes/dsl.hpp` or `runes/dsl/syntax.hpp` and link `Runes::DSL` for
recording. Backend entry headers also expose the DSL needed to construct and
execute kernels. Start with [Writing shaders](shader-writing.md) for the
optional `$if` syntax, vector operations and a guarded resource read.

## Recording model

`Kernel1D`, `Kernel2D`, and `Kernel3D` record a `void` lambda synchronously during
construction. The lambda declares values, resource proxies and binding groups
in argument order. Ordinary operators record typed values and
local declarations; assignments and control-flow builders append statements to
structured blocks. Construction validates the recorded function graph and its
capture layout. Device compilation specializes the graph and selects which
[Callable bodies to share](#call-policy) in the executable IR. A kernel
without captured runtime resources can be compiled for multiple devices;
[resource captures](#resource-captures) belong to their allocation's device.

Ordinary C++ code executes on the host during recording. A C++ loop can unroll a
fixed number of operations. A C++ conditional chooses which operations to
record. Use DSL control flow when the condition or loop depends on device data.
Expressions and resource proxies belong to their recording context; do not
retain them for use in a different kernel or after recording has ended.

```cpp
using namespace runes;

Kernel1D classify = [](BufferRead<float> input, BufferWrite<float> output) {
    const auto i = dispatch_id().x;
    if_(all(i < input.size(), i < output.size()), [&] {
        output.write(i, select(input.read(i) > 0.f, 1.f, 0.f));
    });
};
```

Both size queries are safe on every lane. The input read and output write are
inside the branch, so a lane outside either buffer performs neither access.

`build_error()` returns `const std::optional<Error>&`. Check it when inspecting
recording independently; `Device::compile` also propagates it.
`ast_function()`, `ast_ptr()` and `dump_ast()` inspect the independent source
function. `recording()` returns its immutable AST together with the resource
lease sidecar and recording/validation timings. DSL links only AST and Core.

Use `Kernel::create(kernel.recording())` when a Runtime entry with a
stable capture layout is needed. Its `ir_function()`, `ir_ptr()` and `dump_ir()`
lazily provide executable IR; `captures()` exposes retained Runtime bindings.
For resource-independent offline generation, `ir::lower_entry(kernel.ast_ptr())`
returns IR and a symbolic layout. Code generators accept only executable IR.
The compiled pipeline's diagnostics describe actual device preparation.

## Named records

Include `<runes/struct.hpp>` for Runtime-free data descriptions and the DSL
header for recording. Register ordinary C++ data once with `RUNES_STRUCT`.
Named `Value<T>` fields are immutable snapshots; named `Var<T>` fields are
mutable positions with assignment and expression reads, as well as explicit
`load()` and `store()`. Nested records and
fixed arrays use the same mechanism. Default construction preserves host
member defaults, while whole construction accepts a host object or a leading
sequence of field values. Omitted record members keep their C++ defaults.

```cpp
struct Evaluation { runes::float3 f{}; float pdf{}; };
RUNES_STRUCT(Evaluation, f, pdf);

Callable<Evaluation(Evaluation, float)> scale =
    [](Value<Evaluation> value, Float weight) {
        return Value<Evaluation>{value.f * weight, value.pdf};
    };
Kernel1D kernel = [scale](BufferWrite<float> output) {
    Var<Evaluation> result;
    result = scale(result, def(0.5f));
    output.write(0u, result.pdf);
};
```

Whole assignment reads all source fields before writing the destination.
Callable mutable arguments use explicit `Var<T>&`; by-value arguments and
returns, `return_`, anonymous `Struct<T...>`, Ray/Hit and `dispatch` share the
aggregate ABI. Unknown dispatch tags always execute the fallback.
`field<&T::member>(value)` accesses names that overlap a handle operation.
See [registered structures](structs.md) for the complete value, call and storage
contracts.

Immutable local definitions are explicit in IR and in semantic/cache identity.
Each declaration fixes its snapshot at that execution point; a declaration in a
loop executes on every iteration. Definitions cannot be assigned or passed as
mutable references. Memory reads, atomic/trace results, barriers, and numeric
error effects retain their execution positions.

## Types and expressions

`dispatch(tag, fallback, dispatch_case(host_tag, callback)...)` records a finite,
typed candidate set for a device `UInt` tag. Callbacks take no arguments and
return either `void` or the same `Value<T>` type; capture their typed inputs.
Exactly one body executes on the device. The fallback is required and handles
unmatched tags even with a single candidate; an empty candidate list always uses
the fallback. Duplicate host tags fail recording. Every callback runs once on
the host to record its body, so host side effects happen during recording.
Recorded candidate descriptors retain the selector/tag/default relationship
until entry preparation; the backend receives ordinary structured branches and
needs no device function pointers. Keep candidates bounded by program kinds
instead of creating one candidate for every scene instance.
For a host-sized table of one callable type, pass
`std::span<const DispatchCase<Function>>` as the third argument. The span is
consumed synchronously during recording; it is not device storage. This form has
the same duplicate-tag and fallback contracts.

Pass `DispatchCandidates{registered_tags}` between `tag` and `fallback` to
register a subset of the supplied implementations. The registry owns and
deduplicates its host tags. Only registered candidate bodies and the fallback
are recorded; an unregistered runtime tag executes the fallback. This defines
the program's implementation set, without asserting that the selector is in
range or consuming the numeric-buffer fact budget. A default-constructed registry
registers all supplied cases; an explicitly empty span registers none. Callbacks
are still consumed synchronously: no DSL references or host factories are kept
for later replay. Type checks and duplicate-tag checks include all supplied
cases, while errors from executing a body belong to registered bodies only.

```cpp
const auto weight = dispatch(kind, [] { return def(0.f); },
    dispatch_case(1u, [&] { return coefficient * 2.f; }),
    dispatch_case(4u, [&] { return coefficient + 1.f; }));
```

When implementations differ by compile-time kind, one templated callback can
replace repeated `dispatch_case` wrappers. Integer and enum tags must fit
`uint32_t`; the same uniqueness, registry, side-effect and fallback contracts
apply. This is shorthand for ordinary cases, with no new lowering or optimizer:

```cpp
const auto value = dispatch<1u, 4u>(kind, registry, [] { return Float{0.f}; },
    [&]<auto Kind> { return algorithms<Kind>(coefficient); });
```

| Category | Host representation | Recording representation |
| --- | --- | --- |
| Scalar | `bool`, `std::int32_t`, `std::uint32_t`, `float` | Immutable `Value<T>`; aliases `Bool`, `Int`, `UInt`, `Float` |
| Vector | `bool2/3/4`, `int2/3/4`, `uint2/3/4`, `float2/3/4` | Immutable `Value<T>` and aliases such as `Bool2`, `Float4` |
| Matrix | `float2x2`, `float3x3`, `float4x4` | Immutable `Value<T>` |
| Mutable position | Any primitive or registered record | `Var<T>` with assignment, expression reads and explicit `load()` / `store(value)` |
| Composite value | Registered records, fixed arrays and data tuples | `Struct<T...>` and `Value<Record>` containing immutable member snapshots |

`Value<T>` is an immutable recording handle. Copying or moving it records no IR;
assignment is deleted. Arithmetic and resource reads return snapshots at their
recorded execution point. A snapshot of a load, atomic result, texture sample, or
ray result survives later writes and repeated reads do not repeat its effect.
Literal values and builtins need no mutable device local.

`Var<T>` owns a mutable device position. Assignment writes the device value;
using a variable or its named field in a DSL expression reads an immutable
snapshot at that point. These operations use the same recording and context
checks as `load()` and `store(value)`, which remain available when explicit
snapshot timing helps. Whole assignment reads every source field before writing
any destination field, including self-assignment and aliased fields.

Primitive variables and their named or fixed-array fields support compound
assignment: `+=`, `-=`, `*=`, `/=`, integer `%=` and bitwise updates. They use
the same operand types as the corresponding binary operation; shifts require
`uint32_t`, and matrices support addition, subtraction and multiplication.
`position += expression` evaluates the right-hand expression before reading and
updating the destination, including when that expression calls a mutable Callable.
Compound assignment returns the same mutable position and preserves older value
snapshots. Boolean variables support `&=` and `|=`, but no arithmetic updates.
For a temporary array-element handle the result retains its own handle to that
position, so it can safely be saved with `auto` for subsequent updates.

A `Value<T>` can be initialized from a `Var<T>`; record initializers, arithmetic,
math functions, resource arguments and by-value Callable arguments also accept
variables. Mutable Callable parameters still require explicit `Var<T>&` lvalues.
An early `return_(variable)` returns a value snapshot. Use an explicit `Value<T>`
return type for a C++ helper that reads local mutable state.

Choose the operation according to the source and the intended lifetime.

| Expression | Result |
| --- | --- |
| `def(host)` | A device constant from host data such as `0.f`, a vector or a registered record |
| `snapshot(x)` | The current immutable `Value<T>` |
| `clone(x)` | An independent mutable `Var<T>` initialized from the current value |

`snapshot` and `clone` accept values, variables, vector components, record fields
and readable storage views. They read a location once and leave the source
usable, even when passed an rvalue. Snapshotting an immutable value reuses
that value. Copying a storage view by itself keeps the location.
The compiler rejects `auto saved = variable` for a `Var`. Use `snapshot(variable)`
or `clone(variable)` as appropriate. Existing typed snapshots such as
`Float saved = variable` remain valid.

Move **construction** transfers the position handle without recording a device
read/write and makes the source unusable. Move **assignment**, like all Var
assignment, copies the device value and leaves both handles bound to their
original positions. A default Var starts at zero (or registered member defaults)
on each executed declaration.
Keep handle transfers at ownership boundaries: ordinary shader algorithms use
value snapshots and assignment, without `std::move(variable)`.

```cpp
Var value = 1u;
const auto before = snapshot(value);
auto copied = clone(value);
value += 2u;
const auto expression = value * 3u;
if_(value > 2u, [&] { copied = value; });
// before remains 1; copied becomes 3; expression remains 9.
```

For arithmetic on matching shapes, DSL operand types must match. Host literals
convert to the corresponding DSL type. The operators `+`, `-`, `*`, `/` also
combine a numeric vector with its exact scalar element type in either order.
The scalar is read once and broadcast to every lane. At least one operand
must be a DSL expression. Mutable vectors accept the same scalar with `+=`,
`-=`, `*=` and `/=`. Use `Float3{1.f}` or `UInt2{0u}` to fill a vector
explicitly. Arithmetic excludes booleans. Modulo requires scalar integers.
Scalar comparisons produce `Bool`. Vector comparisons produce a lane mask
(`Bool2`, `Bool3` or `Bool4`). Match vector types or broadcast their exact
scalar element type on either side, as in `all(color >= 0.f)` or
`any(1.f < color)`. Boolean lanes support equality and inequality. Matrices
and records do not support comparisons.

### Conditions and selection

`all(a, b, ...)`, `any(a, b, ...)` and `none(a, b, ...)` combine one or more
scalar DSL booleans, including mutable variables and individual lanes.
A single `Bool2`, `Bool3` or `Bool4` argument reduces across its components.
Each result is an immutable `Bool`. Use `Bool{flag}` to record a host flag
as a device value, or ordinary C++ `if` to specialize the recorded program.

`select(condition, yes, no)` returns a snapshot of the first candidate when
the scalar DSL condition holds and the second otherwise. Both candidates must
have the same scalar or vector type. Host literals such as `1.f` and `0.f`
are valid candidates.

All arguments to these functions are evaluated eagerly. Guard reads, division
and side effects inside `$if` or `if_` whenever their execution depends on a
condition. Runes rejects scalar DSL `&&` and `||`. The older scalar boolean
operators `&`, `|` and `!` remain available. Integer `&` and `|` perform
bitwise operations.

`if_value(test, yes, no)` returns an immutable value from one device branch.
The two zero-argument callbacks return matching host data or `Value<T>`.
The host and device spelling may differ when the underlying type matches.
Vectors, matrices, fixed arrays and registered records work here. Return
`snapshot(x)` for a mutable local or a storage view. Each callback runs once
on the host during recording. Only the selected branch executes per lane.

```cpp
const auto x = if_value(i < input.size(), [&] { return input.read(i); }, [] { return 0.f; });
const auto ratio = if_value(weight > 0.f, [&] { return x / weight; }, [] { return 0.f; });
```

### Vectors and matrices

Matrices support addition, subtraction and matrix multiplication. Matrix
division and matrix casts are rejected by IR validation. `cast<T>` explicitly
converts scalar/vector numeric types while preserving the shape. Conversions
between signed and unsigned 32-bit integers preserve the bit pattern.

Vector and matrix helpers are in `runes::dsl`:

- `make_float2/3/4` and `make_uint2/3/4` construct vectors.
  `make_float4(rgb, 1.f)` appends alpha to a three-component color.
- `make_float2x2/3x3/4x4` construct matrices from column vectors.
- Use `v.x`, `v.y`, `v.z`, `v.w` or their color aliases `r`, `g`, `b`, `a`.
  On a `Value`, each field is an immutable scalar projection.
  `auto channel = dsl::make_float3(x, y, z).b` survives the temporary.
  Unused lanes create no extract nodes. Repeated reads of a lane from the
  same immutable snapshot share a pure projection.
- On a non-const `Var`, a single lane accepts assignment and compound updates,
  including `v.x = v.y` and `v.z *= -1.f`. Other lanes retain their values
  after evaluation of the right side. A copy such as `auto saved = v.x` reads
  that lane once. Writing back through the copied proxy fails during recording.
  Use `Var saved = v.x` for an independent mutable copy. A lane belongs to its
  original recording, including when it comes from a field or array element.
- Use `v.xy()`, `v.xyz()`, `v.zyx()`, `v.rgb()` or `v.swizzle<2, 0, 0>()`.
  The compiler checks lane indices. Swizzles of both `Value` and `Var` return
  immutable snapshots with two to four components. On a mutable vector,
  `v.set_swizzle<0, 1>(v.yx())` swaps the first two lanes. The source is read
  before the write. Each destination must appear once at most and the source
  vector must match the number and type of the selected lanes.
- `extract<I>(vector)` extracts a scalar and `extract<I>(matrix)` a column.

See [data layout](architecture.md#data-layout) before sharing host memory with a
backend. In particular, `float3` occupies 16 bytes in host storage.

## Device math

The following functions are available for immediate host math and recorded
device math. The first four accept floats and matching float vectors, with
scalar arguments broadcast across the vector.

| Expression | Result |
| --- | --- |
| `lerp(a, b, t)` | `a + (b - a) * t`, with no clamping |
| `saturate(x)` | Clamp to [0, 1] |
| `step(edge, x)` | Zero when `x < edge`, otherwise one |
| `smoothstep(lo, hi, x)` | Cubic interpolation on the clamped interval, or `step(lo, x)` for equal edges |
| `reflect(i, n)` | Reflection of an incident vector about a unit normal |
| `refract(i, n, eta)` | Refraction of a normalized incident vector with a unit normal and incident/transmitted index ratio. Total internal reflection returns the zero vector |
| `min_component(v)`, `max_component(v)` | Reduce a float vector to a scalar using ordered min or max from right to left |

`UInt` supports `<<` and `>>` with the shift count masked by `31u`, including
counts of 32 or greater. Right shift is logical. `bitcast<To>(value)` preserves
each 32-bit component between f32/i32/u32 scalars or vectors of the same shape;
it does not numerically convert the value. Bool and matrices are excluded.
Both operations produce value snapshots and support Interpreter, Vulkan and Metal.

`runes/math/functions.hpp` provides `sqrt`, `sin`, `cos`, `floor`, `atan2(y, x)`,
`acos`, `exp`, `exp2`, `log2`, `pow(x, y)`, `fma(a, b, c)`, and `isfinite` in `runes::dsl` (also re-exported in `runes`).
Inputs are f32 DSL scalars or vectors; vector operations are componentwise and
preserve shape. `isfinite` returns the matching bool scalar/vector. As with
ordinary arithmetic, the result is a value snapshot. Unary functions require a
DSL value; `atan2` and `pow` also accept a matching host value when the other operand is
a DSL value. Matrices and integer inputs are rejected.

`fma` explicitly computes `a*b+c` as one fused operation. At least one operand
must be a DSL value; the others may be matching host values. It uses `std::fma`
in the interpreter, native `fma` in Metal, and `GLSL.std.450 Fma` with
`NoContraction` in Vulkan, including when `fast_math` is enabled.

`runes/math/matrix.hpp` provides `determinant(matrix)` for DSL float2x2,
float3x3 and float4x4 values, returning an f32 snapshot. It applies the
[compensated difference of products](https://pharr.org/matt/blog/2019/11/03/difference-of-floats)
to its 2x2 minors and compensates the final sum of products for larger matrices.
Use the default `fast_math=false` to preserve these steps. This reduces
cancellation error; it does not recover precision lost in inputs, guarantee
accuracy for all ill-conditioned matrices, or prevent overflow and underflow.

Interpreter, Vulkan and Metal implement these intrinsics. Portable numerical
results require valid finite inputs: `sqrt` takes nonnegative values, `acos`
takes values in [-1, 1], and `atan2` requires its operands not both zero. Avoid
overflowing `exp`/`exp2`; `log2` requires positive inputs, and `pow` requires
a nonnegative base with a positive exponent when the base is zero. Negative
bases are outside the portable domain, even for integer-valued exponents.
Results near underflow follow backend subnormal rules. Transcendentals follow backend accuracy and floating-point
rules, so compare numerical results with a tolerance. `isfinite` explicitly
classifies infinities and NaNs as false.

For Vulkan FP32 `acos`, `fast_math=false` selects a range-reduced polynomial
implementation that avoids cancellation near +1. Scalar and vector inputs use
the same formula. `fast_math=true` selects the native `GLSL.std.450 Acos`
instruction, whose accuracy follows
[Vulkan's instruction precision table](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-op-prec).
This improves the default path's accuracy; it is not a correctly rounded
transcendental or a bitwise equality guarantee across devices. Other native
transcendentals retain their backend accuracy rules.

The same header provides composed f32 operations `min`, `max`, `abs`, `clamp`,
`splat<N>`, `scale`, `dot` and `cross`. These functions reject matrices and
DSL integers. `min` and `max` work componentwise on vectors and accept a scalar
float on either side. At least one operand must be a DSL value. Each bound of
`clamp(color, 0.f, 1.f)` can also be a matching float vector.
Ordered comparisons mean that ties (including signed zeros) and unordered
comparisons retain the first operand. Thus a first-operand NaN is retained,
whereas a second-operand NaN is ignored; these are not `fmin/fmax` semantics.
Integer guards preserve NaN operands and zero ties even when the backend
would otherwise optimize a float selection as `fmin/fmax`. Other comparisons
follow the backend's f32 rules, including subnormal handling.
`abs` clears each sign bit, including negative zero, infinity and NaN, without
changing the other bits. `clamp(x, lo, hi)` is exactly `min(max(x, lo), hi)`;
it does not validate device-valued bounds or impose a different NaN policy.

`splat<N>` repeats a DSL float into float2/3/4; `scale` multiplies a DSL vector
by a DSL or host float. `dot` adds component products from left to right,
starting with the first product (no extra zero or native dot intrinsic).
`cross` accepts float3 only. These helpers compose existing IR, preserve value
snapshots and reject operands from other recording contexts. They add no
normalization policy, numerical guard, renderer-specific constants or backend
intrinsics. Applications retain their own robust normalization and tolerances.

For scalar Float values, `next_float_up(x)` and `next_float_down(x)` return the
adjacent representable f32 toward positive or negative infinity. `nextafter(x,
toward)` steps toward another scalar (which may be a matching host value when
the other input is a DSL value). These helpers compose integer operations and
bitcasts, preserving subnormal values without floating-point arithmetic. Both
signed zeros step to the corresponding signed smallest subnormal; stepping
toward an equal value returns `toward`, including its zero sign. Infinities
stay fixed when stepping outward and step to the largest finite value inward.
A NaN source is returned unchanged; otherwise a NaN direction is returned
unchanged, preserving its payload. These are value-bit semantics and do not
model host floating-point exceptions or errno. Interpreter, Vulkan and Metal support
the helpers through the same integer and bitcast composition.

## Ray queries

`runes/raytracing/trace.hpp` defines compute ray queries over an acceleration structure
parameter `AccelRef`. `Ray` has numeric DSL fields `origin` (Float3), `direction`
(Float3), `t_min` and `t_max` (Float). `Hit` contains `hit` (Bool), `t` (Float),
`instance_index` and `primitive_index` (UInt), and `barycentrics` (Float2).
Ray and Hit are ordinary numeric values with snapshot semantics and can be
passed to and returned from Callables; opaque native traversal objects never
enter the shared IR value system.

```cpp
Kernel1D trace = [](AccelRef scene, BufferWrite<float> distance) {
    Ray ray{float3{0.f, 0.f, 1.f}, float3{0.f, 0.f, -1.f}, 0.f, 100.f};
    const auto result = scene.trace_closest(ray);
    if_(result.hit, [&] { distance.write(dispatch_id().x, result.t); });
};
```

`scene.trace_closest(ray, mask)` returns the closest opaque triangle hit;
`scene.occluded(ray, mask)` returns Bool and may terminate on the first hit.
The equivalent free functions are `trace_closest(scene, ray, mask)` and
`occluded(scene, ray, mask)`. The default mask is `0xffu`; only the low eight
bits participate in instance visibility. Masks follow the existing resource
index argument rules. Inputs must satisfy the backend ray contract: finite
origin/direction, nonzero direction, and `0 <= t_min <= t_max`, with non-NaN
interval endpoints. Direction need not be normalized; `t` parameterizes
`origin + t * direction`.

On a miss, `hit` is false, `t` is the input `t_max`, both indices are `0xffffffffu`,
and barycentrics are zero. `instance_index` is the position in the TLAS input
instance list; `primitive_index` indexes the triangle within its mesh.
The two barycentric components weight triangle vertices 1 and 2; vertex 0
has weight `1 - b.x - b.y`. Each query executes once at its recording statement
per dynamic loop iteration. All result fields are saved at that point, so
later ray changes, queries, and repeated field reads cannot retrace it.

This first API covers static opaque triangles in compute kernels. Vulkan and
Metal implement native ray queries; LLVM CPU implements Embree ray queries
when its RayTracing component is enabled. Interpreter returns `unsupported`. Traversal callbacks,
alpha testing, procedural geometry, motion and update/refit are not part of
this interface.

## Dispatch values and binding groups

Compute kernels accept immutable `Value<T>` arguments, including `UInt`,
`Float4`, matrices, fixed arrays and registered records. Bind a host value of
exactly type `T`. The call to the compiled shader copies each value immediately.
Distinct bindings in one encoder retain distinct values. Changing them requires
no uniform allocation, upload command or recompilation. Use `Uniform<T>` when
you need a persistent resource whose updates follow command ordering.

Register a host group at namespace scope to pass several arguments together.
Members can contain data, runtime handles and other registered groups. The
device receives named proxy fields in registration order. Groups also pass
through `Callable` arguments and named compute resource contracts.

```cpp
struct Pass {
    runes::ReadBuffer<float> input;
    runes::WriteBuffer<float> output;
    float gain;
};
RUNES_BINDING_GROUP(Pass, input, output, gain);

// In a function with a Runtime device, input and output buffers:
using namespace runes;
Kernel1D scale = [](BindingGroup<Pass> pass, UInt first) {
    const auto i = first + dispatch_id().x;
    pass.output.write(i, pass.input.read(i) * pass.gain);
};
auto compiled = device.compile(scale);
if (!compiled) throw std::runtime_error(compiled.error().describe());
Shader1D<BindingGroup<Pass>, UInt> shader = *compiled;
CommandEncoder commands;
auto recorded = commands.dispatch(shader(Pass{input, output, 2.f}, 0u), count);
```

`ReadBuffer<T>` accepts a `Buffer<T>` or `ImmutableBuffer<T>` and exposes
`BufferRead<T>`. `WriteBuffer<T>` accepts a mutable buffer and exposes
`BufferWrite<T>`. Plain `Buffer<T>` and `Texture2D<float4>` fields expose
read/write access. An `ImmutableBuffer<T>` field always exposes read access.
`UniformValue<T>`, `Sampler` and `raytracing::Accel` map to their usual proxies.
Use `RUNES_STRUCT` for a single data record and `RUNES_BINDING_GROUP` for a
set of separate arguments. A binding group has no device storage layout.

## Resource parameters

Explicit resource proxies describe device access. Runtime allocations are bound later;
see [resource creation](runtime.md#resource-creation).

| Proxy | Bound runtime type | Operations |
| --- | --- | --- |
| `BufferRead<T>` | `Buffer<T>` or `ImmutableBuffer<T>` | `size`, `read` |
| `BufferWrite<T>` | `Buffer<T>` | `size`, `write` |
| `BufferReadWrite<T>` | `Buffer<T>` | `size`, `read`, `write`; scalar integer or compute FP32 `atomic_fetch_add` |
| `Uniform<T>` | `UniformValue<T>` | `value()` or conversion to `Value<T>` |
| `TextureRead<float4>` | `Texture2D<float4>` | `size`, `read`, `sample_level` |
| `TextureWrite<float4>` | `Texture2D<float4>` | `size`, `write` |
| `TextureReadWrite<float4>` | `Texture2D<float4>` | `size`, `read`, `write`, subject to backend sampling restrictions |
| `SamplerRef` | `Sampler` | Passed to a texture sampling operation |

The following argument rules apply equally to explicit proxies (`.` or `->`)
and captured runtime handles (`->`):

| Operation argument | Host values | DSL values |
| --- | --- | --- |
| Buffer `read`, `write`, `atomic_fetch_add` index | Integral types except `bool`, in `[0, UINT32_MAX]` | `UInt`, `Value<std::uint32_t>` |
| Private/shared array `read`, `write` index | Same checked integers as buffers | `UInt`, `Value<std::uint32_t>` |
| Texture `read`, `write` coordinate | `uint2` | `Value<uint2>`, `Value<uint2>` |
| Texture `sample_level` UV | `float2` | `Value<float2>`, `Value<float2>` |
| Texture `sample_level` LOD | `float` | `Float` or a matching mutable local |

Floating-point indices, `bool`, enums, and other DSL integer types are rejected
at compile time; use an explicit DSL `cast<std::uint32_t>` when required.
Negative or overflowing host integers report `invalid_binding` while recording,
with the resource operation's source location. This checks representability, not
the allocation's extent: callers must still ensure every executed access is in
bounds. Host indices and vector coordinates become constant nodes without extra
local declarations. Write values retain the existing DSL type and host value
conversion rules.

For readable buffers, `input.read_or(i, fallback)` guards the load against
`input.size()`. Use `input->read_or(i, fallback)` on a captured `Buffer` or
`ImmutableBuffer`. A representable index outside the allocation returns
the fallback, including every index into a valid zero-length buffer.
Invalid handles and invalid host indices still fail. The fallback is an
already evaluated host value, device value or variable of the element type.
Use `if_value` if evaluating the fallback also needs a guard.

```cpp
buffer.write(0, value);
buffer->atomic_fetch_add(0u, 1u);
shared.write(0, shared.read(index));
texture.read(uint2{0u, 0u});
```

`size()` and `read()` return device value snapshots. Primitive boolean buffer
elements are unsupported, including boolean vectors; bool fields inside
registered records use 32-bit storage. Buffers and uniforms support registered
records and fixed arrays with named field access and whole-value operations;
see [structure storage](structs.md). Uniforms also retain primitive boolean
support. The public texture format is RGBA32F with `float4` pixels.
Texture `size()` returns x/y extent snapshots and z equal to one.

`texture.sample_level(sampler, uv, lod)` takes normalized coordinates and a float
LOD. Fractional LOD can interpolate adjacent mip levels. See [Mipmaps and texture tables](textures.md). Samplers select nearest or
linear filtering and clamp-to-edge or repeat addressing independently in u/v.
The backend's texture access rules also apply; see
[MSL lowering](architecture.md#msl-lowering).

The proxy's access mode defines permitted device operations. Constness of a host
resource handle does not make the allocation read-only on the device. A const
`Buffer<T>` handle can therefore bind a `BufferWrite<T>` parameter.
`ImmutableBuffer<T>` instead owns sealed storage: it permits only read bindings
and captures and has no writable conversion. Its contents may supply compiler
facts; see [immutable resources](runtime.md#resource-creation).

## Resource captures

Kernel, shader, and `Callable` definitions can capture runtime buffers, textures,
uniforms, and samplers. Use `->` on a captured handle to record device operations:

```cpp
auto scale = device.create_uniform<float>(2.0f);
auto output = device.create_buffer<float>(4u);
Kernel1D scaled = [scale, output](BufferRead<float> input) {
    const auto i = dispatch_id().x;
    if_(i < output->size(), [&] {
        const auto value = input.read(i);
        output->write(i, value * scale->value());
    });
};
// Compile scaled, then bind only its explicit input parameter.
// Input and output must both contain an element for every active lane.
```

`buffer->read/write/size/atomic_fetch_add`, `texture->read/write/size/sample_level`,
and `uniform->value()` use the same device semantics as explicit proxies. A
runtime sampler converts to `SamplerRef` when passed to `sample_level`. Runtime
handles can also be passed to resource parameters of a `Callable`; their
conversion records a capture in the caller. Explicit proxies support both
`.` and `->` syntax.

Registration retains the allocation used while recording, including resources
reached through nested callables. Copying a definition preserves those bindings.
Reassigning the original host handle later does not retarget the capture, and
destroying that handle does not release a still-captured allocation. The capture
holds storage, not a copy of its contents: later uploads and uniform updates are
visible according to normal stream ordering. Compiling on a different device
reports `invalid_binding`.

Captures append to the entry's explicit parameters; callers bind only the
explicit parameters or graphics contracts. Repeated uses of the same captured
allocation are deduplicated and their access requirements combined. Captured
bindings remain separate from native pipeline caches, so equal code can share a
compiled pipeline while retaining different resources.

The dot syntax on a runtime handle remains host access. Immutable metadata such
as `buffer.size()` and `texture.width()/height()` is available during recording
and can become a host constant. Synchronous data access such as `buffer.download_at()`
or `upload()` and `uniform.read()/update()` is rejected while recording. Use
`buffer->read()` or `uniform->value()` for device data. Closures need not be
trivially copyable; their host definitions run synchronously and are not kept
for later execution. Captured DSL variables, expressions, and resource proxies
still cannot cross recording contexts; pass them as callable arguments instead.

## Control flow

All portable builders are in `runes::dsl` and re-exported in `runes`.

| Builder | Contract |
| --- | --- |
| `if_(condition, body)` | Record one branch; condition is a scalar DSL boolean, body is a zero-argument callable |
| `if_else(condition, then_body, else_body)` | Record both branches, selecting one at execution |
| `if_value(condition, then_body, else_body)` | Return the value of the selected branch |
| `for_(end, body)` | Unsigned induction from zero to exclusive end, step one |
| `for_(begin, end, body)` | Explicit begin, exclusive end, step one |
| `for_(begin, end, step, body)` | Unsigned bounds, positive compile-time constant step; body receives an immutable `UInt` snapshot |
| `while_(predicate, body)` | Predicate is a zero-argument lambda returning a scalar DSL boolean; execute its recorded statements before each iteration |
| `loop_(body)` | Unbounded device loop with explicit termination |
| `break_()`, `continue_()` | Apply to an enclosing device loop; invalid outside one |
| `return_()`, `return_(value)` | Exit the current recorded function; compute entries return void, callables follow their declared result type |

Loop bounds and steps use the same integer types as resource indices.
Host integers outside [0, UINT32_MAX] report `invalid_control_flow` while
recording. Floating-point values, booleans, enums and signed device integers
fail compilation. Choose bounds and steps that avoid unsigned induction overflow. A
zero/dynamic step is rejected during validation. Begin and end are captured as
device value snapshots once on each entry to a `for_` loop; changing the original
bound variables in the body does not change that loop's range. Interpreter and
LLVM CPU additionally limit accumulated loop iterations per lane to 1,000,000
and report an execution error when exceeded. The counter spans nested loops
and barrier resumptions; it is a host execution guard, not a GPU scheduling
guarantee.

```cpp
using namespace runes;

Kernel1D sum_four = [](BufferRead<float> input, BufferWrite<float> output) {
    Var sum = 0.0f;
    for_(4u, [&](UInt j) { sum += input.read(j); });
    output.write(dispatch_id().x, sum);
};
```

Use a predicate lambda for `while_`, so that reading mutable state and computing
its condition happen inside the device loop:

```cpp
Var index = 0u;
while_([&] { return index < 4u; }, [&] {
    index += 1u;
    if_(index == 2u, [&] { continue_(); });
});
```

The host invokes the predicate and body once to record them. On the device the
predicate runs before every iteration, including after `continue_()`, and once
more when the loop exits normally. A previously saved boolean value is not a
predicate. The optional `$while (condition) { ... };` syntax supplies the lambda
automatically.

The sum example assumes at least four input elements and an output element for
each dispatched lane. The host executes the `for_` body once to record the loop.

### Optional DollarSyntax

Include `runes/dsl/sugar.hpp` and link `Runes::DollarSyntax` to enable
`$if`, `$elif`, `$else`, `$for`, `$while`, `$loop`, `$break`, `$continue`, and
`$return`. They lower through the same builders and have the same device
semantics. Standard umbrella headers exclude this header. The compiler must
accept `$` in identifiers, as checked by [CMake](build.md#cmake-options).
End each control-flow expression with a semicolon, including the final
`$else` block in a chain. Conditions accept scalar DSL booleans. A mutable
predicate is read inside the corresponding device control flow.

```cpp
Var running = true;
Var i = 0u;
$while (running) {
    i += 1u;
    running = i < 4u;
};
```

Use `$return()` or `$return(value)` to exit a recorded function. Plain C++
`return` inside a `$` body exits the host recording lambda for that body.

## Callables and structs

`Callable<R(Args...)>` records its definition once, during its own construction,
in an independent function context. A call made from a kernel, shader, or another
callable records a call site; it does not run the callee's host definition again.
A `Callable` owns its
recorded function and nested dependencies, so a temporary capturing lambda is
valid and the original closure need not outlive construction.

```cpp
using namespace runes;

Callable<float(float)> square = [](Float x) { return x * x; };
Kernel1D squared = [square](BufferRead<float> input, BufferWrite<float> output) {
    const auto i = dispatch_id().x;
    output.write(i, square(input.read(i)));
};
```

Use native types in signatures, such as `float`, `uint3`, and `float4x4`, and
their DSL wrappers in the definition. `Value<T>` signature spellings
are also normalized to device values. `Callable square = [](Float x) { return
x * x; };` deduces the signature; a generic lambda needs an explicit signature.
Primitive, registered-record and `Struct` parameters pass independent values. A mutable reference
parameter, such as `Callable<void(float&)>`, requires a `Var<float>&` definition
parameter and a mutable `Var<float>` lvalue argument, and updates that caller local.
Resource parameters use proxies such as `BufferRead<float>` and preserve their
access contracts. Return types can be a primitive, registered record, `Struct`, or `void`, but not
a device reference, mutable Var, or a resource. A definition may borrow an
immutable Value through `const Value<T>&`; this still records a value formal,
never an alias of the caller's mutable position. Mutable state parameters
require explicit Var references. When an ordinary C++ helper needs local state,
initialize a Var from its immutable input rather than modifying a Float argument.

Each callable has its own return domain. `return_(value)` inside DSL control
flow exits that callable even from nested loops, then execution resumes after
the call. A normal C++ `return value;` records the final result when the host
definition finishes. For example:

```cpp
Callable<float(float)> nonnegative = [](Float value) {
    if_(value < 0.0f, [&] { return_(def(0.0f)); });
    return value;
};
Callable<void(float&)> increment = [](Var<float> &value) {
    value += 1.0f;
    return_();
};
```

Non-void callables must return a compatible value on every reachable path.
`build_error()` reports recording/validation failures before the callable is
used; a caller also propagates such failures. `ast_function()`, `ast_ptr()`
and `dump_ast()` inspect the independent source function. `recording()` retains
its resource leases separately from the AST.
Recursive call graphs are rejected. Calls must occur during recording and
cannot share local values across function contexts except through arguments.

Ordinary `helper(arguments...)` records the calling line for expansion diagnostics.
Wrappers can forward an earlier source location with `helper.call_at(where, arguments...)`.

### Call policy

`Device::compile` defaults to `CallPolicy::Auto`. Specify `CompileOptions::call_policy`
for the whole entry or call `with_policy` to get a copy of a Callable with a
per-site override. An override takes priority over the compile option. It
does not change other copies or recursively override calls inside the body.

```cpp
using namespace runes;

Callable<float(float)> step = [](Float x) { return x * 0.5f + 1.f; };
auto shared_step = step.with_policy(CallPolicy::Preserve);
Kernel1D update = [step, shared_step](BufferRead<float> src, BufferWrite<float> dst) {
    const auto i = dispatch_id().x;
    Var x = src.read(i);
    record_region("iteration", [&] {
        x = step(x);
        x = shared_step(x);
        x = shared_step(x);
    });
    dst.write(i, x);
};
CompilationDiagnostics report;
auto shader = device.compile(update, {.call_policy = CallPolicy::Inline, .diagnostics = &report});
```

In this example `step` is expanded at its call site. Both `shared_step` calls
use one retained function. To compare whole-entry policies on the same graph,
call the original `step` at all three sites and change only the compile option.

| Policy | Effect on an eligible compute call |
| --- | --- |
| `Auto` | Favors inlining at single sites, for small bodies with few sites, and when a known argument can simplify a branch. May retain a shared body. |
| `Inline` | Expands the call at the caller. Use it as the baseline for comparisons. |
| `Preserve` | Requests a device function. Compilation returns `unsupported` at the call site if retention is unavailable. |

Auto only retains calls on [qualified backends](backends.md#compute-callables).
No runtime backend has qualified yet. Explicit `Preserve` is available on all
four compute backends for eligible calls. Offline preparation can compare
the candidate heuristic by selecting Auto with `auto_preserve = true`.
The current heuristic inlines a single recorded call site. With up to three
sites it also inlines bodies estimated at 50 operations or fewer. The estimate
counts statements and expression nodes other than constants and locals.
When call specialization is active, a branch in the body and a known literal
value argument favor inlining. These thresholds are tuning choices.

Auto falls back to inlining in unsupported cases. Retention applies to
compute entries without barriers, shared storage, tile operations or subgroup
operations. A helper using private arrays, implicit dispatch or thread
builtins, or derivative functions must be inlined, as must a helper that
calls one of these. Pass an ID as an ordinary value when the helper needs it.
Raster entries use inlining. See [backend behavior](backends.md#compute-callables)
for the generated forms and limitations.

For each independently recorded definition,
`report.preparation.expansion_sources` includes `decisions` with the call site,
body operation estimate, reason and `retained` flag. Inspect actual decisions
when comparing policies. `record_region(name, void_lambda)` executes the lambda
immediately and records inclusive host time and new node count. Read the
kernel's `recording().diagnostics.regions` or `report.preparation.recording_regions`.
Nested regions overlap. Region labels do not affect shader identity. Use
[command profiling](runtime.md#completion-and-profiling) for GPU intervals.

`Struct<T...>` is the anonymous `Value<std::tuple<T...>>` form, with fields
accessed by `.get<I>()`. It shares aggregate IR, calls and lowering with named
records. Resource payloads use the plain host `std::tuple<T...>` or registered
record, never a DSL handle. Initialize `Var<T>` from `value.get<I>()` when a
member needs mutable state.

## SIMT and memory

`set_block_size(x, y, z)` fixes a compute kernel's threadgroup dimensions.
It takes host integers and must appear at most once at the top level.
Missing y and z axes default to one. Each axis must be positive, and axes
outside the kernel dimensionality must be one. Calls inside a DSL control-flow
block, a Callable or a graphics shader fail recording. See the
[default shapes and variant API](runtime.md#compilation-and-binding).

`dispatch_id()`, `dispatch_size()`, `thread_id()`, `threadgroup_id()`, and
`threadgroup_size()` return `BuiltinUInt3` with `.x/.y/.z` unsigned snapshots.
Dispatch extents describe the logical lanes; group sizes describe their grouping.
Runtime validation checks dimensionality and device limits. Partial final groups
are supported only when the device advertises `non_uniform_threadgroups` and
the prepared kernel has no nested barriers.

`Array<T, N>` allocates private per-lane storage. `ThreadgroupArray<T, N>`
allocates storage shared within a group. Both expose `read(index)` and
`write(index, value)` and use fixed compile-time counts. `PrivateArray<T>(count)`
also provides `read`/`write`, with a host-selected extent at recording time and
`size()` returning that host extent. Counts must be in `[1, UINT32_MAX]`; invalid
counts fail recording. It lowers to the same fixed-count IR allocation as
`Array<T, N>`, supports every extent in this range without template buckets, and
does not add dynamic device allocation. Arrays belong to their recording
context; callers must keep every device index below the recorded count.
Private reads return snapshots that survive later writes; each lane starts
with zero values. `Array<T, N>` also exposes its fixed `size()`.
Shared allocations contribute to the device's shared
memory limit. There is no synchronization between different threadgroups in a
single dispatch.

`threadgroup_barrier()` is compute-only. It can appear at top level or inside
branches and loops whose control flow is proven uniform within each threadgroup.
Different groups may take different branches or execute different iteration
counts, including zero. All lanes of one group must encounter the same sequence
of barriers.

Uniformity is checked on the recorded Callable graph and after expansion,
using actual arguments, reference aliases and reference writes. Constants,
uniforms, dispatch/group sizes, group IDs and
resource sizes are uniform; pure operations preserve uniformity when their
operands are uniform. Lane/global IDs and buffer, texture, private and shared
memory reads are conservatively divergent, as are atomic and ray-query results.
The analysis tracks mutable locals through assignments, branch joins and loop
backedges. A later iteration becoming divergent is rejected even if the first
iteration's condition is uniform. It does not prove equal values across distinct
divergent branches or use memory contents to establish uniformity.

Uniform `break_()` and `continue_()` are supported. Divergent exits from a loop
containing a barrier are rejected, including exits after that barrier which
could skip a later iteration. A kernel containing any barrier still cannot
contain an explicit entry `return_()` in its finalized structured blocks.
Callable returns lower to local control flow and are accepted only when any
resulting barrier guards satisfy the same uniformity rules. Failed proofs report
`divergent_barrier` at the relevant barrier or exit source location.

Kernels with nested barriers require complete threadgroups on every axis,
regardless of `non_uniform_threadgroups`. Runtime rejects a partial group during
recording and checks again at submission. For a tail, round the dispatch up to
whole groups and guard data accesses while keeping barriers outside lane-dependent
conditions. Padded lanes must supply the algorithm's neutral values before
participating. Kernels with only top-level barriers keep their existing partial
group behavior. See [backend execution](backends.md#interpreter-execution) for
host continuation state and [dispatch validation](runtime.md#command-recording).

`BufferReadWrite<std::int32_t>` and `BufferReadWrite<std::uint32_t>` expose
`atomic_fetch_add(index, value)`, returning the prior value. Compute kernels
also expose this operation on `BufferReadWrite<float>` and captured float
buffers. Host backends provide reference execution; native GPU support requires
the exact [FP32 buffer atomic capability](compute.md#fp32-buffer-atomic-addition).
No shared-array atomic API is exposed. The interpreter executes groups and lanes in a fixed
order; GPU lanes are concurrent. Interpreter determinism does not make an
unsynchronized GPU program race-free.

## Current limits

The language has no f16/f64/i64 types, aggregate comparisons, matrix division,
primitive bool buffers, dynamic device allocation, general subgroup operations,
writable bindless tables, procedural ray geometry, kernel-level automatic differentiation,
device function pointers, or GPU coroutines. Texture sampling uses explicit LOD. Raster stages have additional [graphics limits](graphics.md#limits).
Pure scalar/vector Callables support [first-order automatic differentiation](autodiff.md).

The interpreter diagnoses out-of-bounds accesses in every configuration. Debug
builds also diagnose integer divide/modulo by zero, signed divide/modulo overflow,
float-to-integer conversions outside the target range, and non-finite sample
coordinates with source/IR context. Release builds require valid numeric domains.
Those diagnostics do not establish identical runtime bounds checking on Metal.
Validate kernels with a Debug interpreter and obey the
[backend contracts](backends.md) when deploying them to a GPU.

## Standalone host math

`runes/math/host.hpp` provides immediate arithmetic on `float2/3/4` and square
matrices without DSL or Runtime dependencies. `runes/math.hpp` exposes both host
and recording overloads. Matrix storage is column-major; `m(row, column)`,
`matrix_from_rows<N>`, and `matrix_to_rows` make external row-major boundaries
explicit. Default matrices remain zero; request `identity_matrix<N>()` explicitly.
Vector padding and `float3` alignment are unchanged.

Host and DSL support dot, cross, length, normalization and transpose.
`normalize_safe(v, minimum_squared_length)` clamps the squared length before
normalizing; callers choose a positive threshold. `normalize` is unguarded.
Host min/max keep the first operand on equal/unordered comparisons, and abs
clears the sign bit including negative zero. Host matrix determinant uses the
same compensated formula as the DSL. Host FP64 validation remains the caller's
responsibility; no new device precision is implied.
