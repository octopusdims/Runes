# DSL reference

[Manual index](README.md) · [API index](api.md#dsl)

Include `runes/dsl.hpp` or `runes/dsl/syntax.hpp` and link `Runes::Core` for
recording. Backend entry headers also expose the DSL needed to construct and
execute kernels.

## Recording model

`Kernel1D`, `Kernel2D`, and `Kernel3D` record a `void` lambda synchronously during
construction. The lambda's resource proxies identify explicit logical
parameters, in declaration order. Ordinary operators record typed values and
local declarations; assignments and control-flow builders append statements to structured blocks.
A recorded kernel contains IR and can be compiled for multiple devices.

Ordinary C++ code executes on the host during recording. A C++ loop can unroll a
fixed number of operations. A C++ conditional chooses which operations to
record. Use DSL control flow when the condition or loop depends on device data.
Expressions and resource proxies belong to their recording context; do not
retain them for use in a different kernel or after recording has ended.

```cpp
using namespace runes;

Kernel1D classify = [](BufferRead<float> input, BufferWrite<float> output) {
    const auto i = dispatch_id().x;
    if_(i < output.size(), [&] {
        if_else(input.read(i) > 0.0f,
                [&] { output.write(i, 1.0f); },
                [&] { output.write(i, 0.0f); });
    });
};
```

The caller must bind input and output buffers with compatible extents. A guard
against the output size does not validate the input's size.

`build_error()` returns `const std::optional<Error>&`. Check it when inspecting
recording independently; `Device::compile` also propagates it.
`ir_function()` provides a const reference, `ir_ptr()` a shared const handle, and
`dump_ir()` a textual representation.

## Types and expressions

| Category | Host representation | Recording representation |
| --- | --- | --- |
| Scalar | `bool`, `std::int32_t`, `std::uint32_t`, `float` | `Var<T>`; aliases `Bool`, `Int`, `UInt`, `Float`; read-only `Expr<T>` views |
| Vector | `bool2/3/4`, `int2/3/4`, `uint2/3/4`, `float2/3/4` | `Var<T>` and corresponding aliases such as `Bool2`, `Float4`; read-only `Expr<T>` views |
| Matrix | `float2x2`, `float3x3`, `float4x4` | `Var<T>` values or read-only `Expr<T>` views |
| Composite expression | No buffer ABI representation | `Struct<T...>` containing member expressions |

`Var<T>` records a mutable local; assignment and `+=`, `-=`, `*=` append device
statements. Ordinary arithmetic, comparisons, resource reads, and `def(value)`
produce `Var<T>` snapshots. Their values are stored when the corresponding device
statement executes and survive later changes to the original operands.
Copying or moving a `Var<T>` creates an independent local initialized from its
current value. Assigning one variable to another copies its value without
changing either variable's identity.

`Expr<T>` is an explicit read-only view of an existing IR node. It is not a
mutable value or a rebindable host handle; assigning to an `Expr<T>` is rejected.
Use `Var<T>` for stored results and mutable state.
Initialize locals and array entries before reading them rather than relying on
backend-specific storage initialization.

```cpp
UInt value = 1u;
const auto saved = value + 2u; // Saves 3 on the device.
UInt copied = value;          // Independent local, initially 1.
value = 9u;                   // saved remains 3; copied remains 1.
copied = 4u;                  // value remains 9.
```

Arithmetic requires matching DSL operand types. Host literals are converted to
the corresponding DSL type. Boolean arithmetic is rejected; integer modulo and
bitwise operations require integer operands. Comparisons produce scalar boolean
values and do not accept aggregate vector/matrix comparisons. Scalar boolean
`&`, `|`, and `!` provide logical conjunction, disjunction, and negation.
Both operands of `&` and `|` are evaluated. DSL `&&` and `||` are rejected;
use `if_` to guard resource accesses and other conditional effects. Parenthesize
comparisons, for example `(x < width) & (y < height)`.

Matrices support addition, subtraction and matrix multiplication. Matrix
division and matrix casts are rejected by IR validation. `cast<T>` explicitly
converts scalar/vector numeric types while preserving the shape. Conversions
between signed and unsigned 32-bit integers preserve the bit pattern.

Vector and matrix helpers are in `runes::dsl`:

- `make_vector<Scalar, N>`, `make_float2/3/4`, `make_uint2/3` construct vectors.
- `make_float2x2/3x3/4x4` construct matrices from column vectors.
- `extract<I>(vector)` extracts a scalar; `extract<I>(matrix)` extracts a column.

See [data layout](architecture.md#data-layout) before sharing host memory with a
backend. In particular, `float3` occupies 16 bytes in host storage.

## Resource parameters

Resource proxies describe device access. Runtime allocations are bound later;
see [resource creation](runtime.md#resource-creation).

| Proxy | Bound runtime type | Operations |
| --- | --- | --- |
| `BufferRead<T>` | `Buffer<T>` | `size`, `read` |
| `BufferWrite<T>` | Mutable `Buffer<T>` | `size`, `write` |
| `BufferReadWrite<T>` | Mutable `Buffer<T>` | `size`, `read`, `write`; integer `atomic_fetch_add` |
| `Uniform<T>` | `UniformValue<T>` | `value()` or conversion to `Expr<T>` |
| `TextureRead<float4>` | `Texture2D<float4>` | `size`, `read`, `sample_level` |
| `TextureWrite<float4>` | Mutable `Texture2D<float4>` | `size`, `write` |
| `TextureReadWrite<float4>` | Mutable `Texture2D<float4>` | `size`, `read`, `write`, subject to backend sampling restrictions |
| `SamplerRef` | `Sampler` | Passed to a texture sampling operation |

Buffer indices are `Expr<std::uint32_t>`; `read` also accepts convertible host
integer indices. `size()` is a device value snapshot. Boolean buffer elements are
unsupported, including boolean vectors. Uniforms support the primitive types,
including booleans. The public texture format is RGBA32F with `float4` pixels.
Texture coordinates for read/write are `Expr<uint2>`; texture `size()` returns
x/y extent expressions and z equal to one.

`texture.sample_level(sampler, uv, lod)` takes `Expr<float2>` normalized
coordinates and a float LOD. IR validation requires the LOD to be a literal
constant equal to `0.0f`; there are no mip chains. Samplers select nearest or
linear filtering and clamp-to-edge or repeat addressing independently in u/v.
The backend's texture access rules also apply; see
[MSL lowering](architecture.md#msl-lowering).

Kernel/shader closure types must be trivially copyable. Capture host constants
or lightweight `Callable` values by value; pass runtime resources as explicit
parameters or graphics resource contracts. Capturing a RAII resource handle by
value fails the closure constraint. Guarded host accessors such as buffer
`size/read/upload` also reject access while recording, including access through
a captured reference. Runtime resource state must not be frozen into IR by
reading it from the recording lambda.

## Control flow

All portable builders are in `runes::dsl` and re-exported in `runes`.

| Builder | Contract |
| --- | --- |
| `if_(condition, body)` | Record one branch; condition is `Expr<bool>`, body is a zero-argument callable |
| `if_else(condition, then_body, else_body)` | Record both branches, selecting one at execution |
| `for_(end, body)` | Unsigned induction from zero to exclusive end, step one |
| `for_(begin, end, body)` | Explicit begin, exclusive end, step one |
| `for_(begin, end, step, body)` | Unsigned bounds, positive compile-time constant step; body receives `Var<std::uint32_t>` |
| `while_(predicate, body)` | Predicate is a zero-argument lambda returning a scalar DSL boolean; execute its recorded statements before each iteration |
| `loop_(body)` | Unbounded device loop with explicit termination |
| `break_()`, `continue_()` | Apply to an enclosing device loop; invalid outside one |
| `return_()` | Record an early exit from a compute entry |

DSL loop bounds use `u32`; converted host bounds must be nonnegative and in
range. Choose bounds and steps that avoid unsigned induction overflow. A
zero/dynamic step is rejected during validation. Begin and end are captured as
device value snapshots once on each entry to a `for_` loop; changing the original
bound variables in the body does not change that loop's range. The interpreter additionally
limits accumulated loop iterations per lane to 1,000,000 and reports an
execution error when exceeded; that is an interpreter execution guard, not a
GPU scheduling guarantee.

```cpp
using namespace runes;

Kernel1D sum_four = [](BufferRead<float> input, BufferWrite<float> output) {
    Float sum = 0.0f;
    for_(4u, [&](UInt j) { sum += input.read(j); });
    output.write(dispatch_id().x, sum);
};
```

Use a predicate lambda for `while_`, so that reading mutable state and computing
its condition happen inside the device loop:

```cpp
UInt index = 0u;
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

## Callables and structs

`Callable<R(Args...)>` invokes its definition during recording, so its
operations are inlined into the surrounding IR. It is not a device function
pointer. Captureless functions/lambdas can be held as function pointers. A
capturing callable must refer to a suitable lvalue function object; that
reference is non-owning and must stay alive through kernel/shader construction.
A temporary capturing lambda cannot provide that lifetime.

```cpp
using namespace runes;

Callable<Float(Expr<float>)> square = [](Expr<float> x) { return x * x; };
Kernel1D squared = [square](BufferRead<float> input, BufferWrite<float> output) {
    const auto i = dispatch_id().x;
    output.write(i, square(input.read(i)));
};
```

`Struct<T...>` and `make_struct(values...)` group member expressions, accessed
with `.get<I>()`. They are useful as callable results. Members expand in the
frontend; `Struct` has no standalone IR aggregate-storage type and cannot be a
buffer element or a uniform payload.

## SIMT and memory

`dispatch_id()`, `dispatch_size()`, `thread_id()`, `threadgroup_id()`, and
`threadgroup_size()` return `BuiltinUInt3` with `.x/.y/.z` unsigned expressions.
Dispatch extents describe the logical lanes; group sizes describe their grouping.
Runtime validation checks dimensionality and device limits. Partial final groups
are supported only when the device advertises `non_uniform_threadgroups`.

`Array<T, N>` allocates private per-lane storage. `ThreadgroupArray<T, N>`
allocates storage shared within a group. Both expose `read(index)` and
`write(index, value)` and use fixed compile-time counts. Private arrays must
have a nonzero count. Shared allocations contribute to the device's shared
memory limit. There is no synchronization between different threadgroups in a
single dispatch.

`threadgroup_barrier()` is valid only as a top-level compute statement. A
barrier inside a branch or any loop is rejected even if its condition appears
uniform. A kernel containing a barrier cannot contain an explicit `return_()`
anywhere in its structured blocks; IR validation rejects that combination.

`BufferReadWrite<std::int32_t>` and `BufferReadWrite<std::uint32_t>` expose
`atomic_fetch_add(index, value)`, returning the prior value. No shared-array
atomic API is exposed. The interpreter executes groups and lanes in a fixed
order; GPU lanes are concurrent. Interpreter determinism does not make an
unsynchronized GPU program race-free.

## Current limits

The language has no f16/f64/i64 types, aggregate comparisons, matrix division,
bool buffers, buffer-stored structs, dynamic device allocation, subgroups,
bindless resources, ray tracing, automatic differentiation, device function
pointers, or GPU coroutines. Texture sampling is limited to explicit constant
LOD zero. Raster stages have additional [graphics limits](graphics.md#limits).

The interpreter diagnoses out-of-bounds accesses, signed divide/modulo
overflow, float-to-integer conversions outside the target range, and non-finite
sample coordinates with source/IR context. Those diagnostics do not establish
identical runtime bounds checking on Metal. Validate kernels on the interpreter
and obey the [backend contracts](backends.md) when deploying them to a GPU.
