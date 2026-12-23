# DSL reference

[Manual index](README.md) · [API index](api.md#dsl-symbols)

Include `<runes/dsl.hpp>` (or any backend header, which brings the DSL along) and link `Runes::DSL`.

## Writing shaders

A Runes kernel is a plain C++ lambda that runs **once on the host** to record a typed device program. Once you internalize two rules, everything else falls into place:

1. **Host C++ vs device DSL:** ordinary C++ `if` and `for` run while recording (great for compile-time switches and static unrolling). Use `if_`/`for_`/`while_` (or optional `$if`/`$for`/`$while`) whenever a branch or loop depends on device data.
2. **Snapshots vs mutable locals:** expressions and resource reads return an immutable `Value<T>`. Declare mutable state with `Var<T>` (or `clone(x)`).

```cpp
#include <runes/dsl/sugar.hpp> // optional $if / $return syntax
using namespace runes;

Kernel1D classify = [](BufferRead<float> input, BufferWrite<float3> output, Float gain) {
    const auto i = dispatch_id().x;
    $if (i >= output.size()) { $return(); };

    // Out-of-range reads return 0.f without touching memory.
    const auto value = input.read_or(i, 0.f);

    // `if_value` runs only the taken branch on the device.
    const auto base = if_value(
        value < 0.f,
        [&] { return dsl::make_float3(0.f, 0.f, -value); },
        [&] { return dsl::make_float3(value, 0.f, 0.f); });

    auto color = clone(base); // mutable Var<float3>
    $if (value == 0.f) { color.g = 1.f; };
    color *= gain;
    output.write(i, color);
};
```

### Common compiler errors and fixes

| What happened | What to do instead |
| --- | --- |
| `auto prev = my_var;` fails to compile | `Var` is noncopyable on purpose. Use `snapshot(my_var)` for an immutable value, or `clone(my_var)` for an independent mutable copy. |
| Assigning to a `Value` fails | Declare mutable state with `Var` or initialize it with `clone(...)`. |
| Writing to a copied lane (`auto x = v.x; x = 1.f;`) fails | Assign the original vector lane directly (`v.x = 1.f`), or copy into `Var x = v.x`. |
| Assigning directly to a swizzle (`v.xy() = ...`) fails | Use `v.set_swizzle<0, 1>(rhs)` with distinct destination indices. |
| Scalar DSL `&&` or `\|\|` fails to compile | Combine safe predicates with `all(...)` / `any(...)`, or nest `if_` when the second test needs a guard. |
| Plain `return` inside `$if` / `$for` behaves strangely | Plain `return` exits the host recording lambda. Use `$return()` / `$return(v)` (or run `runes-lint`). |
| Buffer/loop index is rejected | Use `UInt` or a nonnegative host integer fitting `uint32_t`. |
| "recording context expired" error | Don't reuse DSL values or proxies from another kernel/Callable; pass them as parameters instead. |

## Recording model

`Kernel1D`, `Kernel2D`, and `Kernel3D` record a `void` lambda synchronously on construction and validate the resulting AST + capture layout.

- A kernel with no captured runtime handles is device-independent and can compile on any backend.
- A kernel that captures runtime buffers/textures/samplers stays tied to the device that owns those handles (see [Rebinding resource banks](runtime.md#rebinding-resource-banks) if you want to swap buffers without recompiling).
- Inspect a recorded kernel with `build_error()`, `dump_ast()`, `ast_ptr()`, or `recording()`. Use `Kernel::create(kernel.recording())` to inspect lowered IR via `dump_ir()`.

## Values and variables

| Category | Host type | DSL immutable | DSL mutable |
| --- | --- | --- | --- |
| Scalar | `bool`, `int32_t`, `uint32_t`, `float` | `Bool`, `Int`, `UInt`, `Float` (`Value<T>`) | `Var<T>` |
| Vector | `bool2..4`, `int2..4`, `uint2..4`, `float2..4` | `Bool2..4`, `Int2..4`, `UInt2..4`, `Float2..4` | `Var<T>` |
| Matrix | `float2x2`, `float3x3`, `float4x4` | `Value<floatNxN>` | `Var<floatNxN>` |
| Record / tuple | `RUNES_STRUCT` type, `std::array`, `std::tuple` | `Value<T>`, `Struct<T...>` | `Var<T>` |

Three helpers control snapshots and copies:

- `def(host_value)` — lift a host literal, vector, or registered struct into a device constant.
- `snapshot(x)` — read the current immutable `Value<T>` of a `Var`, vector lane, struct field, or readable storage view.
- `clone(x)` — allocate a fresh mutable `Var<T>` initialized from `x`.

```cpp
Var count = 1u;
const auto before = snapshot(count); // stays 1 even after count changes
auto copy = clone(count);            // independent mutable Var starting at 1
count += 2u;                         // count == 3, before == 1, copy == 1
```

Key details:
- Copying a `Value<T>` emits no IR; it always refers to the snapshot at its creation point (including for resource loads, atomics, texture samples, and ray hits).
- `Var<T>` supports `=`, `+=`, `-=`, `*=`, `/=`, integer `%=`, bitwise compound assignments, and explicit `load()` / `store(v)`. Right-hand sides always evaluate completely before updating the destination.
- Move-constructing a `Var` transfers the handle without emitting device instructions; move-assigning writes the device value and keeps both handles bound to their own slots.
- Default-constructed `Var<T>` initializes to zero (or registered struct member defaults) each time its declaration runs.

## Expressions and vectors

- **Matching types & scalar broadcasts:** numeric arithmetic (`+`, `-`, `*`, `/`) requires matching element types and literal suffixes (`0.5f` for floats, `1u` for unsigned). Vectors combine directly with their exact scalar element type in either order (`color * 0.5f`, `0.5f * color`, `color *= gain`). Use `Float3{1.f}` or `UInt2{0u}` to splat a scalar explicitly.
- **Comparisons:** scalar comparisons produce `Bool`; vector comparisons produce `Bool2`/`Bool3`/`Bool4` and also broadcast their exact scalar type (`all(color >= 0.f)`, `any(color > 1.f)`).
- **Boolean helpers & selection:** `all(...)`, `any(...)`, and `none(...)` reduce either multiple scalar `Bool`s or a single `Bool2..4`. `select(cond, a, b)` chooses between two matching scalars/vectors. Both `all`/`any`/`none` and `select` evaluate **all arguments eagerly**—use `if_` or `if_value` when an operand needs guarding.
- **Casts and bitcasts:** `cast<To>(x)` converts numeric scalars/vectors while keeping the lane count. `bitcast<To>(x)` reinterprets 32-bit lanes between `float`/`int32_t`/`uint32_t` without conversion. `UInt` shifts (`<<`, `>>`) mask shift counts by `31u` and shift logically.
- **Vector lanes & swizzles:**
  - Read lanes with `.x/.y/.z/.w` or `.r/.g/.b/.a` (lazy projections—unused lanes generate no IR).
  - Mutate individual lanes on a `Var` (`color.g = 1.f`, `v.z *= -1.f`).
  - Swizzle with `.xy()`, `.xyz()`, `.zyx()`, `.rgb()`, or `.swizzle<2, 0, 0>()` (returns a `Value`).
  - Write multiple lanes at once on a `Var` via `v.set_swizzle<0, 2>(v.zx())` (reads RHS before writing; destination indices must be unique).
- **Constructors & matrices:** `dsl::make_float2/3/4`, `dsl::make_uint2/3/4`, `dsl::make_float4(rgb, 1.f)`, `dsl::make_float2x2/3x3/4x4` (from column vectors), and `dsl::extract<I>(vec_or_mat)`. Matrices support `+`, `-`, and `*` (no matrix division or comparison).

## Registered structs

Include `<runes/struct.hpp>` (header-only for pure data descriptions) and register plain C++ structs at global scope with `RUNES_STRUCT`:

```cpp
#include <runes/struct.hpp>

namespace sim {
struct Particle {
    runes::float3 position{};
    float mass{1.0f};
    bool active{true};
    std::array<float, 3> weights{};
};
}
RUNES_STRUCT(sim::Particle, position, mass, active, weights);
```

- Supported members: Runes scalars/vectors/matrices, other `RUNES_STRUCT` types, `std::array`, fixed C arrays, and tuples. Structs must be nonempty, standard-layout, and trivially copyable. (MSVC requires `/Zc:preprocessor`, enabled automatically by `Runes::DollarSyntax` or CMake target flags.)
- **Canonical layout:** `data_layout<T>()` defines device storage independently of host struct padding or `offsetof`: each member aligns to its own alignment, 3-vectors occupy 4 lanes (16 bytes), matrices are column-major 16-byte aligned, and `bool` fields take 32 bits (0 or 1). Host uploads/downloads pack and unpack registered fields automatically and zero padding.
- **In shaders:** `Value<T>` gives immutable named fields; `Var<T>` gives mutable fields with compound updates (`p.mass *= 2.f`, `p.weights[1] = 0.5f`). Omitted trailing fields in `Value<T>{first}` keep their C++ member defaults. If a field name collides with a handle method (`load`, `store`, `get`, `node`), access it via `field<&T::member>(x)`.
- **In storage:** `Buffer<T>`, `ImmutableBuffer<T>`, `UniformValue<T>`, and `PrivateArray<T>` all accept registered structs. Field views like `particles[i].mass.load()` / `.store(v)` touch only that field.
- **Anonymous tuples:** `Struct<T...>` (`Value<std::tuple<T...>>`) uses `.get<I>()` and shares the same aggregate lowering as named structs.

## Control flow

| Builder | Behavior |
| --- | --- |
| `if_(cond, body)` / `if_else(cond, then_fn, else_fn)` | Structured device branch |
| `if_value(cond, then_fn, else_fn)` | Lazy device branch returning a matching `Value<T>` (works with vectors, matrices, arrays, and structs) |
| `for_(end, body)` / `for_(begin, end, [step,] body)` | Unsigned `UInt` loop `[begin, end)`; bounds snapshot on entry; step must be a positive compile-time constant |
| `while_(pred_fn, body)` | Re-evaluates `pred_fn()` before every iteration (including after `continue_()`) |
| `loop_(body)` | Infinite loop exited via `break_()` or `return_()` |
| `break_()`, `continue_()` | Exit or advance the innermost device loop |
| `return_()`, `return_(val)` | Exit the current kernel (`void`) or `Callable` |

```cpp
Var i = 0u;
while_([&] { return i < 4u; }, [&] {
    i += 1u;
    if_(i == 2u, [&] { continue_(); });
});
```

On Interpreter and LLVM CPU, a per-lane safety counter aborts execution if a lane exceeds 1,000,000 accumulated loop iterations.

### Optional DollarSyntax

Include `<runes/dsl/sugar.hpp>` and link `Runes::DollarSyntax` for `$if`, `$elif`, `$else`, `$for`, `$while`, `$loop`, `$break`, `$continue`, and `$return`. They expand to the exact same builders above, automatically wrap `$while` conditions in a predicate lambda, and require a trailing semicolon after each complete statement:

```cpp
Var remaining = 4u;
$while (remaining > 0u) {
    remaining -= 1u;
    $if (remaining == 1u) { $break; };
};
```

Always use `$return()` / `$return(value)` inside `$` blocks—plain C++ `return` exits the host lambda during recording.

## Callables and call policy

`Callable<R(Args...)>` records its body once on construction in its own function context. Calling it from a kernel, shader, or another Callable emits a call site without re-running the host lambda.

```cpp
Callable<float(float)> clamp_pos = [](Float x) {
    if_(x < 0.f, [&] { return_(def(0.f)); });
    return x;
};
Callable<void(float &)> step_val = [](Var<float> &x) {
    x = clamp_pos(x) + 1.f;
};
```

- Pass native types in the signature (`float`, `float3`, `Particle`, `float &`, `BufferRead<float>`); omit the signature on non-generic lambdas to deduce it (`Callable sq = [](Float x) { return x * x; };`).
- Mutable reference parameters (`T &` / `Var<T> &`) update the caller's `Var`. Return types cannot be references, `Var`, or resource proxies. Recursive call graphs are rejected.
- `return_(val)` exits only the current `Callable`, even from nested loops. Use `fn.call_at(where, args...)` to forward a custom `std::source_location`.

### Call policy and `record_region`

By default, `Device::compile` uses `CallPolicy::Auto`. Override it globally via `CompileOptions::call_policy` or per call site with `helper.with_policy(CallPolicy::Preserve)`.

| Policy | Effect |
| --- | --- |
| `CallPolicy::Auto` | Inlines by default. Set `CompileOptions::experimental_auto_preserve` to evaluate [complexity-based sharing](backends.md#compute-callables-callpolicy) on the selected device. |
| `CallPolicy::Inline` | Always expand at the call site |
| `CallPolicy::Preserve` | Emit a native helper function across all four compute backends (`unsupported` if the helper uses barriers, shared/private arrays, tile/subgroup ops, dispatch builtins, or autodiff—pass IDs as arguments instead) |

Wrap any host recording helper in `record_region("name", [&] { ... })` to measure its host recording time and node count in `CompilationDiagnostics` or `Runes::Debug` without affecting program identity.

## Typed dispatch

`DispatchTable` and `dispatch()` turn a device `UInt` tag into structured branches over a finite set of host implementations—no device function pointers or vtables:

```cpp
struct Matte {
    static constexpr std::uint32_t tag = 0;
    static Float eval(Float x) { return x * 0.5f; }
};
struct Plastic {
    static constexpr std::uint32_t tag = 1;
    static Float eval(Float x) { return x * x; }
};
using BsdfTable = DispatchTable<Matte, Plastic>;

// Inside a kernel or Callable:
const auto f = BsdfTable::dispatch(
    material_tag, active_candidates,
    [] { return Float{0.f}; }, // required fallback for unmatched tags
    [&]<typename Impl> { return Impl::eval(roughness); });
```

- Every implementation type needs a unique `static constexpr` integer or enum `tag` fitting `uint32_t`.
- Pass a `DispatchCandidates{tag_span}` registry to record only the implementations present in a scene; unregistered tags execute the fallback.
- You can constrain the generic visitor lambda with a C++20 concept (`[&]<HasEmission Impl>`) so only matching implementations are recorded for that operation.
- For ad-hoc tags without a table type, use `dispatch(tag, fallback, dispatch_case(0u, fn0), dispatch_case(1u, fn1))` or `dispatch<TagA, TagB>(tag, fallback, [&]<auto T> { ... })`.

## Dispatch values and binding groups

Compute kernels can take plain immutable `Value<T>` parameters (`UInt`, `Float4`, matrices, fixed arrays, or `RUNES_STRUCT`s). Values are copied at bind time—changing them between dispatches needs no uniform buffer, upload command, or recompilation.

Group related resources and dispatch values into a `RUNES_BINDING_GROUP` so kernels and Callables stay readable:

```cpp
struct SimPass {
    runes::ReadBuffer<Particle> input;
    runes::WriteBuffer<Particle> output;
    float dt;
};
RUNES_BINDING_GROUP(SimPass, input, output, dt);

Kernel1D step = [](BindingGroup<SimPass> pass) {
    const auto i = dispatch_id().x;
    if_(i < pass.output.size(), [&] { /* use pass.input, pass.output, pass.dt */ });
};
```

`ReadBuffer<T>` binds either `Buffer<T>` or `ImmutableBuffer<T>` (exposing `BufferRead<T>`); `WriteBuffer<T>` binds `Buffer<T>` (`BufferWrite<T>`); plain `Buffer<T>` and `Texture2D<float4>` fields expose read/write proxies. Binding groups can nest and have no device memory layout of their own.

## Resources and captures

| Proxy | Runtime handle | Device operations |
| --- | --- | --- |
| `BufferRead<T>` | `Buffer<T>`, `ImmutableBuffer<T>` | `size()`, `read(i)`, `read_or(i, fallback)`, `operator[](i)` |
| `BufferWrite<T>` | `Buffer<T>` | `size()`, `write(i, v)`, `operator[](i)` |
| `BufferReadWrite<T>` | `Buffer<T>` | `size()`, `read`, `read_or`, `write`, `atomic_fetch_add` (int32/uint32/float) |
| `Uniform<T>` | `UniformValue<T>` | `value()`, `ref()`, implicit `Value<T>` conversion |
| `TextureRead<float4>` | `Texture2D<float4>` | `size()`, `read(uint2)`, `sample_level(sampler, uv, lod)` |
| `TextureWrite<float4>` | `Texture2D<float4>` | `size()`, `write(uint2, float4)` |
| `TextureReadWrite<float4>` | `Texture2D<float4>` | `size()`, `read`, `write` (cannot mix sampling and direct access on one parameter) |
| `SamplerRef` | `Sampler` | Passed to `sample_level` |
| `AccelRef` | `raytracing::Accel` | `trace_closest(ray[, mask])`, `occluded(ray[, mask])` |

- **Index & coordinate rules:** buffer/array indices accept `UInt` or nonnegative host integers in `[0, UINT32_MAX]`. Texture `read`/`write` takes `uint2` / `Value<uint2>`; `sample_level` takes `float2` / `Value<float2>` UV and `float` / `Float` LOD.
- **Captures (`->`):** kernels, shaders, and Callables can capture runtime handles in their lambda closure and access them on the device with `->` (`buf->read(i)`, `buf->read_or(i, 0.f)`, `tex->sample_level(...)`, `uniform->value()`). Dot syntax (`.size()`, `.width()`) stays host metadata; synchronous host transfers (`upload`/`download`) throw if called during recording.
- **Access modes vs C++ `const`:** device read/write permissions come from the proxy type, not host `const`. Only `ImmutableBuffer<T>` enforces read-only storage at both compile time and runtime.

## Device math

Include `<runes/math.hpp>` for both host and DSL overloads, or `<runes/math/host.hpp>` for header-only host math with zero DSL/Runtime dependency.

- **Elementary & vector helpers (host + DSL):** `lerp(a, b, t)`, `saturate(x)`, `step(edge, x)`, `smoothstep(lo, hi, x)`, `reflect(i, n)`, `refract(i, n, eta)`, `min_component(v)`, `max_component(v)`, `dot`, `cross` (`float3`), `length`, `normalize`, `normalize_safe(v, min_sq_len)`, `splat<N>`, `scale`, `transpose`, and compensated `determinant(mat)`.
- **Transcendentals & FP utilities (FP32 scalar/vector):** `sqrt`, `sin`, `cos`, `floor`, `atan2(y, x)`, `acos`, `exp`, `exp2`, `log2`, `pow(x, y)`, `fma(a, b, c)`, `isfinite`, `next_float_up`, `next_float_down`, `nextafter`.
  - Keep inputs in valid finite domains (`sqrt(x >= 0)`, `acos(|x| <= 1)`, `log2(x > 0)`, `pow(x >= 0)`).
  - `min`, `max`, and `clamp` use ordered comparisons that keep the first operand on ties or NaN; `abs` clears the sign bit.
  - With default `fast_math = false`, Vulkan uses a range-reduced polynomial for `acos` (avoiding cancellation near `+1`) and `fma` keeps `NoContraction`.
- **Matrix layout:** matrices are column-major; use `m(row, col)`, `matrix_from_rows<N>`, `matrix_to_rows`, and `identity_matrix<N>()` for row-major conversions.

## SIMT, memory, and atomics

- **Block shape:** call `set_block_size(x[, y[, z]])` once at the top level of a compute kernel (defaults: `64`, `8×8`, `4×4×4`). Create tuned variants without re-recording via `kernel.with_block_size({16, 4, 1})`.
- **Builtins:** `dispatch_id()`, `dispatch_size()`, `thread_id()`, `threadgroup_id()`, and `threadgroup_size()` return `BuiltinUInt3` (`.x`, `.y`, `.z`, `.xy()`, `.xyz()`).
- **Private & shared storage:**
  - `Array<T, N>` (compile-time count) and `PrivateArray<T>(count)` (host runtime count) allocate zero-initialized per-lane storage with `read`/`write`/`size()`.
  - `ThreadgroupArray<T, N>` allocates workgroup-shared memory synchronized by `threadgroup_barrier()`.
- **Barrier rules:** `threadgroup_barrier()` works at top level or inside branches/loops proven **workgroup-uniform** (depending only on constants, uniforms, `threadgroup_id`, `dispatch_size`, and resource sizes—not `thread_id` or memory loads). Kernels with nested barriers require full threadgroups (`dispatch % block == 0`) on every axis and cannot use early kernel `return_()`.
- **Atomics:** `BufferReadWrite<int32_t>`, `BufferReadWrite<uint32_t>`, and compute `BufferReadWrite<float>` support `atomic_fetch_add(index, value)`, returning a snapshot of the old value. FP32 buffer atomics work natively on Interpreter and LLVM CPU, and on Vulkan/Metal when the device advertises `ComputeFeatures::atomics.buffer_f32_add` (see [Optional native compute](runtime.md#optional-native-compute)). Shared-memory atomics are not exposed.

## Subgroup primitives

Include `<runes/dsl/subgroup.hpp>` for compute-only native subgroup operations:

- `subgroup_size()` — native subgroup width (device/pipeline property, not active lane count).
- `subgroup_lane_id()` — current lane's index within the subgroup.
- `subgroup_sum(Float)` — floating-point sum across participating lanes in the subgroup (backend-dependent reduction order; returns a snapshot; not a memory barrier).

Check `query_compute_features(device)` (`subgroup.size_query`, `lane_id_query`, `sum_f32`) before compiling—Interpreter and LLVM CPU return `ErrorCode::unsupported`. Like nested barriers, `subgroup_sum` requires provably workgroup-uniform control flow, no early kernel `return_()`, and full threadgroups (`dispatch % block == 0`).

## Low-precision conversions

Runes keeps device arithmetic in FP32 and provides exact IEEE round-to-nearest-even FP16/BF16 conversion helpers for packing compact storage into `uint32_t` words:

```cpp
// Inside a kernel/Callable (<runes/dsl/precision.hpp>):
UInt bits = runes::dsl::fp16_bits(val);   // Float -> low 16 bits of UInt
Float out = runes::dsl::fp16_value(bits); // low 16 bits -> Float (also bf16_bits / bf16_value)

// Standalone constexpr host helpers (<runes/math/precision.hpp>):
std::uint16_t h = runes::precision::encode_f16(val); // also decode_f16, encode_bf16, decode_bf16
```

Conversions use integer bit logic so they are independent of fast-math and host rounding modes: signed zeros, infinities, and representable subnormals are preserved; NaNs canonicalize to quiet NaN (`0x7e00` for FP16, `0x7fc0` for BF16, `0x7fc00000` for FP32).

## Ray queries

Include `<runes/raytracing.hpp>` (or `<runes/raytracing/trace.hpp>` for recording only) to trace rays inside compute kernels over an `AccelRef` parameter or captured `raytracing::Accel`:

```cpp
Kernel1D trace = [](AccelRef scene, BufferWrite<float> dist) {
    Ray ray{float3{0.f, 0.f, 1.f}, float3{0.f, 0.f, -1.f}, 0.f, 100.f};
    const auto hit = scene.trace_closest(ray); // optional 8-bit visibility mask defaults to 0xffu
    if_(hit.hit, [&] { dist.write(dispatch_id().x, hit.t); });
};
```

- `Ray` fields: `origin` (`Float3`), `direction` (`Float3`, need not be normalized), `t_min`, `t_max` (`Float`, `0 <= t_min <= t_max`).
- `Hit` fields: `hit` (`Bool`), `t` (`Float`), `instance_index`, `primitive_index` (`UInt`), `barycentrics` (`Float2`).
- On miss: `hit == false`, `t == ray.t_max`, indices are `0xffffffffu`, and `barycentrics == {0, 0}`.
- Supports static opaque double-sided triangles and cubic uniform B-spline curves (round tubes and oriented ribbons; for curves, `barycentrics` holds `(u, 0)` or `(u, v)` in `[0, 1]`).
- Executes on Vulkan, Metal, and LLVM CPU (with Embree); Interpreter returns `unsupported`. See [Ray tracing](runtime.md#ray-tracing) for building meshes, curves, and TLAS instances.

## Current limits

Not currently in the DSL: `f16`/`f64`/`i64` native scalar types, aggregate comparisons, matrix division, primitive `bool` buffers, dynamic device allocation, writable texture tables, dynamic acceleration structure refit/motion, kernel-level autodiff (use `Runes::Autodiff` on pure Callables), and device function pointers.
