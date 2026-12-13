# Registered data structures

`<runes/struct.hpp>` describes plain C++ data without including the DSL or
Runtime. Declare records in their owning namespace and register them at global
scope, in a header shared by their producers and consumers:

```cpp
#include <runes/struct.hpp>

namespace example {
struct Particle {
    runes::float3 position{};
    float mass{1.0f};
    bool active{true};
    std::array<float, 3> weights{};
};
}
RUNES_STRUCT(example::Particle, position, mass, active, weights);
```

Registration retains member names, member pointers, order and host defaults.
Supported members are Runes primitives, registered structures, `std::array`,
fixed C arrays and data tuples. Registered records must be nonempty, standard-layout, trivially
copyable data. Pointers, references, resource handles, unions and zero-length
arrays are not device data. MSVC consumers use `/Zc:preprocessor`.

`data_layout<T>()` exposes the immutable canonical layout. Each member begins
at its type's alignment; the record stride is rounded up to the greatest
member alignment. Arrays repeat the complete element stride. Three-component
vectors have four-component storage. Matrices retain Runes' column storage and
16-byte host alignment. Boolean fields use 32-bit zero or one, including bool
vectors and arrays nested inside a record. Standalone primitive resources keep
their existing layout, including byte-sized bool uniforms.

The host layout may differ from the device layout. Conversion visits registered
members and initializes device padding to zero; semantic words exclude padding.
The layout never depends on `offsetof`, RTTI, a device, or uninitialized host
bytes. Registration generates reusable named member views, so the DSL can use
the same field list without renderer-specific adapters.

`Value<T>` exposes immutable named fields. `Var<T>` exposes named state fields,
assignment and expression reads; explicit `load()`/`store()` remain available.
Primitive fields also support compound updates such as `state.mass *= 2.0f`.
Default initialization honors
the C++ defaults; whole initialization accepts a host `T` or a leading sequence
of DSL values in registration order. Omitted record members retain their C++
defaults, including nested records and fixed arrays. Fixed-array elements can
be addressed by a checked host index.

```cpp
runes::Var<example::Particle> state;
const runes::Value<example::Particle> placed{runes::Float3{runes::float3{1, 2, 3}}};
// placed.mass == 1, placed.active == true, and placed.weights are zero.
const runes::Value saved{state};
state.mass *= 2.0f;
state.weights[1] = 0.5f;
state = saved; // restores a complete immutable snapshot
```

If a member name overlaps a handle operation or type alias (`node`, `builder`,
`get`, `load`, `store`, `value_type`), use `field<&T::member>(value)` for the
same immutable value or mutable field view. This spelling also works for any
ordinary registered member and checks the same recording lifetime as dot access.

`Callable<T(T)>`, `Callable<void(T&)>`, `return_` and finite `dispatch` use the
same types. Mutable Callable arguments are explicit `Var<T>&` parameters,
including named fields of other variables. Whole assignment reads all source
fields before writing any target field, including overlapping references.
Copying Values and move-constructing Vars record no instructions. Var assignment,
including move assignment, writes the device value and keeps both positions;
ordinary shader algorithms do not need `std::move(Var)`. Fields retain their
recording context and cannot outlive or cross that context.

Anonymous `Struct<T...>` is a `Value<std::tuple<T...>>`; `get<I>()` selects a
field through the shared aggregate mechanism. Ray and Hit are named Values of
the Runtime-free `raytracing::RayData` and `raytracing::HitData` records.
Neither tuples nor ray values have a separate Callable encoding.

Migration from the former local-record API uses `RUNES_STRUCT` in place of
`RUNES_RECORD` and `<runes/struct.hpp>` in place of `<runes/dsl/record.hpp>`.
Use `destination = source` for a whole copy from mutable state.
A DSL field list may omit trailing record members; `Value<T>{first}` and
`Var<T>{first}` retain their C++ defaults. RayData and
HitData now live in `runes::raytracing` and require no Runtime dependency.

Source IR retains record types and field operations. Shared legalization
expands values, mutable local state and call signatures before ordinary
optimization or backend generation. Resource descriptors retain their full
type and canonical layout. Layouts and field selections participate in
structural hashes rather than using host pointer identities.

`Buffer<T>`, `ImmutableBuffer<T>`, `Uniform<T>` and `PrivateArray<T>` accept
registered records and fixed arrays. Use `std::array` for a Runtime resource's
root array type; fixed C arrays remain supported as record members. Empty tuples
are valid call values but are rejected in resource layouts, including nested
fields, so an empty projection cannot erase a storage bounds check.
Runtime uploads and downloads convert between host members and
the canonical device layout. Immutable facts contain semantic components only;
`ImmutableBufferPolicy::opaque` keeps contents out of specialization and cache
identity. Complete types and layouts still participate in binding validation
and structural cache identity.

```cpp
auto particles = device.create_buffer<example::Particle>(count);
auto settings = device.create_uniform(example::Particle{});
Kernel1D step = [particles, settings] {
    const auto i = dispatch_id().x;
    auto particle = particles->at(i);
    particle.mass.store(particle.mass.load() + settings->ref().mass.load());
    const auto saved = particle.load();
    PrivateArray<example::Particle> scratch{2};
    scratch[i % 2u].store(saved);
    particle.store(scratch[i % 2u].load());
};
```

Explicit resource arguments use `BufferRead<T>`, `BufferWrite<T>` or
`BufferReadWrite<T>` with `records[i].field.load()` / `.store(value)`;
`Uniform<T>::ref()` provides a read-only field view. A field write touches only
that field and does not acquire read access. Copying a storage view copies its
location; `load()` produces an immutable snapshot. Storage views retain their
recording context and cannot be reused after recording ends. Private arrays
are zero-initialized device storage; use `store(T{})` when host member defaults
are desired.
Buffer and private-array writes accept matching `Value<T>` or `Var<T>` records;
writing a variable snapshots its fields before subsequent mutations.

Storage array fields use checked host indices, just like `Value<T>` and `Var<T>`
array fields. The record index (`records[index]` or `scratch[index]`) may be a
device `UInt`. Member-pointer access also resolves storage field names such as
`field<&T::load>(records[index])`. Mutable references to Callables remain local
`Var<T>&` references; load a record into local state and store its result when a
call needs to update a resource.

Declare content immutability once, at publication:

```cpp
auto materials = device.create_immutable_buffer<Material>(host_materials);
auto large_table = device.create_immutable_buffer<Record>(host_records,
    ImmutableBufferPolicy::opaque);
```

These creation calls return `std::expected`; handle upload errors before using
the resources. A read-only shader argument (`BufferRead<T>`) is an access mode
and does not promise that the allocation will remain unchanged. A published
immutable buffer cannot be updated. `opaque` changes specialization policy, not
ownership or read access. Local resource declarations can use `auto`; resource
holders can spell `ImmutableBuffer<T>` where the lifetime/update contract matters.

Shared preparation associates each semantic field with its source row and type.
It retains the existing fact-byte, integer-domain and code-growth budgets;
exceeding a budget keeps runtime reads and the generic/default branch. Matrix
fields retain runtime evaluation under the existing conservative matrix fact
policy. `CompileOptions` controls `immutable_fact_bytes`,
`max_specializations_per_region`, `max_added_nodes`, `max_added_statements` and
`max_growth_percent`; setting `optimize_ir` to false disables shared
specialization. Strict floating-point exposure rules and anchored effects remain
in force. Full record types, field offsets and policy participate in cache
identity. Equal semantic contents can reuse cached code across separate immutable
allocations; changed contents invalidate specialization, and dispatch validates
any specialized binding. Host and device padding never contribute content facts.

Interpreter, CPU and Vulkan execute the same canonical storage layout. Metal
source generation is checked separately; native Metal execution has not yet
been verified for these aggregate contracts.
