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

`Value<T>` exposes immutable named fields. `Var<T>` exposes named state fields
and uses explicit `load()`/`store()` operations. Default initialization honors
the C++ defaults; whole initialization accepts a host `T` or one DSL value per
field. Fixed-array elements can be addressed by a checked host index.

```cpp
runes::Var<example::Particle> state;
const auto saved = state.load();
state.mass.store(saved.mass * 2.0f);
state.weights[1].store(0.5f);
state.store(saved); // restores a complete immutable snapshot
```

If a member name overlaps a handle operation or type alias (`node`, `builder`,
`get`, `load`, `store`, `value_type`), use `field<&T::member>(value)` for the
same immutable value or mutable field view. This spelling also works for any
ordinary registered member and checks the same recording lifetime as dot access.

`Callable<T(T)>`, `Callable<void(T&)>`, `return_` and finite `dispatch` use the
same types. Mutable Callable arguments are explicit `Var<T>&` parameters,
including named fields of other variables. Whole assignment reads all source
fields before writing any target field, including overlapping references.
Copies of Values and moves of Vars record no instructions; fields retain their
recording context and cannot outlive or cross that context.

Anonymous `Struct<T...>` is a `Value<std::tuple<T...>>`; `get<I>()` selects a
field through the shared aggregate mechanism. Ray and Hit are named Values of
the Runtime-free `raytracing::RayData` and `raytracing::HitData` records.
Neither tuples nor ray values have a separate Callable encoding.

Migration from the former local-record API uses `RUNES_STRUCT` in place of
`RUNES_RECORD` and `<runes/struct.hpp>` in place of `<runes/dsl/record.hpp>`.
Use `destination.store(source.load())` for a whole copy from mutable state.
A DSL field list supplies every member; use a host aggregate such as
`Value<T>{T{first}}` to retain C++ defaults for omitted members. RayData and
HitData now live in `runes::raytracing` and require no Runtime dependency.

Source IR retains record types and field operations. Shared legalization
expands values, mutable local state and call signatures before ordinary
optimization or backend generation. Resource descriptors retain their full
type and canonical layout. Layouts and field selections participate in
structural hashes rather than using host pointer identities.

Runtime aggregate resource integration is a separate stage; this checkpoint
does not yet enable aggregate `Buffer<T>`, device uniforms or private arrays.
