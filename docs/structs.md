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
and fixed C arrays. Records must be nonempty, standard-layout, trivially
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

This is the data-description foundation. DSL and runtime integration are
tracked separately; registration alone does not yet enable `Buffer<T>` or
`Value<T>` for a registered record.
