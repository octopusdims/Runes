# Dispatching a family of implementations

Use `DispatchTable` when several operations share a finite set of implementation
types. Each type supplies a static constant named `tag`. Tags can be integers
or enums and must be unique after conversion to `uint32_t`. The compiler rejects
negative, oversized and duplicate tags, even on implementations later filtered
out. Table order determines the recorded branch order.

```cpp
#include <runes/dsl.hpp>
using namespace runes;

struct Linear {
    static constexpr unsigned tag = 1;
    static Float apply(Float x) { return x * 2.f; }
    static Float slope(Float) { return Float{2.f}; }
};
struct Threshold {
    static constexpr unsigned tag = 4;
    static Float apply(Float x) { return select(x > 0.f, 1.f, 0.f); }
};
using Filters = DispatchTable<Linear, Threshold>;

template <class F> concept HasSlope = requires(Float x) {
    { F::slope(x) } -> std::same_as<Float>;
};

Kernel1D run = [](BufferRead<float> input, BufferWrite<float2> output, UInt kind) {
    const auto i = dispatch_id().x;
    const auto x = input.read(i);
    const auto y = Filters::dispatch(
        kind, [&] { return x; }, [&]<class F> { return F::apply(x); });
    const auto slope = Filters::dispatch(
        kind, [] { return Float{0.f}; }, [&]<HasSlope F> { return F::slope(x); });
    output.write(i, make_float2(y, slope));
};
```

Dispatch one lane per input element and allocate one output per lane. For a
threshold filter the second dispatch uses the zero fallback. If the selector
is unknown the first dispatch also falls back, returning the unmodified input.

A constraint on the generic lambda filters the operation at compile time.
An optional `DispatchCandidates` argument after the selector restricts recording
to the implementation tags selected by the application. An explicitly empty
span selects none. The default constructor allows every tag. For example,
inside a recording function with a host-provided `candidates` registry, use
`Filters::dispatch(kind, candidates, fallback, match)`.

Every admitted callback and the required fallback records once on the host.
Exactly one branch runs per device invocation. Every callback admitted by the
C++ constraint must return the same `Value<T>` as the fallback, or all must
return `void`. The registry never bypasses that type check. A table with no
eligible implementation executes the fallback.

The table creates ordinary [dispatch cases](dsl.md#types-and-expressions).
It keeps their candidate metadata and preserves the [call policy](dsl.md#call-policy)
of any `Callable` invoked in a body. Ordinary C++ helpers execute while recording.
Keep reusable, resource-independent Callables outside frequently recorded
kernels. Pass device values as arguments to each Callable.
