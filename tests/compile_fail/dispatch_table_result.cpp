#include <runes/dsl.hpp>

struct A { static constexpr unsigned tag = 1u; };
void invalid(runes::UInt tag) {
    (void)runes::DispatchTable<A>::dispatch(tag, [] { return runes::UInt{0u}; },
                                          []<class> { return runes::Float{0.f}; });
}
