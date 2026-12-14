#include <runes/dsl.hpp>

enum class Kind { First = 1 };
struct A { static constexpr auto tag = Kind::First; };
struct B { static constexpr unsigned tag = 1u; };
runes::DispatchTable<A, B> invalid;
