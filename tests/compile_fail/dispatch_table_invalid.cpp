#include <runes/dsl.hpp>

struct Invalid { static constexpr int tag = -1; };
runes::DispatchTable<Invalid> invalid;
