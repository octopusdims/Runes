#include <runes/dsl.hpp>

using namespace runes;

Kernel1D invalid = [](BufferWrite<std::uint32_t> output) {
    Bool predicate = true;
    auto value = predicate + false;
    output.write(def(0u), cast<std::uint32_t>(value));
};
