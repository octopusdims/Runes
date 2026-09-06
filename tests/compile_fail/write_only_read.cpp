#include <runes/dsl.hpp>

using namespace runes;

Kernel1D invalid = [](BufferWrite<float> output) {
    auto value = output.read(dispatch_id().x);
    (void)value;
};

