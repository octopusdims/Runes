#include <runes/backends/interpreter.hpp>

using namespace runes;

int main() {
    Kernel1D kernel = [](BufferRead<float>) {};
    auto device = interpreter::create_device();
    auto pipeline = device.compile(kernel);
    auto wrong = device.create_buffer<std::uint32_t>(1u);
    auto bound = (*pipeline)(wrong);
    (void)bound;
}

