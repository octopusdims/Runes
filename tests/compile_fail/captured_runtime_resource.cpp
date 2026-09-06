#include <runes/interpreter.hpp>

using namespace runes;

int main() {
    auto device = interpreter::create_device();
    auto hidden = device.create_buffer<float>(1u);
    Kernel1D invalid = [hidden](BufferWrite<float>) {
        (void)hidden;
    };
    (void)invalid;
}
