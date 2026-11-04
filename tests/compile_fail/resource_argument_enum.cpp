#include <runes/backends/interpreter.hpp>
using namespace runes;
enum class Index : std::uint32_t { zero };
int main() {
    auto device = interpreter::create_device();
    auto buffer = device.create_buffer<std::uint32_t>(1);
    Kernel1D kernel = [buffer] { (void)buffer->read(Index::zero); };
}
