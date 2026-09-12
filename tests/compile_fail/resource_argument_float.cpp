#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Kernel1D kernel = [](BufferRead<std::uint32_t> buffer) { (void)buffer.read(0.5f); };
}
