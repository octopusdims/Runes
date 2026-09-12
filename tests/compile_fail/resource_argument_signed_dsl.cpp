#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> buffer) {
        Int index = 0;
        (void)buffer.atomic_fetch_add(index, 1u);
    };
}
