#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Kernel1D kernel = [] {
        Array<std::uint32_t, 1> values;
        values.write(true, 1u);
    };
}
