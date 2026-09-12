#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Kernel1D kernel = [](TextureRead<float4> texture) { (void)texture.read(int2{0, 0}); };
}
