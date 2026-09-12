#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Kernel1D kernel = [](TextureRead<float4> texture, SamplerRef sampler) {
        (void)texture.sample_level(sampler, uint2{0, 0}, 0.0f);
    };
}
