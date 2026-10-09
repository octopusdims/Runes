#include <runes/runtime.hpp>

void use_texture_umbrella(runes::TextureRead<runes::float4> input, runes::TextureWrite<runes::float4> output,
                          runes::TextureReadWrite<runes::float4> both, runes::SamplerRef sampler) {
    output.write(runes::uint2{0u, 0u}, input.sample_level(sampler, runes::float2{0.f, 0.f}, 0.f));
    both.write(runes::uint2{0u, 0u}, both.read(runes::uint2{0u, 0u}));
    runes::Texture2D<> host_texture;
    runes::Sampler host_sampler;
    (void)host_texture;
    (void)host_sampler;
}
