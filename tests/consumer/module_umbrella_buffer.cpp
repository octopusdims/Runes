#include <runes/runtime.hpp>

void use_buffer_umbrella(runes::BufferRead<float> input, runes::BufferWrite<float> output,
                         runes::BufferReadWrite<std::uint32_t> counter, runes::Uniform<float> uniform) {
    output.write(0u, input.read(0u));
    output.write(1u, uniform.value());
    (void)counter.atomic_fetch_add(0u, 1u);
    runes::Buffer<float> host_buffer;
    runes::UniformValue<float> host_uniform;
    (void)host_buffer;
    (void)host_uniform;
}
