#include <runes/dsl.hpp>

void read_output(runes::BufferWrite<float> output) {
    (void)output.read_or(0u, 1.f);
}
