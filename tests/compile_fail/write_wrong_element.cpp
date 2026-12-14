#include <runes/dsl.hpp>

void write_uint(runes::BufferWrite<float> output, runes::UInt value) {
    output.write(0u, value);
}
