#include <runes/dsl.hpp>

int main() {
    runes::Kernel1D kernel = [](runes::BufferWrite<float> output) {
        output.write(runes::dispatch_id().x, 3.0f);
    };
    return kernel.build_error().has_value() || !runes::ir::validate(kernel.ir_function());
}
