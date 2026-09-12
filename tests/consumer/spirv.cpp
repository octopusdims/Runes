#include <runes/dsl.hpp>
#include <runes/codegen/spirv.hpp>
#include <iostream>
int main() {
    runes::Kernel1D kernel = [](runes::BufferWrite<float> output) {
        output.write(runes::dispatch_id().x, 3.0f);
    };
    auto artifact = runes::codegen::compile_spirv(kernel.ir_function());
    if (!artifact) {
        std::cerr << artifact.error().describe();
        return 1;
    }
    return artifact->words.empty() || artifact->parameters.size() != 1;
}
