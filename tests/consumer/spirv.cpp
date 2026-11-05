#include <runes/dsl.hpp>
#include <runes/ir/translators/ast_to_ir.hpp>
#include <runes/codegen/spirv.hpp>
#include <iostream>
int main() {
    runes::Kernel1D kernel = [](runes::BufferWrite<float> output) {
        output.write(runes::dispatch_id().x, 3.0f);
    };
    auto lowered = runes::ir::lower_entry(kernel.ast_ptr());
    if (!lowered) return 1;
    auto artifact = runes::codegen::compile_spirv(*lowered->function);
    if (!artifact) {
        std::cerr << artifact.error().describe();
        return 1;
    }
    return artifact->words.empty() || artifact->parameters.size() != 1;
}
