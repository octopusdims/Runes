#include <runes/ir.hpp>
#ifdef RUNES_CONSUMER_MSL
#include <runes/codegen/msl.hpp>
#else
#include <runes/codegen/spirv.hpp>
#endif
int main() {
    runes::ir::Function function;
    function.blocks.push_back({.id = 0});
#ifdef RUNES_CONSUMER_MSL
    auto result = runes::codegen::compile_msl(function);
    return !result || result->source.empty();
#else
    auto result = runes::codegen::compile_spirv(function);
    return !result || result->words.empty();
#endif
}
