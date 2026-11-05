#include <runes/ast/function_builder.hpp>
#include <runes/ir/translators/ast2ir.hpp>

int main() {
    auto source = std::make_shared<runes::ast::Function>();
    runes::ast::FunctionBuilder builder{source};
    auto description = runes::ir::describe_entry(source);
    auto lowered = runes::ir::lower_entry(source);
    return !description || !lowered || !description->function->blocks.empty() ||
           !runes::ir::validate(*lowered->function);
}
