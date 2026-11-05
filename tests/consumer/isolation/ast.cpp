#include <runes/ast.hpp>

int main() {
    auto function = std::make_shared<runes::ast::Function>();
    runes::ast::FunctionBuilder builder{function};
    builder.set_callable({runes::type_of<float>()});
    auto value = builder.add_value_parameter(runes::type_of<float>(), false);
    builder.return_values({value});
    return !runes::ast::validate(*function);
}
