#include <runes/runes.hpp>

#include <iostream>

using namespace runes;

int main() {
    Kernel1D add = [](BufferRead<float> a,
                      BufferRead<float> b,
                      BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        if_(all(i < a.size(), i < b.size(), i < out.size()), [&] {
            out.write(i, a.read(i) + b.read(i));
        });
    };

    std::cout << "--- AST ---\n" << add.dump_ast();
    auto lowered = ir::lower_entry(add.ast_ptr());
    if (!lowered) {
        std::cerr << lowered.error().describe() << '\n';
        return 1;
    }
    std::cout << "--- executable IR ---\n" << ir::dump(*lowered->function);
    auto msl = codegen::generate_msl(*lowered->function);
    if (!msl) {
        std::cerr << msl.error().describe() << '\n';
        return 1;
    }
    std::cout << "--- generated MSL ---\n" << *msl;
}
