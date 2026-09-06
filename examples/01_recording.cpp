#include <runes/runes.hpp>

#include <iostream>

using namespace runes;

int main() {
    Kernel1D add = [](BufferRead<float> a,
                      BufferRead<float> b,
                      BufferWrite<float> out) {
        auto i = dispatch_id().x;
        if_(i < out.size(), [&] {
            out.write(i, a.read(i) + b.read(i));
        });
    };

    std::cout << "--- typed IR ---\n" << add.dump_ir();
    auto msl = codegen::generate_msl(add.ir_function());
    if (!msl) {
        std::cerr << msl.error().describe() << '\n';
        return 1;
    }
    std::cout << "--- generated MSL ---\n" << *msl;
}
