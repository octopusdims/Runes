#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Callable<void(float &)> change = [](Float &value) { value += 1.f; };
    Kernel1D kernel = [change] { change(Float{1.f}); };
}
