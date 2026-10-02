#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Callable<void(float &)> change = [](Var<float> &value) { value.store(value.load() + (1.f)); };
    Kernel1D kernel = [change] { change(Float{1.f}); };
}
