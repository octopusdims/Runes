#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Callable<float(const float &)> invalid = [](const Float &value) { return value + 1.f; };
}
