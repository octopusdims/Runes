#include <runes/dsl.hpp>
using namespace runes;
void invalid() {
    Callable invalid = [](Var<float> &value) -> Var<float> & { return value; };
}
