#include <runes/dsl.hpp>
using namespace runes;
int main() {
    Callable invalid = [](Float &value) -> Float & { return value; };
}
