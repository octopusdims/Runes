#include "../common/ray_test_cases.hpp"
#include <runes/backends/metal.hpp>

int main() {
    return runes::tests::ray::run("Metal", [] { return runes::metal::create_device(); });
}
