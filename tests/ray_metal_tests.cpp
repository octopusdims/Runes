#include "ray_test_cases.hpp"
#include <runes/metal.hpp>

int main() {
    return runes::tests::ray::run("Metal", [] { return runes::metal::create_device(); });
}
