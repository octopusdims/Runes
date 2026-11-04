#include <runes/backends/vulkan.hpp>
#include "../common/ray_test_cases.hpp"
#include <cstdlib>

int main() {
    return runes::tests::ray::run("Vulkan", [] {
        return runes::vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr});
    });
}
