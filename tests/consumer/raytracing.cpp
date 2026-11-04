#include <runes/raytracing.hpp>
#include <runes/backends/interpreter.hpp>
int main() {
    auto compute = runes::interpreter::create_device();
    auto extension = runes::raytracing::create_device(compute);
    if (compute.capabilities().ray_tracing || extension || extension.error().code != runes::ErrorCode::unsupported)
        return 1;
    runes::raytracing::Device invalid;
    auto result = invalid.create_accel({});
    return result || result.error().code != runes::ErrorCode::invalid_binding;
}
