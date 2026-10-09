#include <runes/compute/kernel.hpp>
#include <runes/dsl/callable.hpp>
#include <runes/dsl/buffer.hpp>
#include <runes/dsl/texture.hpp>
#include <runes/math/types.hpp>

int main() {
    using namespace runes::dsl;
    Callable<float(float)> identity = [](Float value) { return value; };
    Kernel1D kernel = [identity](BufferWrite<float> output) { output.write(0u, identity(1.f)); };
    Callable<Hit(AccelRef, Ray)> closest = [](AccelRef scene, Ray ray) { return scene.trace_closest(ray); };
    Callable<Ray(Ray)> ray_identity = [](Ray ray) { return ray; };
    return identity.build_error() || kernel.build_error() || closest.build_error() || ray_identity.build_error() ? 1
                                                                                                                 : 0;
}
