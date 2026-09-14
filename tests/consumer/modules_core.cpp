#include <runes/compute/kernel.hpp>
#include <runes/dsl/callable.hpp>
#include <runes/buffer/access.hpp>
#include <runes/texture/access.hpp>
#include <runes/math/types.hpp>

int main() {
    using namespace runes::dsl;
    Callable<float(float)> identity = [](Float value) { return value; };
    Kernel1D kernel = [identity](BufferWrite<float> output) { output.write(0u, identity(1.f)); };
    return identity.build_error() || kernel.build_error() ? 1 : 0;
}
