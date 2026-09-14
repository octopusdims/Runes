#include <runes/math/types.hpp>
#include <runes/buffer/access.hpp>
#include <runes/buffer/buffer.hpp>
#include <runes/buffer/uniform.hpp>
#include <runes/texture/access.hpp>
#include <runes/texture/texture.hpp>
#include <runes/texture/sampler.hpp>
#include <runes/presentation/surface.hpp>
#include <runes/presentation/swapchain.hpp>
#include <runes/dsl/callable.hpp>
#include <runes/compute/kernel.hpp>
#include <runes/compute/pipeline.hpp>
#include <runes/interpreter.hpp>

int main() {
    using namespace runes;
    using namespace runes::dsl;
    Callable<float(float)> twice = [](Float x) { return x * 2.f; };
    Kernel1D kernel = [twice](BufferWrite<float> output) { output.write(0u, twice(3.f)); };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<float>(1u);
    auto pipeline = device.compile(kernel);
    if (!pipeline) return 1;
    CommandEncoder commands;
    if (!commands.dispatch((*pipeline)(output), 1u, 1u)) return 2;
    auto submitted = device.submit(std::move(commands));
    if (!submitted || !submitted->wait()) return 3;
    auto values = output.download();
    return values && (*values)[0] == 6.f ? 0 : 4;
}
