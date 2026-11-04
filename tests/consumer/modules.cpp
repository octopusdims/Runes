#include <runes/math/types.hpp>
#include <runes/dsl/buffer.hpp>
#include <runes/runtime/buffer.hpp>
#include <runes/runtime/uniform.hpp>
#include <runes/dsl/texture.hpp>
#include <runes/runtime/texture.hpp>
#include <runes/runtime/sampler.hpp>
#include <runes/runtime/surface.hpp>
#include <runes/runtime/swapchain.hpp>
#include <runes/dsl/callable.hpp>
#include <runes/dsl/kernel.hpp>
#include <runes/runtime/pipeline.hpp>
#include <runes/backends/interpreter.hpp>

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
