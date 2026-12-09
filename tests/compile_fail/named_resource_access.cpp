#include <runes/runtime.hpp>
using namespace runes;
using C = ResourceContract<Resource<"input", BufferRead<float>>, Resource<"output", BufferWrite<float>>>;
void invalid(Buffer<float> &input, Buffer<int> &wrong, ImmutableBuffer<float> &immutable) {
    auto set = bind_resources<C>(bind<"input">(input), bind<"output">(immutable));
}
