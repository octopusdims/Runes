#include <runes/dsl.hpp>

struct Sample {
    float weight{3.0f};
    std::array<float, 2> values{1.0f, 2.0f};
};
RUNES_STRUCT(Sample, weight, values);

int main() {
    runes::Callable<Sample(Sample)> identity = [](runes::Value<Sample> sample) { return sample; };
    runes::Callable<void(Sample &)> update = [](runes::Var<Sample> &sample) {
        sample.weight.store(sample.values[1].load());
    };
    runes::Kernel1D kernel = [&](runes::BufferWrite<float> output) {
        runes::Var<Sample> sample;
        const auto saved = identity(sample.load());
        update(sample);
        output.write(runes::dispatch_id().x, saved.weight + sample.weight.load());
    };
    return identity.build_error() || update.build_error() || kernel.build_error() ||
           !runes::ast::validate(kernel.ast_function());
}
