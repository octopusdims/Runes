#include <runes/dsl.hpp>
#include <runes/dsl/tile.hpp>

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
        runes::tile::Builder tiles{output.builder(), 1};
        const auto value = runes::def(1.f);
        const auto mask = runes::def(true);
        const auto indices = tiles.arange(0, 1);
        tiles.store(indices, tiles.splat(value.node(), {1}), tiles.splat(mask.node(), {1}), output.parameter());
    };
    using Contract = runes::ResourceContract<runes::Resource<"output", runes::BufferWrite<float>>>;
    auto named = runes::make_kernel<1, Contract>([](runes::Resources<Contract> resources) {
        resources.get<"output">().write(0u, 1.f);
    });
    if (named.build_error() || !runes::ast::validate(named.ast_function())) return 1;
    return identity.build_error() || update.build_error() || kernel.build_error() ||
           !runes::ast::validate(kernel.ast_function());
}
