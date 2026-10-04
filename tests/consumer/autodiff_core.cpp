#include <runes/autodiff.hpp>

#include <iostream>
#include <type_traits>

using namespace runes;

static_assert(!std::default_initializable<ad::GradCallable<float(float)>>);
static_assert(std::same_as<decltype(ad::grad(std::declval<const dsl::Callable<dsl::Float(dsl::Float)> &>())),
                           std::expected<ad::GradCallable<float(float)>, Error>>);

int main() {
    const auto transformed = [] {
        dsl::Callable<dsl::Float(dsl::Float)> source = [](dsl::Float x) { return x * x; };
        return ad::grad(source, {.primal_storage = ad::PrimalStorage::recompute_bounded});
    }();
    if (!transformed) { std::cerr << transformed.error().describe() << '\n'; return 1; }
    if (transformed->report().mode != ad::Mode::grad ||
        transformed->report().algorithm_version != ad::algorithm_version ||
        transformed->report().primal_storage != ad::PrimalStorage::recompute_bounded ||
        transformed->report().recomputed_primal_lanes == 0 ||
        transformed->report().generated_nodes == 0 || transformed->dump_ir().empty()) { return 2; }
    // The source Callable is gone; its immutable transformed program remains
    // callable while linking only the installed Autodiff component and Core.
    dsl::Callable<float(float)> use_derivative = [gradient = *transformed](dsl::Float x) {
        return gradient(x).get<0>();
    };
    if (use_derivative.build_error()) { return 3; }
    const auto higher_order = ad::grad(use_derivative);
    if (higher_order || higher_order.error().code != ErrorCode::unsupported) { return 4; }

    dsl::Callable<float()> constant = [] { return dsl::Float{2.f}; };
    const auto no_inputs = ad::grad(constant);
    if (!no_inputs) { return 5; }
    dsl::Callable<void()> use_empty_gradient = [gradient = *no_inputs] { (void)gradient(); };
    if (use_empty_gradient.build_error()) { return 6; }
    return 0;
}
