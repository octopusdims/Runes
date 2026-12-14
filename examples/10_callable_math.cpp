#include <runes/algorithms.hpp>
#include <runes/autodiff.hpp>
#include <runes/backends/interpreter.hpp>
#include <runes/math.hpp>
#include <iostream>

using namespace runes;
template<class T> T require(std::expected<T, Error> r) {
    if (!r) throw std::runtime_error(r.error().describe());
    return std::move(*r);
}
void require(std::expected<void, Error> r) { if (!r) throw std::runtime_error(r.error().describe()); }
int main() {
    try {
        Callable<float(float3)> energy = [](Float3 v) {
            // Keep acos away from its singular endpoints.
            const auto cosine = lerp(-.99f, .99f, saturate(.5f + .5f * normalize(v).x));
            return pow(length(v), 2.5f) + acos(cosine);
        };
        // Transform the pure function once, outside kernel recording.
        const auto gradient = require(ad::grad(energy));
        auto device = interpreter::create_device();
        const std::array points{float3{1,2,3}, float3{2,-1,1}};
        auto input = require(device.create_buffer<float3>(std::span{points}));
        auto output = device.create_buffer<float3>(points.size());
        auto prepared = require(algorithms::prepare_map(device,
            std::tuple{algorithms::read_view(input)}, std::tuple{algorithms::write_view(output)},
            [gradient](Float3 point) { return std::tuple{gradient(point).get<0>()}; }));
        CommandEncoder commands;
        require(prepared.encode(commands));
        auto readback = require(commands.download(output));
        require(require(device.submit(std::move(commands))).wait());
        for (const auto &v : require(readback.wait())) {
            if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) return 1;
            std::cout << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
        }
    } catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
