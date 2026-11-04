#include <runes/runtime/cooperative_matmul.hpp>
#include <runes/runtime/detail/cooperative_matmul.hpp>
#include <runes/runtime/compute_features.hpp>
#include <runes/math/precision.hpp>
#include "../common/backend_device.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
template <class T> T take(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void take(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
std::vector<float> values(std::size_t count, unsigned salt) {
    std::vector<float> result(count);
    for (std::size_t i = 0; i < count; ++i) result[i] = float(int((i * 7 + salt) % 17) - 8) * .125f;
    return result;
}
std::vector<std::uint32_t> pack(const std::vector<float> &input) {
    std::vector<std::uint32_t> result((input.size() + 1) / 2);
    for (std::size_t i = 0; i < input.size(); ++i)
        result[i / 2] |= std::uint32_t(precision::encode_f16(input[i])) << ((i % 2) * 16);
    return result;
}
void compare(const std::vector<float> &actual, const std::vector<float> &a, const std::vector<float> &b,
             CooperativeMatmulDesc d) {
    for (unsigned row = 0; row < d.m; ++row)
        for (unsigned col = 0; col < d.n; ++col) {
            double expected = 0;
            for (unsigned k = 0; k < d.k; ++k) expected += double(a[row * d.k + k]) * b[k * d.n + col];
            if (!std::isfinite(actual[row * d.n + col]) ||
                std::abs(actual[row * d.n + col] - expected) > 1e-5 + 1e-5 * std::abs(expected))
                throw std::runtime_error("native FP16/FP32 matrix disagrees with independent double-precision oracle");
        }
}
void execute(Device &device, CooperativeMatmulDesc d, bool aliased_inputs) {
    const auto host_a = values(std::size_t(d.m) * d.k, 3);
    const auto host_b = aliased_inputs ? host_a : values(std::size_t(d.k) * d.n, 9);
    const auto words_a = pack(host_a), words_b = pack(host_b);
    auto output = device.create_buffer<float>(std::size_t(d.m) * d.n);
    auto copied = device.create_buffer<float>(output.size());
    auto stream = take(device.create_stream());
    auto second = take(device.create_stream());
    CommandEncoder encoder;
    std::weak_ptr<detail::BufferState> retained_input;
    {
        auto pipeline = take(prepare_cooperative_matmul(device, d));
        const auto selected = pipeline.selection();
        check(selected.dispatch_count == 1 && selected.staging_allocations == 0 && selected.staging_bytes == 0,
              "native matrix pipeline reports unexpected staging/dispatch work");
        check(selected.tile_m && selected.tile_n && selected.tile_k && selected.subgroup_size,
              "native matrix selection is incomplete");
        check(d.m % selected.tile_m == 0 && d.n % selected.tile_n == 0 && d.k % selected.tile_k == 0,
              "selected matrix tile does not divide workload");
        check(pipeline.generated_source().find("simdgroup_multiply_accumulate") != std::string::npos ||
                  pipeline.generated_source().find("matmul2d<desc, execution_simdgroup>") != std::string::npos ||
                  pipeline.generated_source().find("OpCooperativeMatrixMulAddKHR") != std::string::npos,
              "native path lacks an actual native matrix operation");
        auto a = device.create_buffer<std::uint32_t>(words_a.size());
        auto b = aliased_inputs ? a : device.create_buffer<std::uint32_t>(words_b.size());
        retained_input = a.state();
        take(encoder.upload(a, std::span<const std::uint32_t>{words_a}));
        if (!aliased_inputs) take(encoder.upload(b, std::span<const std::uint32_t>{words_b}));
        take(pipeline.encode(encoder, a, b, output));
        check(encoder.dependency_count() == (aliased_inputs ? 1u : 2u),
              "native command did not declare exact upload/read dependencies");
        // All three rejection paths precede recording and must leave existing
        // commands valid. Public Buffer types cannot alias across u32/f32;
        // verify the extension's lower-level buffer guard rejects it as well.
        check(!detail::validate_cooperative_matmul_buffers(d, device.id(), a.state(), b.state(), a.state()),
              "output/input alias accepted");
        CommandEncoder rejected;
        check(!pipeline.encode(rejected, a, b, device.create_buffer<float>(1)), "short output accepted");
        auto host_device = interpreter::create_device();
        auto foreign = host_device.create_buffer<std::uint32_t>(words_a.size());
        check(!pipeline.encode(rejected, foreign, b, output), "foreign device input accepted");
        check(rejected.empty(), "failed native encoding appended a command");
        std::cout << "tile=" << selected.tile_m << 'x' << selected.tile_n << 'x' << selected.tile_k
                  << " subgroup=" << selected.subgroup_size << " shape=" << d.m << 'x' << d.n << 'x' << d.k << '\n';
    }
    check(!retained_input.expired(), "recorded command did not retain input storage");
    // Pipeline and input public handles are already gone. Copy on another
    // stream explicitly waits for the native write through the normal Event.
    auto submitted = take(stream.submit(std::move(encoder)));
    take(second.wait(submitted.event()));
    CommandEncoder downstream;
    take(downstream.copy(output, copied, output.size()));
    take(take(second.submit(std::move(downstream))).wait());
    compare(take(copied.download()), host_a, host_b, d);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "";
        auto created = tests::create_device(backend);
        if (!created) {
            std::cerr << created.error().describe() << '\n';
            return created.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*created);
        check(!prepare_cooperative_matmul(Device{}, {16, 16, 16}), "invalid device accepted");
        check(!prepare_cooperative_matmul(device, {0, 16, 16}), "empty native matrix accepted");
#ifdef RUNES_TEST_VULKAN
        if (backend == "--vulkan") {
            auto disabled = prepare_cooperative_matmul(device, {16, 16, 16});
            check(!disabled && disabled.error().code == ErrorCode::unsupported,
                  "native matrix used features not enabled on the default device");
            vulkan::DeviceOptions options{.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr,
                                          .enable_optional_compute_features = true};
            if (const auto *requested = std::getenv("RUNES_VULKAN_DEVICE")) {
                const std::string_view value{requested};
                std::uint32_t index{};
                const auto p = std::from_chars(value.data(), value.data() + value.size(), index);
                check(p.ec == std::errc{} && p.ptr == value.data() + value.size(), "bad device index");
                options.device_index = index;
            }
            device = take(vulkan::create_device(options));
        }
#endif
        auto capabilities = query_compute_features(device);
        if (!capabilities || !capabilities->cooperative_matrix.multiply_add.enabled) {
            auto absent = prepare_cooperative_matmul(device, {16, 16, 16});
            check(!absent && absent.error().code == ErrorCode::unsupported, "unsupported matrix backend accepted");
            return 0;
        }
        auto tail = prepare_cooperative_matmul(device, {17, 16, 16});
        check(!tail && tail.error().code == ErrorCode::unsupported, "matrix tail accepted without explicit staging");
        execute(device, {16, 16, 32}, false);
        execute(device, {32, 48, 64}, false);
        execute(device, {16, 16, 16}, true);
        if (backend == "--metal") {
            const auto chosen = take(prepare_cooperative_matmul(device, {16, 16, 32})).selection();
            check((chosen.backend == CooperativeMatmulBackend::metal_tensor) ==
                      capabilities->cooperative_matrix.tensor_multiply_add.enabled,
                  "Metal tensor capability does not match actual selected implementation");
            check(take(prepare_cooperative_matmul(device, {8, 24, 8})).selection().backend ==
                      CooperativeMatmulBackend::metal_simdgroup,
                  "legacy Metal matrix fallback was lost");
            execute(device, {8, 24, 8}, false);
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
