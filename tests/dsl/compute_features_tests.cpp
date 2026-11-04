#include <runes/runtime/compute_features.hpp>
#include "../common/backend_device.hpp"

#include <array>
#include <future>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
auto states(const ComputeFeatures &f) {
    const auto &s = f.subgroup;
    const auto &p = f.precision;
    return std::array{s.basic,
                      s.vote,
                      s.ballot,
                      s.shuffle,
                      s.shuffle_relative,
                      s.arithmetic,
                      s.clustered,
                      s.quad,
                      s.size_control,
                      s.full_subgroups,
                      s.extended_types,
                      p.storage_buffer_16bit,
                      p.uniform_buffer_16bit,
                      p.storage_buffer_8bit,
                      p.uniform_buffer_8bit,
                      p.float16_arithmetic,
                      p.int16_arithmetic,
                      p.int8_arithmetic,
                      p.bfloat16_type,
                      p.bfloat16_dot_product,
                      p.bfloat16_matrix,
                      f.cooperative_matrix.multiply_add};
}
ComputeFeatures inspect(const Device &device) {
    // The first default-device query can race across callers; discovery must
    // publish one complete snapshot, never a partially filled matrix list.
    std::array<std::future<std::expected<ComputeFeatures, Error>>, 4> queries;
    for (auto &query : queries) query = std::async(std::launch::async, [&] { return query_compute_features(device); });
    for (auto &query : queries) {
        const auto result = query.get();
        if (!result) throw std::runtime_error(result.error().describe());
        check(result->device_id == device.id(), "concurrent query has the wrong device identity");
    }
    auto value = query_compute_features(device);
    if (!value) throw std::runtime_error(value.error().describe());
    check(value->device_id == device.id(), "feature snapshot has the wrong device identity");
    for (const auto &f : states(*value)) {
        check(!f.supported || f.known, "unknown feature was reported as supported");
        check(!f.enabled || f.supported, "unsupported feature was enabled");
        check(!f.lowered, "discovery-only extension claimed a native lowering");
    }
    for (const auto &f : std::array{value->subgroup.size_query, value->subgroup.lane_id_query, value->subgroup.sum_f32,
                                    value->atomics.buffer_f32_add}) {
        check(!f.supported || f.known, "unknown operation was reported as supported");
        check(!f.enabled || f.supported, "unsupported operation was enabled");
        check(f.lowered == f.enabled, "named operation lowering does not match enabled support");
    }
    const auto again = query_compute_features(device);
    check(again && again->device_id == device.id(), "repeated query failed");
    check(again->cooperative_matrix.modes.size() == value->cooperative_matrix.modes.size(), "query mode list changed");
    for (const auto &mode : value->cooperative_matrix.modes)
        check(mode.m && mode.n && mode.k, "driver matrix mode has an empty dimension");
    return std::move(*value);
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto invalid = query_compute_features(Device{});
        check(!invalid && invalid.error().code == ErrorCode::invalid_binding,
              "invalid device query did not return invalid_binding");
        const std::string_view backend = argc > 1 ? argv[1] : "";
        auto device = tests::create_device(backend);
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        if (backend.empty() || backend == "--interpreter" || backend == "--cpu") {
            const auto unsupported = query_compute_features(*device);
            check(!unsupported && unsupported.error().code == ErrorCode::unsupported,
                  "backend without optional extension did not return unsupported");
            return 0;
        }
        const auto original = inspect(*device);
#ifdef RUNES_TEST_VULKAN
        if (backend == "--vulkan") {
            check(original.subgroup.default_size && original.subgroup.min_size && original.subgroup.max_size,
                  "Vulkan subgroup limits missing");
            check(!original.precision.float16_arithmetic.enabled && !original.precision.storage_buffer_16bit.enabled &&
                      !original.precision.int8_arithmetic.enabled &&
                      !original.cooperative_matrix.multiply_add.enabled && !original.atomics.buffer_f32_add.enabled,
                  "default Vulkan device silently enabled optional features");
            vulkan::DeviceOptions options{.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr,
                                          .enable_optional_compute_features = true};
            if (const auto *value = std::getenv("RUNES_VULKAN_DEVICE")) {
                std::uint32_t index{};
                const std::string_view text{value};
                const auto parsed = std::from_chars(text.data(), text.data() + text.size(), index);
                check(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(), "bad device index");
                options.device_index = index;
            }
            auto opted = vulkan::create_device(options);
            if (!opted) throw std::runtime_error(opted.error().describe());
            const auto enabled = inspect(*opted);
            const auto a = states(original), b = states(enabled);
            for (std::size_t i = 0; i < a.size(); ++i)
                check(a[i].known == b[i].known && a[i].supported == b[i].supported,
                      "opt-in changed reported hardware support");
            check(enabled.precision.float16_arithmetic.enabled == enabled.precision.float16_arithmetic.supported &&
                      enabled.precision.storage_buffer_16bit.enabled ==
                          enabled.precision.storage_buffer_16bit.supported &&
                      enabled.cooperative_matrix.multiply_add.enabled ==
                          (enabled.cooperative_matrix.multiply_add.supported &&
                           enabled.cooperative_matrix.vulkan_memory_model.enabled),
                  "requested supported optional feature was not enabled");
            check(original.atomics.buffer_f32_add.known == enabled.atomics.buffer_f32_add.known &&
                      original.atomics.buffer_f32_add.supported == enabled.atomics.buffer_f32_add.supported &&
                      enabled.atomics.buffer_f32_add.enabled == enabled.atomics.buffer_f32_add.supported,
                  "FP32 atomic-add opt-in changed discovery or failed to enable supported operation");
            std::cout << device->name() << ": subgroup=" << original.subgroup.default_size
                      << ", matrix modes=" << original.cooperative_matrix.modes.size()
                      << ", buffer FP32 atomic add=" << enabled.atomics.buffer_f32_add.enabled << '\n';
        }
#endif
#ifdef RUNES_TEST_METAL
        if (backend == "--metal") {
            check(original.subgroup.size_is_pipeline_specific && !original.subgroup.default_size,
                  "Metal query invented a device-wide SIMD width");
            check(!original.cooperative_matrix.modes_enumerated && original.cooperative_matrix.modes.empty(),
                  "Metal query invented enumerated matrix modes");
        }
#endif
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
