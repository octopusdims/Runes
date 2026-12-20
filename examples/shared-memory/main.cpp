// SIMT workgroup cooperation: 64-lane ThreadgroupArray parallel tree reduction
// with threadgroup_barrier(), plus a workgroup-staged atomic histogram.
// Usage: runes-shared-memory [--backend interpreter|cpu|vulkan|metal]

#include "common/example_helpers.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace runes;
using namespace runes::examples;

namespace {
constexpr std::uint32_t kBlockSize = 64u;
constexpr std::uint32_t kCount = 1000u;
constexpr std::uint32_t kGroups = (kCount + kBlockSize - 1u) / kBlockSize;
constexpr std::uint32_t kBins = 4u;
} // namespace

int main(int argc, char **argv) {
    return run_example([&] {
        auto device = create_device_or_skip(parse_backend_arg(argc, argv, default_compute_backend()));

        Kernel1D group_sum = [](BufferRead<float> input, BufferWrite<float> partials) {
            set_block_size(kBlockSize);
            ThreadgroupArray<float, kBlockSize> scratch;
            const auto tid = thread_id().x;
            scratch.write(tid, input.read_or(dispatch_id().x, 0.f));
            threadgroup_barrier();

            Var<std::uint32_t> stride = kBlockSize / 2u;
            while_([&] { return stride > 0u; }, [&] {
                if_(tid < stride, [&] {
                    scratch.write(tid, scratch.read(tid) + scratch.read(tid + stride));
                });
                threadgroup_barrier();
                stride = stride / 2u;
            });

            if_(tid == 0u, [&] { partials.write(threadgroup_id().x, scratch.read(0u)); });
        };

        Kernel1D histogram = [](BufferRead<std::uint32_t> buckets, BufferReadWrite<std::uint32_t> bins) {
            set_block_size(kBlockSize);
            ThreadgroupArray<std::uint32_t, kBlockSize> staged;
            const auto tid = thread_id().x;
            staged.write(tid, buckets.read_or(dispatch_id().x, kBins));
            threadgroup_barrier();

            if_(tid < kBins, [&] {
                Var<std::uint32_t> count = 0u;
                for_(kBlockSize, [&](UInt lane) {
                    if_(staged.read(lane) == tid, [&] { count += 1u; });
                });
                (void)bins.atomic_fetch_add(tid, count);
            });
        };

        std::vector<float> values_host(kCount);
        std::vector<std::uint32_t> buckets_host(kCount);
        float expected_sum = 0.f;
        std::array<std::uint32_t, kBins> expected_bins{};
        for (std::uint32_t i = 0; i < kCount; ++i) {
            values_host[i] = static_cast<float>((i % 13u) + 1u) * 0.25f;
            expected_sum += values_host[i];
            buckets_host[i] = i % kBins;
            ++expected_bins[buckets_host[i]];
        }

        auto values = require(device.create_buffer<float>(std::span{values_host}));
        auto partials = device.create_buffer<float>(kGroups);
        auto buckets = require(device.create_buffer<std::uint32_t>(std::span{buckets_host}));
        auto bins = device.create_buffer<std::uint32_t>(kBins);

        auto sum_shader = require(device.compile(group_sum));
        auto hist_shader = require(device.compile(histogram));

        CommandEncoder commands;
        require(commands.dispatch(sum_shader(values, partials), kGroups * kBlockSize));
        require(commands.dispatch(hist_shader(buckets, bins), kGroups * kBlockSize));
        require(require(device.submit(std::move(commands))).wait());

        float total = 0.f;
        for (float p : require(partials.download())) total += p;
        check_near(total, expected_sum, 1e-2f, "reduction sum");

        const auto host_bins = require(bins.download());
        for (std::uint32_t b = 0; b < kBins; ++b) check(host_bins[b] == expected_bins[b], "histogram bin");
        std::cout << device.name() << ": sum=" << total << " (" << kGroups << " groups), bins=["
                  << host_bins[0] << ", " << host_bins[1] << ", " << host_bins[2] << ", " << host_bins[3] << "]\n";
    });
}
