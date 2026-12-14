// 04_shared_memory_and_reduction.cpp
// Motivated SIMT workgroup cooperation: a 64-lane parallel tree reduction in
// `ThreadgroupArray` synchronized with `threadgroup_barrier()`, paired with a
// multi-workgroup integer histogram using `atomic_fetch_add`.
//
// Usage: runes-shared-memory [--backend interpreter|cpu|vulkan|metal]

#include "common/example_helpers.hpp"

#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace runes;
using namespace runes::examples;

namespace {
constexpr std::uint32_t kBlockSize = 64u;
constexpr std::uint32_t kCount = 300u; // Deliberately not a multiple of 64.
constexpr std::uint32_t kGroups = (kCount + kBlockSize - 1u) / kBlockSize;
constexpr std::uint32_t kNumBins = 4u;
} // namespace

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        auto device = create_device_or_skip(backend);

        // Pass 1: Parallel tree reduction per 64-lane threadgroup.
        // Every active lane loads one element (0 outside the array), then
        // halves the active stride in threadgroup memory across 6 barrier steps.
        Kernel1D group_sum = [](BufferRead<float> input, BufferWrite<float> partials) {
            set_block_size(kBlockSize);
            ThreadgroupArray<float, kBlockSize> scratch;
            const auto gid = dispatch_id().x;
            const auto tid = thread_id().x;
            scratch.write(tid, input.read_or(gid, 0.f));
            threadgroup_barrier();

            Var<std::uint32_t> stride = kBlockSize / 2u;
            while_([&] { return stride > 0u; }, [&] {
                if_(tid < stride, [&] {
                    scratch.write(tid, scratch.read(tid) + scratch.read(tid + stride));
                });
                threadgroup_barrier();
                stride = stride / 2u;
            });

            if_(tid == 0u, [&] {
                partials.write(threadgroup_id().x, scratch.read(0u));
            });
        };

        // Pass 2: Workgroup-local histogram merged into global bins via one atomic
        // per bin per group (no shared-memory atomics required).
        Kernel1D histogram = [](BufferRead<std::uint32_t> buckets, BufferReadWrite<std::uint32_t> global_bins) {
            set_block_size(kBlockSize);
            ThreadgroupArray<std::uint32_t, kBlockSize> staged;
            const auto tid = thread_id().x;
            const auto gid = dispatch_id().x;

            // Sentinel `kNumBins` marks inactive tail lanes outside the input array.
            staged.write(tid, buckets.read_or(gid, kNumBins));
            threadgroup_barrier();

            if_(tid < kNumBins, [&] {
                Var<std::uint32_t> local_count = 0u;
                for_(kBlockSize, [&](UInt lane) {
                    if_(staged.read(lane) == tid, [&] {
                        local_count += 1u;
                    });
                });
                (void)global_bins.atomic_fetch_add(tid, local_count);
            });
        };

        auto sum_shader = require(device.compile(group_sum));
        auto hist_shader = require(device.compile(histogram));

        std::vector<float> values_host(kCount);
        std::vector<std::uint32_t> buckets_host(kCount);
        std::array<std::uint32_t, kNumBins> expected_bins{};
        float expected_sum = 0.f;
        for (std::uint32_t i = 0; i < kCount; ++i) {
            values_host[i] = static_cast<float>((i % 13u) + 1u) * 0.25f;
            expected_sum += values_host[i];
            const auto bin = (i * 3u + 1u) % kNumBins;
            buckets_host[i] = bin;
            ++expected_bins[bin];
        }

        auto values = require(device.create_buffer<float>(std::span{values_host}));
        auto partials = device.create_buffer<float>(kGroups);
        auto buckets = require(device.create_buffer<std::uint32_t>(std::span{buckets_host}));
        auto global_bins = device.create_buffer<std::uint32_t>(kNumBins);

        CommandEncoder commands;
        require(commands.dispatch(sum_shader(values, partials), kGroups * kBlockSize));
        require(commands.dispatch(hist_shader(buckets, global_bins), kGroups * kBlockSize));
        require(require(device.submit(std::move(commands))).wait());

        const auto host_partials = require(partials.download());
        float total = 0.f;
        for (float p : host_partials) {
            total += p;
        }
        check_near(total, expected_sum, 1e-3f, "tree reduction sum");

        const auto host_bins = require(global_bins.download());
        check(host_bins.size() == kNumBins, "unexpected bin count");
        for (std::uint32_t b = 0; b < kNumBins; ++b) {
            check(host_bins[b] == expected_bins[b], "histogram bin mismatch");
        }

        std::cout << device.name() << ": sum=" << total << " (" << kGroups
                  << " groups), histogram=[" << host_bins[0] << ", " << host_bins[1]
                  << ", " << host_bins[2] << ", " << host_bins[3] << "]\n";
    });
}
