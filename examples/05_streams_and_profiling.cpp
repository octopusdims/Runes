// 05_streams_and_profiling.cpp
// Multi-stream orchestration, Event synchronization, `UnboundShader` +
// `BindingTable` rebinding across resource banks, named profiling intervals,
// `Submission::profile()`, and asynchronous readback.
//
// Usage: runes-streams-profiling [--backend interpreter|cpu|vulkan|metal]

#include "common/example_helpers.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        auto device = create_device_or_skip(backend);

        auto producer_stream = require(device.create_stream());
        auto consumer_stream = require(device.create_stream());

        const std::array<std::uint32_t, 8> bank_a_init{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
        const std::array<std::uint32_t, 8> bank_b_init{10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u};
        auto bank_a_in = require(device.create_buffer<std::uint32_t>(std::span{bank_a_init}));
        auto bank_b_in = require(device.create_buffer<std::uint32_t>(std::span{bank_b_init}));
        auto bank_a_mid = device.create_buffer<std::uint32_t>(bank_a_init.size());
        auto bank_b_mid = device.create_buffer<std::uint32_t>(bank_b_init.size());
        auto combined = device.create_buffer<std::uint32_t>(bank_a_init.size());

        // Record a kernel capturing bank A, then detach it with `UnboundShader`
        // so the same compiled pipeline can be rebound to bank B without recompiling.
        Kernel1D scale_bank = [bank_a_in, bank_a_mid](UInt factor) {
            set_block_size(64);
            const auto i = dispatch_id().x;
            if_(i < bank_a_mid->size(), [&] {
                bank_a_mid->write(i, bank_a_in->read(i) * factor);
            });
        };

        // Disable immutable-fact specialization when detaching captures for rebinding.
        auto compiled_scale = require(device.compile(scale_bank, {.immutable_fact_bytes = 0}));
        BindingTable table_a;
        table_a.add(bank_a_in);
        table_a.add(bank_a_mid);
        UnboundShader detached{table_a, std::move(compiled_scale)};

        BindingTable table_b;
        table_b.add(bank_b_in);
        table_b.add(bank_b_mid);
        auto bound_a = detached.bind(table_a);
        auto bound_b = detached.bind(table_b);

        Kernel1D merge = [](BufferRead<std::uint32_t> a, BufferRead<std::uint32_t> b,
                            BufferWrite<std::uint32_t> out) {
            set_block_size(64);
            const auto i = dispatch_id().x;
            if_(i < out.size(), [&] {
                out.write(i, a.read(i) + b.read(i));
            });
        };
        auto merge_shader = require(device.compile(merge));

        // Stream 1: scale both banks in one submission with named profiling intervals.
        CommandEncoder prod_enc;
        require(prod_enc.begin_interval("scale_bank_a"));
        require(prod_enc.dispatch(bound_a(2u), 8u));
        require(prod_enc.end_interval());
        require(prod_enc.begin_interval("scale_bank_b"));
        require(prod_enc.dispatch(bound_b(3u), 8u));
        require(prod_enc.end_interval());
        auto prod_sub = require(producer_stream.submit(std::move(prod_enc)));

        // Stream 2: wait on Stream 1's event, merge results, and queue async readback.
        CommandEncoder cons_enc;
        require(cons_enc.wait(prod_sub.event()));
        require(cons_enc.begin_interval("merge"));
        require(cons_enc.dispatch(merge_shader(bank_a_mid, bank_b_mid, combined), 8u));
        require(cons_enc.end_interval());
        auto readback = require(cons_enc.download(combined));
        auto cons_sub = require(consumer_stream.submit(std::move(cons_enc)));

        const auto prod_profile = require(prod_sub.profile());
        const auto cons_profile = require(cons_sub.profile());
        const auto values = require(readback.wait());

        const std::vector<std::uint32_t> expected{32u, 64u, 96u, 128u, 160u, 192u, 224u, 256u};
        check(values == expected, "stream merge output mismatch");

        std::cout << device.name()
                  << ": producer dispatches=" << prod_profile.dispatch_count
                  << ", consumer dispatches=" << cons_profile.dispatch_count
                  << ", host elapsed=" << (prod_profile.elapsed_ms + cons_profile.elapsed_ms)
                  << " ms";
        if (prod_profile.gpu_ms) {
            std::cout << ", producer gpu=" << *prod_profile.gpu_ms << " ms";
        }
        std::cout << "\nvalues:";
        for (auto v : values) {
            std::cout << ' ' << v;
        }
        std::cout << '\n';
    });
}
