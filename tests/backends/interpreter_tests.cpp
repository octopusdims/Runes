#include <runes/backends/interpreter.hpp>
#include "backends/interpreter/command.hpp"
#include "backends/interpreter/evaluation.hpp"
#include "backends/interpreter/workspace.hpp"
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace runes;
namespace {
template<class T> T require(std::expected<T, Error> r) {
    if (!r) throw std::runtime_error(r.error().describe());
    return std::move(*r);
}
void require(std::expected<void, Error> r) {
    if (!r) throw std::runtime_error(r.error().describe());
}
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

void reject_non_cpu_storage() {
    auto buffer = std::make_shared<rhi::BufferState>();
    auto texture = std::make_shared<rhi::TextureState>();
    auto readback = std::make_shared<rhi::ReadbackState>();
    for (rhi::RecordedCommand command : {rhi::RecordedCommand{rhi::BufferUploadCommand{buffer, 0, {std::byte{1}}}},
                                         rhi::RecordedCommand{rhi::BufferDownloadCommand{buffer, 0, readback}},
                                         rhi::RecordedCommand{rhi::BufferCopyCommand{buffer, buffer, 0, 0, 0}},
                                         rhi::RecordedCommand{rhi::TextureUploadCommand{texture, {std::byte{1}}}},
                                         rhi::RecordedCommand{rhi::TextureDownloadCommand{texture, readback}}}) {
        auto result = interpreter::detail::execute_command(command);
        check(!result && result.error().code == ErrorCode::invalid_binding,
              "non-CPU storage was accepted by the interpreter");
    }
}

void recompile_external_ir(Device &device) {
    Kernel1D one = [](BufferWrite<unsigned> out) { out.write(0u, 7u); };
    Kernel1D two = [](BufferWrite<unsigned> out) { out.write(0u, 8u); out.write(0u, 9u); };
    auto ir = std::make_shared<ir::Function>(require(Kernel::create(one.recording())).ir_function());
    auto run = [&] {
        const auto pipeline = require(device.implementation()->compile(ir, {.optimize_ir = false}));
        auto output = device.create_buffer<unsigned>(1);
        require(interpreter::detail::execute_command(
            rhi::DispatchCommand{pipeline, {output.binding()}, DispatchSize::one(1)}));
        return require(output.download_at(0));
    };
    check(run() == 7u, "raw IR fixture failed");
    *ir = require(Kernel::create(two.recording())).ir_function();
    check(run() == 9u, "recompiled IR reused stale interpreter segments");
}

void empty_segments(Device &device) {
    Kernel1D empty = [] { set_block_size(4); };
    Kernel1D barriers = [] { set_block_size(4); threadgroup_barrier(); threadgroup_barrier(); };
    auto a = require(device.compile(empty));
    auto b = require(device.compile(barriers));
    CommandEncoder commands;
    require(commands.dispatch(a(), 17u));
    require(commands.dispatch(b(), 17u));
    require(require(device.submit(std::move(commands))).wait());
}

void partial_groups(Device &device) {
    Kernel3D kernel = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 64> shared;
        threadgroup_barrier();
        const auto d = dispatch_id(), t = thread_id(), g = threadgroup_id();
        const auto size = threadgroup_size(), extent = dispatch_size();
        const auto local = (t.z * size.y + t.y) * size.x + t.x;
        const auto index = (d.z * extent.y + d.y) * extent.x + d.x;
        shared.write(local, index + 1u);
        threadgroup_barrier();
        threadgroup_barrier();
        Var<std::uint32_t> sum = 0u;
        for_(size.x * size.y * size.z, [&](UInt i) {
            const auto x = i % size.x, y = (i / size.x) % size.y, z = i / (size.x * size.y);
            if_((g.x * size.x + x < extent.x) & (g.y * size.y + y < extent.y) &
                (g.z * size.z + z < extent.z), [&] { sum.store(sum.load() + (shared.read(i))); });
        });
        threadgroup_barrier();
        shared.write(local, sum.load() + local);
        threadgroup_barrier();
        out.write(index, shared.read(local));
        threadgroup_barrier();
    };
    auto out = device.create_buffer<std::uint32_t>(7u * 5u * 3u);
    for (auto group : {ThreadgroupSize{4,3,2}, ThreadgroupSize{2,2,2}, ThreadgroupSize{4,3,2}}) {
        auto pipeline = require(device.compile(kernel.with_block_size(group)));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(out), {7,5,3}));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(out.download());
        for (unsigned z = 0; z < 3; ++z) for (unsigned y = 0; y < 5; ++y) for (unsigned x = 0; x < 7; ++x) {
            unsigned sum = 0;
            for (unsigned k = z / group.z * group.z; k < std::min(3u, (z / group.z + 1) * group.z); ++k)
                for (unsigned j = y / group.y * group.y; j < std::min(5u, (y / group.y + 1) * group.y); ++j)
                    for (unsigned i = x / group.x * group.x; i < std::min(7u, (x / group.x + 1) * group.x); ++i)
                        sum += (k * 5 + j) * 7 + i + 1;
            const auto local = ((z % group.z) * group.y + y % group.y) * group.x + x % group.x;
            check(values[(z * 5 + y) * 7 + x] == sum + local, "partial group/barrier order changed");
        }
    }
}

void storage_isolation(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        Array<std::uint32_t, 2> private_values;
        ThreadgroupArray<std::uint32_t, 2> shared;
        const auto id = dispatch_id().x;
        const auto private_index = id % 2u;
        // Shared storage starts at zero for each group in the reference interpreter.
        UInt before = shared.read(0u);
        shared.write(def(0u), id + 1u);
        Var<std::uint32_t> result = private_values.read(private_index);
        private_values.write(private_index, id + 10u);
        for_(id % 5u, [&](UInt i) { result.store(result.load() + (i + 1u)); });
        out.write(id, result.load() + before * 100u);
        if_(id % 2u == 0u, [&] { return_(); });
        out.write(id, result.load() + before * 100u + private_values.read(private_index));
    };
    auto a = device.create_buffer<std::uint32_t>(37), b = device.create_buffer<std::uint32_t>(37);
    auto sa = require(device.create_stream()), sb = require(device.create_stream());
    for (const auto group_size : {1u, 8u, 4u}) {
        auto pipeline = require(device.compile(kernel.with_block_size(ThreadgroupSize::one(group_size)), {.optimize_ir = false}));
        CommandEncoder ca, cb;
        require(ca.dispatch(pipeline(a), 37u));
        require(cb.dispatch(pipeline(b), 37u));
        auto ta = require(sa.submit(std::move(ca))), tb = require(sb.submit(std::move(cb)));
        require(ta.wait());
        require(tb.wait());
        for (auto values : {require(a.download()), require(b.download())}) {
            for (unsigned i = 0; i < values.size(); ++i) {
                const auto n = i % 5u;
                // Barrier-free lanes run in order; shared storage survives each
                // lane and resets at the next group, including partial groups.
                const auto previous_shared = i % group_size == 0u ? 0u : i;
                check(values[i] == n * (n + 1u) / 2u + (i % 2u ? i + 10u : 0u) + previous_shared * 100u,
                      "lane/group/dispatch/stream storage leaked");
            }
        }
    }
    Kernel1D tiny = [](BufferWrite<std::uint32_t> out) { out.write(dispatch_id().x, 9u); };
    auto small = require(device.compile(tiny.with_block_size({std::numeric_limits<std::uint32_t>::max(), 1, 1})));
    CommandEncoder commands;
    require(commands.dispatch(small(a), 2u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(a.download())[1] == 9u, "nominal group allocated inactive lanes");
}

void barrier_free_coordinates(Device &device) {
    Kernel3D kernel = [](BufferWrite<uint4> out) {
        const auto d = dispatch_id(), t = thread_id(), g = threadgroup_id();
        const auto size = threadgroup_size(), extent = dispatch_size();
        const auto index = (d.z * extent.y + d.y) * extent.x + d.x;
        out.write(index, make_uint4((t.z * size.y + t.y) * size.x + t.x, g.x + g.y * 10u + g.z * 100u,
                                    size.x * size.y * size.z, extent.x + extent.y * 10u + extent.z * 100u));
    };
    auto out = device.create_buffer<uint4>(7u * 5u * 3u);
    for (const auto group : {ThreadgroupSize{4, 3, 2}, ThreadgroupSize{2, 2, 2}}) {
        auto pipeline = require(device.compile(kernel.with_block_size(group)));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(out), {7, 5, 3}));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(out.download());
        for (unsigned z = 0; z < 3; ++z)
            for (unsigned y = 0; y < 5; ++y)
                for (unsigned x = 0; x < 7; ++x) {
                    const auto local = ((z % group.z) * group.y + y % group.y) * group.x + x % group.x;
                    check(values[(z * 5 + y) * 7 + x] == uint4{local,
                                                               x / group.x + (y / group.y) * 10u + (z / group.z) * 100u,
                                                               group.x * group.y * group.z, 357u},
                          "barrier-free invocation coordinates leaked between lanes or partial groups");
                }
    }
}

void per_lane_loop_budget(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        for_(def(400001u), [](UInt) {});
        out.write(dispatch_id().x, 1u);
    };
    auto out = device.create_buffer<std::uint32_t>(3);
    for (const auto group_size : {1u, 4u}) {
        auto pipeline = require(device.compile(kernel.with_block_size(ThreadgroupSize::one(group_size)), {.optimize_ir = false}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(out), 3u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(out.download()) == std::vector<std::uint32_t>{1, 1, 1},
              "loop iteration budget leaked between lane invocations");
    }
}

void later_lane_failure(Device &device) {
    Kernel1D kernel = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        set_block_size(4);
        const auto id = dispatch_id().x;
        output.write(id, input.read(id) + 1u);
    };
    auto pipeline = require(device.compile(kernel));
    auto short_input = require(device.create_buffer<std::uint32_t>(std::array{4u, 5u}));
    auto output = require(device.create_buffer<std::uint32_t>(std::array{99u, 99u, 99u, 99u}));
    CommandEncoder bad;
    require(bad.dispatch(pipeline(short_input, output), 4u));
    auto failed = require(device.submit(std::move(bad))).wait();
    check(!failed && failed.error().code == ErrorCode::out_of_bounds && !failed.error().location.file.empty(),
          "a later lane lost its bounds diagnostic");
    check(require(output.download()) == std::vector<std::uint32_t>{5u, 6u, 99u, 99u},
          "a later lane failure changed earlier writes or executed following lanes");

    auto input = require(device.create_buffer<std::uint32_t>(std::array{4u, 5u, 6u, 7u}));
    CommandEncoder good;
    require(good.dispatch(pipeline(input, output), 4u));
    require(require(device.submit(std::move(good))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{5u, 6u, 7u, 8u},
          "a failed dispatch poisoned the next dispatch");
}

void leaf_reads_follow_assignments(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        set_block_size(8);
        UInt id = dispatch_id().x;
        Var<std::uint32_t> value = id;
        UInt snapshot = value.load() + value.load() + 3u;
        for_(5u, [&](UInt) { value.store(value.load() + 1u); });
        out.write(id, snapshot + value.load() + value.load() + 7u);
    };
    auto pipeline = require(device.compile(kernel));
    auto out = device.create_buffer<std::uint32_t>(37);
    for (unsigned pass = 0; pass < 2; ++pass) {
        CommandEncoder commands;
        require(commands.dispatch(pipeline(out), 37u));
        require(require(device.submit(std::move(commands))).wait());
        auto values = require(out.download());
        for (unsigned i = 0; i < values.size(); ++i) {
            check(values[i] == 4u * i + 20u, "leaf reads ignored assignments or leaked across lanes");
        }
    }
}

void leaf_reads_follow_context() {
    using namespace interpreter::detail;
    const auto type = runes::type_of<std::uint32_t>();
    ir::Function function;
    function.nodes = {
        {.id = 0, .kind = ir::NodeKind::dispatch_id, .type = type},
        {.id = 1, .kind = ir::NodeKind::dispatch_size, .type = type, .index = 1},
        {.id = 2, .kind = ir::NodeKind::thread_id, .type = type, .index = 2},
        {.id = 3, .kind = ir::NodeKind::threadgroup_id, .type = type},
        {.id = 4, .kind = ir::NodeKind::threadgroup_size, .type = type, .index = 1},
        {.id = 5, .kind = ir::NodeKind::buffer_size, .type = type},
        {.id = 6, .kind = ir::NodeKind::texture_size, .type = type, .index = 1},
        {.id = 7, .kind = ir::NodeKind::texture_size, .type = type, .immediate = {1}, .index = 1},
    };
    const auto add = [&](ir::NodeId lhs, ir::NodeId rhs) {
        const auto id = static_cast<ir::NodeId>(function.nodes.size());
        function.nodes.push_back({.id = id,
                                  .kind = ir::NodeKind::binary,
                                  .type = type,
                                  .operands = {lhs, rhs, ir::invalid_node, ir::invalid_node},
                                  .binary = runes::BinaryOp::add});
        return id;
    };
    auto sum = ir::NodeId{0};
    for (ir::NodeId id = 1; id < 8; ++id) sum = add(sum, id);
    const auto doubled = add(sum, sum);
    LaneContext lane;
    lane.function = &function;
    for (unsigned pass = 0; pass < 3; ++pass) {
        const auto offset = pass * 10u;
        lane.global_id = {offset + 1u, 0, 0};
        lane.dispatch = {1, offset + 2u, 1};
        lane.local_id = {0, 0, offset + 3u};
        lane.group_id = {offset + 4u, 0, 0};
        lane.group_size = {1, offset + 5u, offset + 4u};
        const std::vector<BindingView> bindings{
            {.buffer = BufferView{.count = offset + 6u}},
            {.texture = TextureView{.width = offset + 7u, .height = offset + 8u}},
        };
        lane.bindings = &bindings;
        // Reusing the graph and lane must observe current invocation metadata and bindings.
        check(as_u32(require(evaluate(doubled, lane))) == 2u * (36u + 8u * offset),
              "shared expression retained an earlier lane or resource extent");
        for (ir::NodeId id = 0; id < 8; ++id)
            check(as_u32(require(evaluate(id, lane))) == offset + id + 1u,
                  "direct leaf read ignored current invocation metadata or resource extent");
        check(as_u32(require(evaluate(doubled, lane))) == 2u * (36u + 8u * offset),
              "direct leaf reads changed a later shared expression evaluation");
    }
}

void lane_state_storage() {
    using namespace interpreter::detail;
    const auto type = runes::type_of<std::uint32_t>();
    ir::Function function;
    for (ir::NodeId id = 0; id < 1024; ++id)
        function.nodes.push_back({.id = id, .kind = ir::NodeKind::constant, .type = type});
    function.nodes[1].immediate[0] = 7u;
    function.blocks = {{.id = 0, .statements = {{.kind = ir::StatementKind::expression, .operands = {1023}}}}};

    {
        const LaneStateLayout state{function};
        DispatchWorkspace workspace{function, state, 1, false};
        auto &lane = workspace.lanes.front();
        lane.function = &function;
        check(lane.locals.empty() && lane.effects.empty(), "stateless expressions allocated lane state");
        require(execute_block(0, lane));
        workspace.reset_lane(lane, function);
        require(execute_block(0, lane));
    }

    function.nodes[1023].kind = ir::NodeKind::local;
    function.blocks[0].statements.insert(function.blocks[0].statements.begin(),
        {.kind = ir::StatementKind::declare_local, .operands = {1023, 1}});
    const LaneStateLayout state{function};
    DispatchWorkspace workspace{function, state, 1, false};
    auto &lane = workspace.lanes.front();
    lane.function = &function;
    check(lane.locals.size() == 1024 && lane.effects.empty(), "local storage requires only local slots");
    for (unsigned group = 0; group < 2; ++group) {
        require(execute_block(0, lane));
        check(as_u32(require(evaluate(1023, lane))) == 7u, "the last local slot lost its value");
        workspace.reset_lane(lane, function);
        check(!evaluate(1023, lane), "the last local slot retained its previous group value");
    }
}

void sparse_lane_state_reset(ir::NodeId local_id, ir::NodeId effect_id) {
    using namespace interpreter::detail;
    const auto type = runes::type_of<std::uint32_t>();
    ir::Function function;
    for (ir::NodeId id = 0; id < 1024; ++id)
        function.nodes.push_back({.id = id, .kind = ir::NodeKind::constant, .type = type});
    function.nodes[1].immediate[0] = 1u;
    function.nodes[local_id].kind = ir::NodeKind::local;
    function.nodes[effect_id].kind = ir::NodeKind::atomic_fetch_add;
    function.nodes[effect_id].operands = {0, 1, ir::invalid_node, ir::invalid_node};
    function.blocks = {{.id = 0, .statements = {
        {.kind = ir::StatementKind::declare_local, .operands = {local_id, 1}},
        {.kind = ir::StatementKind::expression, .operands = {1022}},
    }}};

    std::array<std::uint32_t, 1> counter{5u};
    std::mutex mutex;
    const std::vector<BindingView> bindings{
        {.buffer = BufferView{std::as_writable_bytes(std::span{counter}), sizeof(std::uint32_t), 1, &mutex}}};
    const LaneStateLayout state{function};
    DispatchWorkspace workspace{function, state, 1, false};
    auto &lane = workspace.lanes.front();
    check(lane.locals.size() == static_cast<std::size_t>(local_id) + 1 &&
          lane.effects.size() == static_cast<std::size_t>(effect_id) + 1,
          "lane state extends beyond its last state-bearing node");
    lane.function = &function;
    lane.bindings = &bindings;
    for (unsigned group = 0; group < 3; ++group) {
        const auto local = evaluate(local_id, lane);
        check(!local && local.error().code == ErrorCode::invalid_program,
              "a fresh lane inherited an initialized local");
        require(execute_block(0, lane));
        check(as_u32(require(evaluate(local_id, lane))) == 1u, "local declaration did not initialize lane state");
        for (unsigned read = 0; read < 2; ++read)
            check(as_u32(require(evaluate(effect_id, lane))) == 5u + group,
                  "atomic result was repeated or inherited from another lane");
        check(counter[0] == 6u + group, "atomic operation did not execute exactly once per lane");
        workspace.reset_lane(lane, function);
    }
}
}
int main() {
    try {
        auto device = interpreter::create_device();
        reject_non_cpu_storage();
        recompile_external_ir(device);
        empty_segments(device);
        partial_groups(device);
        storage_isolation(device);
        barrier_free_coordinates(device);
        per_lane_loop_budget(device);
        later_lane_failure(device);
        leaf_reads_follow_assignments(device);
        leaf_reads_follow_context();
        lane_state_storage();
        sparse_lane_state_reset(127, 1023);
        sparse_lane_state_reset(1023, 127);
        std::cout << "interpreter execution contracts passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
