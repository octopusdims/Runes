#include <runes/compute.hpp>
#include <runes/dsl/local.hpp>
#include <iostream>
#include <stdexcept>

using namespace runes;
using namespace runes::dsl;

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
void accepted(const auto &kernel, const char *message) {
    if (kernel.build_error()) {
        throw std::runtime_error{std::string{message} + ": " + kernel.build_error()->describe()};
    }
}
void rejected(const auto &kernel, const char *message) {
    check(kernel.build_error().has_value(), message);
    check(kernel.build_error()->code == ErrorCode::divergent_barrier, message);
    check(!kernel.build_error()->location.file.empty() && kernel.build_error()->location.line != 0,
          "diagnostic lost source location");
}

void uniform_values_and_joins() {
    Kernel1D builtins = [](Uniform<std::uint32_t> count) {
        const auto limit = threadgroup_id().x + threadgroup_size().x + dispatch_size().x + count.value();
        if_(limit > 0u, [&] { threadgroup_barrier(); });
    };
    accepted(builtins, "group builtins and uniforms must be uniform");

    Kernel1D recover = [] {
        Var<std::uint32_t> value = thread_id().x;
        value.store(0u);
        if_else(threadgroup_id().x == 0u, [&] { value.store(1u); }, [&] { value.store(2u); });
        if_(value.load() != 0u, [&] { threadgroup_barrier(); });
    };
    accepted(recover, "assignment and uniform branch joins must recover uniformity");

    Kernel1D reconverge = [] {
        Var<std::uint32_t> scratch = 0u;
        if_(thread_id().x == 0u, [&] { scratch.store(1u); });
        if_(threadgroup_id().x == 0u, [&] { threadgroup_barrier(); });
    };
    accepted(reconverge, "ordinary divergent branches must reconverge");

    Kernel1D iterations = [] {
        Var<std::uint32_t> round = 0u;
        while_([&] { return round.load() < threadgroup_id().x; },
               [&] {
                   threadgroup_barrier();
                   round.store(round.load() + 1u);
               });
        for_(threadgroup_size().x, [&](UInt i) {
            if_(i == 1u, [&] { continue_(); });
            threadgroup_barrier();
            if_(i == 2u, [&] { break_(); });
        });
    };
    accepted(iterations, "uniform loop conditions and exits must be accepted");
}

void divergent_sources() {
    rejected(Kernel1D{[] { if_(thread_id().x == 0u, [&] { threadgroup_barrier(); }); }},
             "thread IDs must be divergent");
    rejected(Kernel1D{[] { if_(dispatch_id().x == 0u, [&] { threadgroup_barrier(); }); }},
             "dispatch IDs must be divergent");
    rejected(
        Kernel1D{[](BufferRead<std::uint32_t> input) { if_(input.read(0u) == 0u, [&] { threadgroup_barrier(); }); }},
        "buffer reads must remain conservatively divergent");
    rejected(Kernel1D{[] {
                 ThreadgroupArray<std::uint32_t, 1> values;
                 values.write(0u, 0u);
                 threadgroup_barrier();
                 if_(values.read(0u) == 0u, [&] { threadgroup_barrier(); });
             }},
             "shared reads must remain conservatively divergent");
    rejected(Kernel1D{[] {
                 Array<std::uint32_t, 1> values;
                 values.write(0u, 0u);
                 if_(values.read(0u) == 0u, [&] { threadgroup_barrier(); });
             }},
             "private reads must remain conservatively divergent");
    rejected(Kernel1D{[](BufferReadWrite<std::uint32_t> input) {
                 if_(input.atomic_fetch_add(0u, 1u) == 0u, [&] { threadgroup_barrier(); });
             }},
             "atomic results must be divergent");
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> value = 0u;
                 if_(thread_id().x == 0u, [&] { value.store(1u); });
                 if_(value.load() == 0u, [&] { threadgroup_barrier(); });
             }},
             "divergent assignment control must taint even constant values");
}

void loop_fixed_points_and_exits() {
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> flag = 0u;
                 for_(4u, [&](UInt) {
                     if_(flag.load() == 0u, [&] { threadgroup_barrier(); });
                     flag.store(thread_id().x);
                 });
             }},
             "later iterations must revisit barrier branch conditions");
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> remaining = 4u;
                 while_([&] { return remaining.load() != 0u; },
                        [&] {
                            threadgroup_barrier();
                            remaining.store(thread_id().x);
                        });
             }},
             "loop-carried divergence must revisit lowered while exits");
    rejected(Kernel1D{[] { for_(thread_id().x, [&](UInt) { threadgroup_barrier(); }); }},
             "divergent for-loop trip counts must be rejected");
    rejected(Kernel1D{[] {
                 for_(4u, [&](UInt) {
                     threadgroup_barrier();
                     if_(thread_id().x == 0u, [&] { break_(); });
                 });
             }},
             "divergent break after a barrier must reject later skipped iterations");
    rejected(Kernel1D{[] {
                 for_(4u, [&](UInt) {
                     if_(thread_id().x == 0u, [&] { continue_(); });
                     threadgroup_barrier();
                 });
             }},
             "divergent continue must be rejected");
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> flag = 0u;
                 for_(4u, [&](UInt) {
                     if_(flag.load() == 0u, [&] { threadgroup_barrier(); });
                     flag.store(thread_id().x);
                     continue_();
                 });
             }},
             "continue environments must feed the loop fixed point");
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> flag = 0u;
                 loop_([&] {
                     if_(threadgroup_id().x == 0u, [&] {
                         flag.store(thread_id().x);
                         break_();
                     });
                     flag.store(0u);
                     break_();
                 });
                 if_(flag.load() == 0u, [&] { threadgroup_barrier(); });
             }},
             "break environments must not be overwritten by later assignments");
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> count = 0u;
                 for_(4u, [&](UInt) {
                     count.store(count.load() + 1u);
                     if_(thread_id().x == 0u, [&] { break_(); });
                 });
                 if_(count.load() == 1u, [&] { threadgroup_barrier(); });
             }},
             "divergent exits from earlier loops must taint iteration-dependent values");

    accepted(Kernel1D{[] {
                 for_(4u, [&](UInt outer) {
                     // This inner loop has no synchronization. Its divergent exit does
                     // not skip an outer barrier or change the outer induction value.
                     for_(4u, [&](UInt) { if_(thread_id().x == 0u, [&] { break_(); }); });
                     if_(outer < 3u, [&] { threadgroup_barrier(); });
                 });
             }},
             "inner-loop exits must not be confused with outer-loop exits");
}

void callable_context() {
    Callable<void(std::uint32_t)> synchronize = [](UInt count) { for_(count, [&](UInt) { threadgroup_barrier(); }); };
    check(!synchronize.build_error(), "independent Callable recording rejected a formal");
    accepted(Kernel1D{[synchronize] { synchronize(threadgroup_id().x); }},
             "Callable uniformity must use actual uniform arguments");
    rejected(Kernel1D{[synchronize] { synchronize(thread_id().x); }},
             "Callable uniformity must use actual divergent arguments");

    Callable<void(std::uint32_t &)> overwrite = [](Var<std::uint32_t> &value) { value.store(thread_id().x); };
    rejected(Kernel1D{[overwrite] {
                 Var<std::uint32_t> value = 0u;
                 overwrite(value);
                 if_(value.load() == 0u, [&] { threadgroup_barrier(); });
             }},
             "Callable reference writes must taint the caller local");

    Callable<void(std::uint32_t)> maybe_sync = [](UInt value) {
        if_(value == 0u, [&] { return_(); });
        threadgroup_barrier();
    };
    accepted(Kernel1D{[maybe_sync] { maybe_sync(threadgroup_id().x); }},
             "uniform Callable returns must guard synchronization uniformly");
    rejected(Kernel1D{[maybe_sync] { maybe_sync(thread_id().x); }},
             "divergent Callable return guards must reject synchronization");
    rejected(Kernel1D{[] {
                 if_(threadgroup_id().x == 0u, [&] { return_(); });
                 threadgroup_barrier();
             }},
             "entry returns retain the conservative legacy barrier restriction");

    Callable<void(std::uint32_t &, std::uint32_t &)> alias_check = [](Var<std::uint32_t> &changed,
                                                                      Var<std::uint32_t> &condition) {
        changed.store(thread_id().x);
        if_(condition.load() == 0u, [&] { threadgroup_barrier(); });
    };
    rejected(Kernel1D{[alias_check] {
                 Var<std::uint32_t> value = 0u;
                 alias_check(value, value);
             }},
             "recorded reference aliases must share uniformity state");
    accepted(Kernel1D{[alias_check] {
                 Var<std::uint32_t> changed = 0u, condition = 0u;
                 alias_check(changed, condition);
             }},
             "distinct reference arguments must retain their independent uniformity");

    Callable<std::uint32_t(std::uint32_t)> select_return = [](UInt value) {
        if_(value == 0u, [&] { return_(def(0u)); });
        return_(def(1u));
    };
    rejected(Kernel1D{[select_return] { if_(select_return(thread_id().x) == 0u, [&] { threadgroup_barrier(); }); }},
             "divergent Callable return selection must taint its result");
    accepted(
        Kernel1D{[select_return] { if_(select_return(threadgroup_id().x) == 0u, [&] { threadgroup_barrier(); }); }},
        "uniform Callable return selection must retain uniformity");
}

void raw_while_condition() {
    using namespace ir;
    ir::Function function;
    function.nodes = {
        Node{.id = 0, .kind = NodeKind::constant, .type = type_of<std::uint32_t>()},
        Node{.id = 1, .kind = NodeKind::constant, .type = type_of<std::uint32_t>(), .immediate = {4}},
        Node{.id = 2, .kind = NodeKind::constant, .type = type_of<std::uint32_t>(), .immediate = {1}},
        Node{.id = 3, .kind = NodeKind::local, .type = type_of<std::uint32_t>()},
        Node{.id = 4,
             .kind = NodeKind::binary,
             .type = type_of<bool>(),
             .operands = {3, 1, invalid_node, invalid_node},
             .binary = BinaryOp::less},
        Node{.id = 5,
             .kind = NodeKind::binary,
             .type = type_of<std::uint32_t>(),
             .operands = {3, 2, invalid_node, invalid_node},
             .binary = BinaryOp::add},
        Node{.id = 6, .kind = NodeKind::thread_id, .type = type_of<std::uint32_t>()},
    };
    const auto where = SourceLocation::current();
    function.blocks = {
        Block{.id = 0,
              .statements =
                  {
                      Statement{.kind = StatementKind::declare_local, .operands = {3, 0, invalid_node, invalid_node}},
                      Statement{.kind = StatementKind::while_,
                                .operands = {4, invalid_node, invalid_node, invalid_node},
                                .body = 1},
                  }},
        Block{.id = 1,
              .statements =
                  {
                      Statement{.kind = StatementKind::barrier, .location = where},
                      Statement{.kind = StatementKind::assign_local, .operands = {3, 5, invalid_node, invalid_node}},
                  }},
    };
    const auto valid = validate(function);
    if (!valid) throw std::runtime_error{"raw while uniform fixed point was rejected: " + valid.error().describe()};
    function.block(1).statements[1].operands[1] = 6;
    const auto invalid = validate(function);
    check(!invalid && invalid.error().code == ErrorCode::divergent_barrier &&
              invalid.error().location.line == where.line,
          "raw while condition was not revisited after loop-carried divergence");
}

void raw_for_condition() {
    using namespace ir;
    ir::Function function;
    function.nodes = {
        Node{.id = 0, .kind = NodeKind::constant, .type = type_of<std::uint32_t>()},
        Node{.id = 1, .kind = NodeKind::constant, .type = type_of<std::uint32_t>(), .immediate = {4}},
        Node{.id = 2, .kind = NodeKind::constant, .type = type_of<std::uint32_t>(), .immediate = {1}},
        Node{.id = 3, .kind = NodeKind::local, .type = type_of<std::uint32_t>()},
        Node{.id = 4, .kind = NodeKind::local, .type = type_of<std::uint32_t>()},
        Node{.id = 5, .kind = NodeKind::thread_id, .type = type_of<std::uint32_t>()},
        Node{.id = 6,
             .kind = NodeKind::binary,
             .type = type_of<std::uint32_t>(),
             .operands = {3, 2, invalid_node, invalid_node},
             .binary = BinaryOp::add},
    };
    const auto where = SourceLocation::current();
    function.blocks = {
        Block{.id = 0,
              .statements =
                  {
                      Statement{.kind = StatementKind::declare_local, .operands = {3, 1, invalid_node, invalid_node}},
                      Statement{.kind = StatementKind::for_, .operands = {4, 0, 3, 2}, .body = 1},
                  }},
        Block{.id = 1,
              .statements =
                  {
                      Statement{.kind = StatementKind::barrier, .location = where},
                      Statement{.kind = StatementKind::assign_local, .operands = {3, 1, invalid_node, invalid_node}},
                  }},
    };
    auto &loop = function.block(0).statements[1];
    auto &body = function.block(1).statements;
    auto check_divergent = [&](const char *message) {
        const auto invalid = validate(function);
        check(!invalid && invalid.error().code == ErrorCode::divergent_barrier &&
                  invalid.error().location.line == where.line,
              message);
    };

    check(validate(function).has_value(), "uniform mutable raw for-loop bound was rejected");
    body[1].operands[1] = 5;
    for (const auto end : {3u, 6u}) {
        loop.operands[2] = end;
        check_divergent("raw for-loop bound was not revisited after loop-carried divergence");
    }

    loop.operands[2] = 1;
    function.node(6).operands[0] = 4;
    body[1].operands = {4, 6, invalid_node, invalid_node};
    check(validate(function).has_value(), "uniform mutable raw for-loop counter was rejected");
    body[1].operands[1] = 5;
    check_divergent("raw for-loop counter was not revisited on fallthrough");
    body.push_back(Statement{.kind = StatementKind::continue_});
    check_divergent("raw for-loop counter was not revisited on continue");
}
} // namespace

int main() {
    try {
        uniform_values_and_joins();
        divergent_sources();
        loop_fixed_points_and_exits();
        callable_context();
        raw_while_condition();
        raw_for_condition();
        std::cout << "uniformity validation passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
