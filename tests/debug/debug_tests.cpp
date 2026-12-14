#include "../common/backend_device.hpp"
#include <runes/debug.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>

using namespace runes;
namespace {
void check(bool passed, const char *message) {
    if (!passed) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    if constexpr (!std::is_void_v<T>) return std::move(*result);
}
void run(Device &device, BoundKernel bound, std::uint32_t count) {
    CommandEncoder encoder;
    require(encoder.dispatch(std::move(bound), count));
    require(require(device.submit(std::move(encoder))).wait());
}
std::string read_text(const std::filesystem::path &path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void trace_and_export(const std::filesystem::path &directory) {
    DebugOptions debug{.ast = true, .ir_before = true, .ir_after = true,
                       .msl = debug_msl_available(), .spirv = debug_spirv_available(),
                       .timings = true, .regions = true, .trace_id = DispatchSize{1, 0, 0}};
    auto trace = debug.make_trace();
    auto device = interpreter::create_debug_device(trace);
    unsigned read_line{}, branch_line{}, write_line{};
    Kernel1D transform = [&](BufferRead<float> in, BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        record_region("clamp", [&] {
            read_line = __LINE__ + 1;
            Var x = in.read(i);
            branch_line = __LINE__ + 1;
            if_(x < 0.f, [&] { x.store(0.f); });
            write_line = __LINE__ + 1;
            out.write(i, x);
        });
    };
    auto compiled = require(compile_debug(device, transform, directory, debug));
    const auto input = require(device.create_buffer<float>(std::array{1.f, -2.f, 3.f}));
    auto output = device.create_buffer<float>(3u);
    run(device, compiled(input, output), 3u);
    check(require(output.download()) == std::vector{1.f, 0.f, 3.f}, "trace changed results");
    const auto events = trace->events();
    check(!events.empty() && std::ranges::all_of(events, [&](const auto &e) { return e.id == *debug.trace_id; }),
          "dispatch ID filter or reused lane state");
    auto matches = [&](std::string_view operation, unsigned line, std::string_view value) {
        return std::ranges::any_of(events, [&](const auto &e) {
            return e.operation == operation && e.location.line == line && e.location.file == __FILE__ && e.value == value;
        });
    };
    check(matches("buffer.read", read_line, "-2"), "buffer read location/value");
    check(matches("branch", branch_line, "true"), "branch location/value");
    check(matches("buffer.write", write_line, "0"), "buffer write location/value");
    check(matches("assign", branch_line, "0"), "local assignment location/value");
    trace->clear();
    run(device, compiled(input, output), 1u);
    check(trace->events().empty(), "dispatch without selected ID produced events");
    for (const auto *name : {"kernel.ast", "before.ir", "after.ir", "timings.txt", "regions.txt"})
        check(!read_text(directory / name).empty(), name);
    check(read_text(directory / "regions.txt").find("clamp nodes=") != std::string::npos, "recording region");
    check(read_text(directory / "timings.txt").find("backend_lowering_ms=") != std::string::npos, "backend timing");
    check(read_text(directory / "after.ir") == ir::dump(*compiled.prepared_ir()), "post-optimization IR");
    if (debug.msl) check(!read_text(directory / "kernel.metal").empty(), "MSL export");
    if (debug.spirv) {
        check(read_text(directory / "kernel.spv").size() >= 20, "SPIR-V binary export");
        check(!read_text(directory / "kernel.spvasm").empty(), "SPIR-V assembly export");
    }
    if (!debug.msl || !debug.spirv) {
        auto unsupported = compile_debug(device, transform, directory, {.msl = !debug.msl, .spirv = !debug.spirv});
        check(!unsupported && unsupported.error().code == ErrorCode::unsupported, "generator error");
    }
}

void print_and_disable(Device device, const std::filesystem::path &directory) {
    DebugPrintBuffer log{device, {.print_capacity = 4}};
    const auto first_line = __LINE__ + 2;
    Kernel1D log_values = [log] {
        debug_print(log, dispatch_id().x);
        debug_print(log, Float3{float3{1.5f, -2.f, 3.f}});
        debug_print(log, Int{-7});
        debug_print(log, Bool{true});
    };
    auto shader = require(device.compile(log_values));
    // Separate submissions give a deterministic ordering even on parallel devices.
    run(device, shader(), 1u);
    run(device, shader(), 1u);
    const auto result = require(log.read());
    check(result.dropped == 4u && result.messages.size() == 4u, "debug buffer overflow");
    check(result.messages[0] == "(0,0,0) line " + std::to_string(first_line) + " = 0", "debug_print source line");
    check(result.messages[1].ends_with("(1.5, -2, 3)") && result.messages[2].ends_with("= -7") &&
          result.messages[3].ends_with("= true") && result.format().find("dropped 4") != std::string::npos,
          "debug_print scalar/vector formatting");
    require(log.reset());
    check(require(log.read()).messages.empty(), "counter reset");

    const DebugOptions off{};
    DebugPrintBuffer disabled{device, off};
    check(!off.make_trace() && !disabled.enabled() && require(disabled.read()).messages.empty(), "disabled storage");
    Kernel1D baseline = [](BufferWrite<unsigned> out) {
        const auto i = dispatch_id().x;
        out.write(i, i);
    };
    Kernel1D quiet = [disabled](BufferWrite<unsigned> out) {
        const auto i = dispatch_id().x;
        debug_print(disabled, i);
        out.write(i, i);
    };
    check(quiet.ast_function().captures.empty() &&
              ast::stable_hash(quiet.ast_function()) == ast::stable_hash(baseline.ast_function()),
          "disabled debug_print altered the recorded program");
    const auto plain = require(device.compile(baseline));
    const auto quiet_dir = directory / "no-debug";
    const auto quiet_pipeline = require(compile_debug(device, quiet, quiet_dir, off));
    check(!std::filesystem::exists(quiet_dir) &&
              ir::stable_hash(*plain.prepared_ir()) == ir::stable_hash(*quiet_pipeline.prepared_ir()),
          "disabled exports altered the program or wrote artifacts");
}
} // namespace

int main(int argc, char **argv) try {
    auto device = runes::tests::create_device(argc > 1 ? argv[1] : "");
    if (!device && device.error().code == ErrorCode::backend_unavailable) return 77;
    if (argc == 1) trace_and_export("artifacts");
    print_and_disable(require(std::move(device)), "artifacts");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
