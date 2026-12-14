#pragma once

#include <runes/runtime.hpp>
#include <runes/debug/trace.hpp>
#include <filesystem>
#include <limits>

namespace runes {

// The generators are optional dependencies of Runes::Debug. Requesting a
// missing generator produces ErrorCode::unsupported.
[[nodiscard]] bool debug_msl_available() noexcept;
[[nodiscard]] bool debug_spirv_available() noexcept;

[[nodiscard]] std::expected<void, Error>
export_diagnostics(const std::filesystem::path &directory, const DebugOptions &debug,
                   const dsl::Function &recording, const ir::Function &prepared, const CompileOptions &options);

template <typename Kernel>
[[nodiscard]] auto compile_debug(const Device &device, const Kernel &kernel,
                                 const std::filesystem::path &directory, const DebugOptions &debug,
                                 CompileOptions options = {}) -> decltype(device.compile(kernel, options)) {
    if (!(debug.ast || debug.ir_before || debug.ir_after || debug.msl || debug.spirv || debug.timings || debug.regions))
        return device.compile(kernel, options);
    CompilationDiagnostics diagnostics;
    if (!options.diagnostics && (debug.timings || debug.regions)) options.diagnostics = &diagnostics;
    auto pipeline = device.compile(kernel, options);
    if (!pipeline) return std::unexpected(pipeline.error());
    auto result = export_diagnostics(directory, debug, kernel.recording(), *pipeline->prepared_ir(), options);
    if (!result) return std::unexpected(result.error());
    return pipeline;
}

struct DebugPrintReport {
    std::vector<std::string> messages;
    std::uint32_t dropped{};
    [[nodiscard]] std::string format() const;
};

// Keep atomics in a dedicated resource so no backend has to alias atomic and
// non-atomic storage. Each successful reservation owns two consecutive rows.
class DebugPrintBuffer {
    Buffer<std::uint32_t> _counter;
    Buffer<uint4> _rows;
    std::uint32_t _capacity{};

  public:
    DebugPrintBuffer() = default;
    DebugPrintBuffer(const Device &device, const DebugOptions &debug);
    [[nodiscard]] bool enabled() const noexcept { return _capacity != 0; }
    [[nodiscard]] std::expected<DebugPrintReport, Error> read() const;
    [[nodiscard]] std::expected<void, Error> reset();

    template <typename V>
    void record(const V &input, std::source_location where) const {
        if (!enabled()) return;
        using T = dsl::detail::operand_t<V>;
        constexpr auto type = type_of<T>();
        static_assert(type.is_scalar() || type.is_vector(), "debug_print supports scalar and vector values");
        const auto slot = _counter->atomic_fetch_add(0u, 1u, where);
        if_(slot < _capacity, [&] {
            const auto id = dispatch_id(where);
            const auto metadata = (where.line() << 8u) | (static_cast<unsigned>(type.scalar) << 4u) | type.lanes;
            const auto value = dsl::detail::as_value<T>(input);
            auto word = [&]<unsigned I>() -> UInt {
                if constexpr (I >= type.lanes) return UInt{0u};
                else {
                    const auto lane = [&] {
                        if constexpr (type.is_vector()) return value.template get<I>(where);
                        else return value;
                    }();
                    if constexpr (type.is_bool()) return select(lane, 1u, 0u, where);
                    else if constexpr (type.scalar == ScalarKind::u32) return lane;
                    else return bitcast<std::uint32_t>(lane, where);
                }
            };
            _rows->write(slot * 2u, dsl::make_uint4(id.x, id.y, id.z, metadata), where);
            _rows->write(slot * 2u + 1u, dsl::make_uint4(word.template operator()<0>(), word.template operator()<1>(),
                                                       word.template operator()<2>(), word.template operator()<3>()), where);
        }, where);
    }
};

template <typename V>
void debug_print(const DebugPrintBuffer &buffer, const V &value,
                 std::source_location where = std::source_location::current()) {
    buffer.record(value, where);
}
} // namespace runes
