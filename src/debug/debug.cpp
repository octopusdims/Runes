#include <runes/debug.hpp>
#include "debug_value.hpp"
#ifdef RUNES_DEBUG_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_DEBUG_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <algorithm>
#include <fstream>
#include <sstream>

namespace runes {
bool debug_msl_available() noexcept {
#ifdef RUNES_DEBUG_MSL
    return true;
#else
    return false;
#endif
}
bool debug_spirv_available() noexcept {
#ifdef RUNES_DEBUG_SPIRV
    return true;
#else
    return false;
#endif
}

std::expected<void, Error> export_diagnostics(const std::filesystem::path &directory, const DebugOptions &debug,
                                             const dsl::Function &recording, const ir::Function &prepared,
                                             const CompileOptions &options) {
    if (!(debug.ast || debug.ir_before || debug.ir_after || debug.msl || debug.spirv || debug.timings || debug.regions))
        return {};
    if ((debug.timings || debug.regions) && !options.diagnostics)
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "missing compilation diagnostics"});
    if ((debug.ast || debug.ir_before) && !recording.ast)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "missing recorded AST"});
    if (debug.msl && !debug_msl_available())
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "enable RUNES_ENABLE_CODEGEN_MSL"});
    if (debug.spirv && !debug_spirv_available())
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "enable RUNES_ENABLE_CODEGEN_SPIRV"});

    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                         .message = "cannot create debug directory: " + ec.message()});
    std::optional<Error> failure;
    auto write = [&](const char *name, std::string_view bytes) {
        if (failure) return;
        std::ofstream file{directory / name, std::ios::binary};
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        file.close();
        if (!file) failure = Error{.code = ErrorCode::execution_failed,
                                   .message = std::string{"cannot write debug artifact "} + name};
    };
    if (debug.ast) write("kernel.ast", ast::dump(*recording.ast));
    if (debug.ir_before) {
        auto entry = Kernel::create(recording);
        if (!entry) return std::unexpected(entry.error());
        // Match the runtime call policy, including the current Auto baseline.
        auto before = compiler::prepare_entry({entry->source(), &entry->entry_layout(), {.enabled = false},
                                               options.call_policy, true, false});
        if (!before) return std::unexpected(before.error());
        write("before.ir", ir::dump(*before->function));
    }
    if (debug.ir_after) write("after.ir", ir::dump(prepared));
    if (debug.timings) {
        const auto &d = *options.diagnostics;
        std::ostringstream out;
        out << dump_diagnostics(d.preparation) << "backend_lowering_ms=" << d.backend_lowering_ms
            << " backend_cache_hit=" << d.backend_cache_hit << '\n';
        write("timings.txt", out.str());
    }
    if (debug.regions) {
        std::ostringstream out;
        for (const auto &region : options.diagnostics->preparation.recording_regions)
            out << region.name << " nodes=" << region.nodes << " milliseconds=" << region.elapsed_ms << '\n';
        write("regions.txt", out.str());
    }
#ifdef RUNES_DEBUG_MSL
    if (debug.msl) {
        auto artifact = codegen::compile_msl(prepared, {.fast_math = options.fast_math});
        if (!artifact) return std::unexpected(artifact.error());
        write("kernel.metal", artifact->source);
    }
#endif
#ifdef RUNES_DEBUG_SPIRV
    if (debug.spirv) {
        auto artifact = codegen::compile_spirv(prepared, {.fast_math = options.fast_math,
                                                         .immutable_locals = options.spirv_immutable_locals});
        if (!artifact) return std::unexpected(artifact.error());
        write("kernel.spvasm", artifact->assembly);
        write("kernel.spv", {reinterpret_cast<const char *>(artifact->words.data()),
                             artifact->words.size() * sizeof(std::uint32_t)});
    }
#endif
    if (failure) return std::unexpected(*failure);
    return {};
}

DebugPrintBuffer::DebugPrintBuffer(const Device &device, const DebugOptions &debug) : _capacity{debug.print_capacity} {
    if (!_capacity) return;
    if (_capacity > std::numeric_limits<std::uint32_t>::max() / 2u)
        throw std::length_error{"debug_print capacity exceeds 32-bit index range"};
    _counter = device.create_buffer<std::uint32_t>(1);
    _rows = device.create_buffer<uint4>(2u * _capacity);
}
std::expected<void, Error> DebugPrintBuffer::reset() {
    if (!enabled()) return {};
    return _counter.upload_at(0, 0u);
}
std::expected<DebugPrintReport, Error> DebugPrintBuffer::read() const {
    DebugPrintReport result;
    if (!enabled()) return result;
    auto total = _counter.download_at(0);
    if (!total) return std::unexpected(total.error());
    if (*total == 0) return result;
    auto rows = _rows.download();
    if (!rows) return std::unexpected(rows.error());
    const auto count = std::min(_capacity, *total);
    result.dropped = *total - count;
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto &header = (*rows)[i * 2u].data;
        const auto flags = header[3];
        const Type type{static_cast<ScalarKind>((flags >> 4u) & 15u), static_cast<std::uint8_t>(flags & 15u)};
        if (type.lanes < 1 || type.lanes > 4)
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "invalid debug_print record"});
        std::ostringstream line;
        line << '(' << header[0] << ',' << header[1] << ',' << header[2] << ") line " << (flags >> 8u) << " = "
             << detail::format_debug_value(type, (*rows)[i * 2u + 1u].data.data());
        result.messages.push_back(line.str());
    }
    return result;
}
std::string DebugPrintReport::format() const {
    std::ostringstream text;
    for (const auto &message : messages) text << message << '\n';
    if (dropped) text << "debug_print dropped " << dropped << " messages\n";
    return text.str();
}
} // namespace runes
