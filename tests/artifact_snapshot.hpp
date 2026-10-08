#pragma once

#include <runes/ir.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace runes::tests {
inline unsigned artifact_sequence{};
inline void artifact_snapshot(std::string_view suffix, std::string_view contents) {
    const auto *directory = std::getenv("RUNES_ARTIFACT_SNAPSHOT_DIR");
    if (!directory || !*directory) return;
    const auto path =
        std::filesystem::path{directory} / (std::to_string(artifact_sequence++) + "." + std::string{suffix});
    std::filesystem::create_directories(path.parent_path());
    if (std::filesystem::exists(path)) throw std::runtime_error("artifact snapshot already exists: " + path.string());
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
}

// Observe successful test results without changing recording, optimization or
// execution. Keep raw source locations; comparison may normalize only MSL's
// generated file:line comments, never graphics locations or other IR fields.
template <class T> void snapshot_result(const T &value) {
    if (!std::getenv("RUNES_ARTIFACT_SNAPSHOT_DIR")) return;
    if constexpr (requires { ir::dump(*value.function); }) {
        artifact_snapshot("ir", std::to_string(ir::stable_hash(*value.function)) + "\n" + ir::dump(*value.function));
    } else if constexpr (requires {
                             value.words;
                             value.assembly;
                             value.local_storage;
                         }) {
        std::ostringstream out;
        for (auto word : value.words) out << word << '\n';
        artifact_snapshot("spirv", out.str());
        out.str({});
        out << static_cast<unsigned>(value.entry) << ' ' << value.descriptor_set << ' ' << value.metadata_binding << ' '
            << value.vertices_binding.value_or(~0u) << ' ' << value.uses_float_atomic_add << ' '
            << value.uses_tile_matmul << '\n';
        for (auto id : value.local_size_specialization_ids) out << id << ' ';
        for (const auto &p : value.parameters)
            out << '\n'
                << p.binding << ' ' << static_cast<unsigned>(p.kind) << ' '
                << static_cast<unsigned>(p.element_type.scalar) << ' ' << static_cast<unsigned>(p.element_type.lanes)
                << ' ' << static_cast<unsigned>(p.element_type.columns) << ' ' << static_cast<unsigned>(p.access) << ' '
                << p.element_stride << ' ' << p.column_stride << ' ' << p.byte_boolean;
        const auto &s = value.local_storage;
        out << '\n'
            << s.supported << ' ' << s.enabled << ' ' << s.control_flow_fallback << ' ' << s.eligible << ' '
            << s.lowered << ' ' << s.retained << ' ' << s.mutable_locals << ' ' << s.function_variables;
        artifact_snapshot("reflection", out.str());
    } else if constexpr (requires {
                             value.source;
                             value.bindings;
                         }) {
        artifact_snapshot("msl", value.source);
        std::ostringstream out;
        out << value.bindings.metadata_buffer_slot << ' ' << value.bindings.uses_argument_buffer << ' '
            << value.uses_float_atomic_add << ' ' << value.uses_tile_matmul;
        for (const auto &p : value.bindings.parameters) out << '\n' << static_cast<unsigned>(p.kind) << ' ' << p.slot;
        artifact_snapshot("bindings", out.str());
    } else if constexpr (requires {
                             value.segments;
                             value.local_words;
                             value.continuation_word;
                         }) {
        std::ostringstream out;
        out << value.segments.size() << ' ' << value.local_words << ' ' << value.private_words << ' '
            << value.shared_words << ' ' << value.resumable << ' ' << value.continuation_word;
        artifact_snapshot("cpu-metadata", out.str());
        artifact_snapshot("llvm", value.generated_source);
    } else if constexpr (requires { value.generated_source(); }) {
        artifact_snapshot("generated", value.generated_source());
    }
}
} // namespace runes::tests
