#pragma once
#include <concepts>
#include <string_view>
#include <runes/core/program.hpp>

namespace runes::detail {
// Canonical bytes exclude object padding, source locations and device addresses.
template <typename ByteSink> struct ProgramEncoder {
    ByteSink &byte;
    template <std::unsigned_integral T> void integer(T value) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            byte(static_cast<std::uint8_t>(value));
            value >>= 8u;
        }
    }
    void string(std::string_view value) {
        integer(static_cast<std::uint64_t>(value.size()));
        for (const auto c : value) byte(static_cast<std::uint8_t>(c));
    }
    void layout(const DataLayout &value) {
        byte(static_cast<std::uint8_t>(value.kind));
        integer(static_cast<std::uint64_t>(value.size));
        integer(static_cast<std::uint64_t>(value.alignment));
        integer(static_cast<std::uint64_t>(value.scalar_count));
        byte(value.lanes);
        byte(value.columns);
        string(value.name);
        integer(static_cast<std::uint64_t>(value.extent));
        if (value.kind == DataKind::array) layout(*value.element);
        integer(static_cast<std::uint64_t>(value.fields.size()));
        for (const auto &field : value.fields) {
            string(field.name);
            integer(static_cast<std::uint64_t>(field.offset));
            layout(*field.type);
        }
    }
    void type(Type value) {
        byte(static_cast<std::uint8_t>(value.scalar));
        byte(value.lanes);
        byte(value.columns);
        byte(value.is_aggregate());
        if (value.aggregate) layout(*value.aggregate);
    }
    template <typename Function> void program(const Function &f, bool include_block_size = true) {
        integer(static_cast<std::uint64_t>(f.name.size()));
        for (const auto c : f.name) {
            byte(static_cast<std::uint8_t>(c));
        }
        byte(static_cast<std::uint8_t>(f.entry));
        byte(f.dimensions);
        if (include_block_size && f.entry == EntryKind::compute) {
            const auto block = f.effective_block_size();
            integer(block.x);
            integer(block.y);
            integer(block.z);
        }
        integer(f.entry_block);

        integer(static_cast<std::uint64_t>(f.parameters.size()));
        for (const auto &parameter : f.parameters) {
            byte(static_cast<std::uint8_t>(parameter.kind));
            type(parameter.element_type);
            byte(static_cast<std::uint8_t>(parameter.access));
            if (parameter.kind == ParameterKind::texture) integer(parameter.texture_count);
        }
        const auto allocations = [&](const auto &values) {
            integer(static_cast<std::uint64_t>(values.size()));
            for (const auto &allocation : values) {
                type(allocation.element_type);
                integer(allocation.count);
            }
        };
        allocations(f.private_allocations);
        allocations(f.shared_allocations);
        if (!f.tile_dots.empty()) {
            integer(std::uint64_t{0x54494c45444f54});
            integer(static_cast<std::uint64_t>(f.tile_dots.size()));
            for (const auto &dot : f.tile_dots) {
                integer(dot.shared_a);
                integer(dot.shared_b);
                integer(dot.private_output);
                integer(dot.m);
                integer(dot.n);
                integer(dot.k);
                integer(dot.group_size);
                byte(dot.fp16_inputs);
            }
        }

        if constexpr (requires { f.module; }) {
            if (!f.module.functions.empty()) {
                integer(std::uint64_t{0x4d4f44554c45});
                const auto ids = [&](const auto &values) {
                    integer(static_cast<std::uint64_t>(values.size()));
                    for (auto id : values) integer(id);
                };
                integer(static_cast<std::uint64_t>(f.module.functions.size()));
                for (const auto &fn : f.module.functions) {
                    integer(fn.entry_block);
                    integer(fn.value_count);
                    integer(fn.reference_count);
                    ids(fn.parameters);
                    ids(fn.resources);
                }
                integer(static_cast<std::uint64_t>(f.module.calls.size()));
                for (const auto &call : f.module.calls) {
                    integer(call.function);
                    ids(call.arguments);
                }
            }
        }
        integer(static_cast<std::uint64_t>(f.nodes.size()));
        for (const auto &node : f.nodes) {
            integer(node.id);
            byte(static_cast<std::uint8_t>(node.kind));
            type(node.type);
            byte(node.immutable);
            for (const auto operand : node.operands) {
                integer(operand);
            }
            for (const auto value : node.immediate) {
                integer(value);
            }
            integer(node.index);
            byte(static_cast<std::uint8_t>(node.unary));
            byte(static_cast<std::uint8_t>(node.binary));
            if (node.kind == decltype(node.kind)::intrinsic) {
                byte(static_cast<std::uint8_t>(node.intrinsic));
            }
        }
        integer(static_cast<std::uint64_t>(f.blocks.size()));
        for (const auto &block : f.blocks) {
            integer(block.id);
            integer(static_cast<std::uint64_t>(block.statements.size()));
            for (const auto &statement : block.statements) {
                byte(static_cast<std::uint8_t>(statement.kind));
                for (const auto operand : statement.operands) {
                    integer(operand);
                }
                integer(statement.body);
                integer(statement.else_body);
                integer(statement.index);
                integer(statement.byte_offset);
            }
        }
    }
};

template <typename Function, typename ByteSink> void encode_semantics(const Function &function, ByteSink &&byte) {
    ProgramEncoder{byte}.program(function);
}
} // namespace runes::detail
