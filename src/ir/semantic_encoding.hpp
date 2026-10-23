#pragma once

#include <concepts>
#include <runes/ir.hpp>

namespace runes::ir::detail {

// Canonical semantic bytes shared by the structural hash and native cache keys.
// Never encode object padding, source locations, or host-dependent formatting.
template <typename ByteSink> void encode_semantics(const Function &f, ByteSink &&byte) {
    const auto integer = [&]<std::unsigned_integral T>(T value) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            byte(static_cast<std::uint8_t>(value));
            value >>= 8u;
        }
    };
    const auto string = [&](std::string_view value) {
        integer(static_cast<std::uint64_t>(value.size()));
        for (const auto c : value) byte(static_cast<std::uint8_t>(c));
    };
    const auto layout = [&](auto &&self, const DataLayout &value) -> void {
        byte(static_cast<std::uint8_t>(value.kind));
        integer(static_cast<std::uint64_t>(value.size));
        integer(static_cast<std::uint64_t>(value.alignment));
        integer(static_cast<std::uint64_t>(value.scalar_count));
        byte(value.lanes);
        byte(value.columns);
        string(value.name);
        integer(static_cast<std::uint64_t>(value.extent));
        if (value.kind == DataKind::array) self(self, *value.element);
        integer(static_cast<std::uint64_t>(value.fields.size()));
        for (const auto &field : value.fields) {
            string(field.name);
            integer(static_cast<std::uint64_t>(field.offset));
            self(self, *field.type);
        }
    };
    const auto type = [&](Type value) {
        byte(static_cast<std::uint8_t>(value.scalar));
        byte(value.lanes);
        byte(value.columns);
        byte(value.is_aggregate());
        if (value.aggregate) layout(layout, *value.aggregate);
    };
    integer(static_cast<std::uint64_t>(f.name.size()));
    for (const auto c : f.name) {
        byte(static_cast<std::uint8_t>(c));
    }
    byte(static_cast<std::uint8_t>(f.entry));
    byte(f.dimensions);
    integer(f.entry_block);

    integer(static_cast<std::uint64_t>(f.parameters.size()));
    for (const auto &parameter : f.parameters) {
        byte(static_cast<std::uint8_t>(parameter.kind));
        type(parameter.element_type);
        byte(static_cast<std::uint8_t>(parameter.access));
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
        if (node.kind == NodeKind::intrinsic) {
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

} // namespace runes::ir::detail
