#pragma once

#include <runes/core/program.hpp>
#include <runes/error.hpp>
#include <algorithm>
#include <bit>
#include <functional>
#include <limits>
#include <optional>
#include <span>

namespace runes::detail {

// Representation-independent operation contracts, instantiated privately by
// each representation. Neither AST nor IR needs to include the other layer.
template <typename Function, typename Node, typename Statement> struct ProgramRules {
    using NodeId = std::uint32_t;
    using NodeKind = decltype(Node::kind);
    using StatementKind = decltype(Statement::kind);
    static constexpr NodeId invalid_node = ~NodeId{0};
    static constexpr std::uint32_t invalid_block = ~std::uint32_t{0};

    static bool valid_layout(const DataLayout &layout, unsigned depth = 0) noexcept {
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        if (depth > 256 || layout.size == 0 || layout.size > limit || layout.alignment == 0 || layout.alignment > 16 ||
            (layout.alignment & (layout.alignment - 1)) != 0)
            return false;
        if (!layout.is_aggregate()) {
            if (layout.kind > DataKind::f32 || !layout.name.empty() || !layout.fields.empty() || layout.element ||
                layout.extent || layout.lanes < 1 || layout.lanes > 4 || layout.columns < 1 || layout.columns > 4)
                return false;
            if (layout.columns > 1 && (layout.kind != DataKind::f32 || layout.columns != layout.lanes)) return false;
            const auto stride = std::size_t(layout.lanes == 3 ? 4 : layout.lanes) * 4;
            return layout.size == stride * layout.columns && layout.alignment == (layout.columns > 1 ? 16 : stride) &&
                   layout.scalar_count == std::size_t(layout.lanes) * layout.columns;
        }
        if (layout.lanes != 1 || layout.columns != 1) return false;
        if (layout.kind == DataKind::array) {
            if (!layout.element || !layout.extent || !layout.fields.empty() || !layout.name.empty() ||
                !valid_layout(*layout.element, depth + 1) || layout.extent > limit / layout.element->size)
                return false;
            return layout.size == layout.element->size * layout.extent &&
                   layout.alignment == layout.element->alignment &&
                   layout.scalar_count == layout.element->scalar_count * layout.extent;
        }
        if (layout.element || layout.extent || layout.name.empty() ||
            (layout.fields.empty() && layout.name != "runes::Tuple"))
            return false;
        std::size_t size = 0, alignment = 4, components = 0;
        for (const auto &field : layout.fields) {
            if (!field.type || !valid_layout(*field.type, depth + 1)) return false;
            const auto &type = *field.type;
            alignment = std::max(alignment, type.alignment);
            if (size > limit - (type.alignment - 1)) return false;
            size = (size + type.alignment - 1) / type.alignment * type.alignment;
            if (field.offset != size || type.size > limit - size) return false;
            size += type.size;
            components += type.scalar_count;
        }
        if (size > limit - (alignment - 1)) return false;
        size = size ? (size + alignment - 1) / alignment * alignment : 4;
        return layout.size == size && layout.alignment == alignment && layout.scalar_count == components;
    }

    [[nodiscard]] static std::expected<void, Error> validate_node_types(const Function &f, const Node &node);
    [[nodiscard]] static std::expected<void, Error> validate_statement_types(const Function &f,
                                                                             const Statement &statement);
    static bool storage_has_fields(Type type);
    [[nodiscard]] static std::expected<void, Error> validate_resource_metadata(const Function &f);
    [[nodiscard]] static std::expected<void, Error> validate_node_resources(const Function &f, const Node &node);
    [[nodiscard]] static std::expected<void, Error> validate_statement_resources(const Function &f,
                                                                                 const Statement &stmt);

    [[nodiscard]] static constexpr bool valid_value_type(Type type) noexcept {
        if (type.is_aggregate()) {
            return type.scalar == ScalarKind::void_ && type.lanes == 1 && type.columns == 1 &&
                   type.aggregate->is_aggregate() && type.aggregate->size > 0 &&
                   type.aggregate->size <= std::numeric_limits<std::uint32_t>::max() && valid_layout(*type.aggregate);
        }
        if (type.is_void() || type.scalar > ScalarKind::f32 || type.lanes == 0u || type.lanes > 4u ||
            type.columns == 0u || type.columns > 4u) {
            return false;
        }
        if (type.columns == 1u) {
            return true;
        }
        return type.scalar == ScalarKind::f32 && type.lanes == type.columns && type.lanes >= 2u;
    }

    [[nodiscard]] static inline bool local_reference(const Function &f, NodeId id) {
        for (std::size_t depth = 0; id < f.nodes.size() && depth < f.nodes.size(); ++depth) {
            const auto &node = f.node(id);
            if (node.kind == NodeKind::local) return !node.immutable;
            if (node.kind != NodeKind::aggregate_extract) return false;
            id = node.operands[0];
        }
        return false;
    }

    [[nodiscard]] static constexpr bool is_scalar(Type type, ScalarKind scalar) noexcept {
        return type.scalar == scalar && type.is_scalar();
    }

    [[nodiscard]] static constexpr bool is_vector(Type type, ScalarKind scalar, std::uint8_t lanes) noexcept {
        return type.scalar == scalar && type.columns == 1u && type.lanes == lanes;
    }
};

} // namespace runes::detail

#include "program_node_rules.inl"
#include "program_statement_rules.inl"
#include "program_resource_rules.inl"
