#pragma once
#include <runes/ast/function.hpp>
#include "core/program_encoding.hpp"
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>

namespace runes::ast::detail {
// One cache per immutable graph inspection, never shared across preparations.
class FunctionHash {
    std::unordered_map<const Function *, std::uint64_t> memo;
    std::unordered_set<const Function *> active;

  public:
    std::uint64_t hash(const Function &function, unsigned depth = 0) {
        if (auto found = memo.find(&function); found != memo.end()) return found->second;
        if (depth > 64 || !active.insert(&function).second)
            throw std::invalid_argument{"recursive AST cannot be hashed"};
        std::uint64_t result = 14695981039346656037ull;
        auto byte = [&](std::uint8_t value) { result = (result ^ value) * 1099511628211ull; };
        runes::detail::ProgramEncoder encoder{byte};
        encoder.program(function);
        if (!function.tiles.nodes.empty()) {
            encoder.integer(function.tiles.group_size);
            encoder.integer(static_cast<std::uint64_t>(function.tiles.nodes.size()));
            for (const auto &node : function.tiles.nodes) {
                byte(static_cast<std::uint8_t>(node.op));
                encoder.type(node.element_type);
                encoder.integer(static_cast<std::uint64_t>(node.shape.size()));
                for (auto extent : node.shape) encoder.integer(extent);
                encoder.integer(static_cast<std::uint64_t>(node.operands.size()));
                for (auto operand : node.operands) encoder.integer(operand);
                encoder.integer(node.result);
                encoder.integer(node.parameter);
                encoder.integer(node.scalar);
                encoder.integer(node.base);
                encoder.integer(node.code);
                encoder.integer(node.group_size);
                encoder.integer(node.block);
                byte(node.fp16_storage);
            }
        }
        byte(function.callable);
        byte(static_cast<std::uint8_t>(function.derivative_origin));
        encoder.integer(static_cast<std::uint64_t>(function.formals.size()));
        for (const auto &formal : function.formals) {
            byte(static_cast<std::uint8_t>(formal.mode));
            encoder.type(formal.type);
            encoder.integer(formal.node);
            encoder.integer(formal.resource_parameter);
        }
        encoder.integer(static_cast<std::uint64_t>(function.return_types.size()));
        for (auto type : function.return_types) encoder.type(type);
        encoder.integer(static_cast<std::uint64_t>(function.captures.size()));
        for (const auto &capture : function.captures) encoder.integer(capture.parameter_index);
        encoder.integer(static_cast<std::uint64_t>(function.calls.size()));
        for (const auto &call : function.calls) {
            if (!call.callee) throw std::invalid_argument{"empty AST call target cannot be hashed"};
            if (call.policy) {
                encoder.integer(std::uint64_t{0x504f4c494359});
                byte(static_cast<std::uint8_t>(*call.policy));
            }
            encoder.integer(hash(*call.callee, depth + 1));
            encoder.integer(static_cast<std::uint64_t>(call.arguments.size()));
            for (const auto &argument : call.arguments) {
                byte(static_cast<std::uint8_t>(argument.mode));
                encoder.integer(argument.node);
                encoder.integer(argument.resource_parameter);
            }
            encoder.integer(static_cast<std::uint64_t>(call.results.size()));
            for (auto result : call.results) encoder.integer(result);
            encoder.integer(static_cast<std::uint64_t>(call.capture_parameters.size()));
            for (auto parameter : call.capture_parameters) encoder.integer(parameter);
        }
        encoder.integer(static_cast<std::uint64_t>(function.returns.size()));
        for (const auto &returned : function.returns) {
            encoder.integer(static_cast<std::uint64_t>(returned.values.size()));
            for (auto value : returned.values) encoder.integer(value);
        }
        for (const auto &block : function.blocks)
            for (const auto &statement : block.statements) {
                encoder.integer(statement.dispatch_selector);
                encoder.integer(statement.dispatch_tag);
            }
        active.erase(&function);
        memo.emplace(&function, result);
        return result;
    }
};
} // namespace runes::ast::detail
