#include "memory.hpp"
#include "control_flow.hpp"
#include "evaluation.hpp"
#include "trace.hpp"
#include <algorithm>
#include <cstring>

namespace runes::interpreter::detail {

[[nodiscard]] std::expected<Signal, Error> execute_statement(const ir::Statement &statement, LaneContext &context) {
    const auto &function = *context.function;
    switch (statement.kind) {
    case ir::StatementKind::declare_local: {
        Value value = zero(function.node(statement.operands[0]).type);
        if (statement.operands[1] != ir::invalid_node) {
            auto initial = evaluate(statement.operands[1], context);
            if (!initial) {
                return std::unexpected(initial.error());
            }
            value = *initial;
        }
        context.locals[statement.operands[0]] = value;
        if (context.trace) trace_value(context, statement.location, "declare", statement.operands[0], value);
        return Signal::none;
    }
    case ir::StatementKind::assign_local: {
        auto value = evaluate(statement.operands[1], context);
        if (!value) {
            return std::unexpected(value.error());
        }
        context.locals[statement.operands[0]] = *value;
        if (context.trace) trace_value(context, statement.location, "assign", statement.operands[0], *value);
        return Signal::none;
    }
    case ir::StatementKind::buffer_write: {
        auto index_value = evaluate(statement.operands[0], context);
        if (!index_value) {
            return std::unexpected(index_value.error());
        }
        auto value = evaluate(statement.operands[1], context);
        if (!value) {
            return std::unexpected(value.error());
        }
        auto &buffer = *context.bindings->at(statement.index).buffer;
        ir::Node synthetic{.id = statement.operands[1], .location = statement.location};
        auto index = checked_index(*index_value, buffer.count, synthetic);
        if (!index) {
            return std::unexpected(index.error());
        }
        if (context.trace) trace_value(context, statement.location, "buffer.write", statement.index, *value, &*index_value);
        std::scoped_lock lock{*buffer.mutex};
        std::memcpy(buffer.storage.data() + *index * buffer.element_size + statement.byte_offset, value->words.data(),
                    value->type.size_bytes());
        return Signal::none;
    }
    case ir::StatementKind::texture_write: {
        auto coordinate = evaluate(statement.operands[0], context);
        if (!coordinate) {
            return std::unexpected(coordinate.error());
        }
        auto value = evaluate(statement.operands[1], context);
        if (!value) {
            return std::unexpected(value.error());
        }
        auto &texture = *context.bindings->at(statement.index).texture;
        const auto x = coordinate->words[0];
        const auto y = coordinate->words[1];
        if (x >= texture.width || y >= texture.height) {
            return std::unexpected(Error{.code = ErrorCode::out_of_bounds,
                                         .message = "texture write is out of bounds",
                                         .location = statement.location});
        }
        const auto offset = (static_cast<std::size_t>(y) * texture.width + x) * sizeof(float4);
        if (context.trace) trace_value(context, statement.location, "texture.write", statement.index, *value, &*coordinate);
        std::scoped_lock lock{*texture.mutex};
        std::memcpy(texture.storage.data() + offset, value->words.data(), sizeof(float4));
        return Signal::none;
    }
    case ir::StatementKind::private_write:
    case ir::StatementKind::shared_write: {
        auto index_value = evaluate(statement.operands[0], context);
        if (!index_value) {
            return std::unexpected(index_value.error());
        }
        auto value = evaluate(statement.operands[1], context);
        if (!value) {
            return std::unexpected(value.error());
        }
        const auto index = static_cast<std::size_t>(as_u32(*index_value));
        const bool shared = statement.kind == ir::StatementKind::shared_write;
        auto &allocation = shared ? context.shared->allocations.at(statement.index)
                                  : context.private_memory.at(statement.index);
        if (index >= allocation.size()) {
            return std::unexpected(Error{.code = ErrorCode::out_of_bounds,
                                         .message = shared ? "threadgroup array write is out of bounds"
                                                           : "private array write is out of bounds",
                                         .location = statement.location});
        }
        allocation[index] = *value;
        if (context.trace) trace_value(context, statement.location, shared ? "shared.write" : "private.write",
                                       statement.index, *value, &*index_value);
        return Signal::none;
    }
    case ir::StatementKind::set_position:
    case ir::StatementKind::set_varying:
    case ir::StatementKind::set_color:
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "graphics statement cannot run in the compute interpreter",
                                     .location = statement.location});
    case ir::StatementKind::if_: {
        auto condition = evaluate(statement.operands[0], context);
        if (!condition) {
            return std::unexpected(condition.error());
        }
        if (context.trace) trace_branch(context, statement, as_bool(*condition));
        if (as_bool(*condition)) {
            return execute_block(statement.body, context);
        }
        if (statement.else_body != ir::invalid_block) {
            return execute_block(statement.else_body, context);
        }
        return Signal::none;
    }
    case ir::StatementKind::for_: {
        auto begin_value = evaluate(statement.operands[1], context);
        if (!begin_value) return std::unexpected(begin_value.error());
        context.locals[statement.operands[0]] = *begin_value;
        while (true) {
            auto counter = evaluate(statement.operands[0], context);
            auto end = evaluate(statement.operands[2], context);
            if (!counter) return std::unexpected(counter.error());
            if (!end) return std::unexpected(end.error());
            if (context.trace) trace_branch(context, statement, as_u32(*counter) < as_u32(*end));
            if (as_u32(*counter) >= as_u32(*end)) break;
            if (++context.loop_iterations > 1'000'000u) {
                return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                             .message = "interpreter loop iteration limit exceeded",
                                             .location = statement.location});
            }
            auto signal = execute_block(statement.body, context);
            if (!signal) {
                return std::unexpected(signal.error());
            }
            if (*signal == Signal::break_) {
                break;
            }
            if (*signal == Signal::return_) {
                return Signal::return_;
            }
            counter = evaluate(statement.operands[0], context);
            auto step = evaluate(statement.operands[3], context);
            if (!counter) return std::unexpected(counter.error());
            if (!step) return std::unexpected(step.error());
            context.locals[statement.operands[0]] =
                Value{.type = runes::type_of<std::uint32_t>(), .words = {as_u32(*counter) + as_u32(*step), 0u, 0u, 0u}};
        }
        return Signal::none;
    }
    case ir::StatementKind::while_:
    case ir::StatementKind::loop: {
        while (true) {
            if (statement.kind == ir::StatementKind::while_) {
                auto condition = evaluate(statement.operands[0], context);
                if (!condition) {
                    return std::unexpected(condition.error());
                }
                if (context.trace) trace_branch(context, statement, as_bool(*condition));
                if (!as_bool(*condition)) {
                    break;
                }
            }
            if (++context.loop_iterations > 1'000'000u) {
                return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                             .message = "interpreter loop iteration limit exceeded",
                                             .location = statement.location});
            }
            auto signal = execute_block(statement.body, context);
            if (!signal) {
                return std::unexpected(signal.error());
            }
            if (*signal == Signal::break_) {
                break;
            }
            if (*signal == Signal::return_) {
                return Signal::return_;
            }
        }
        return Signal::none;
    }
    case ir::StatementKind::break_:
        return Signal::break_;
    case ir::StatementKind::continue_:
        return Signal::continue_;
    case ir::StatementKind::return_:
        return Signal::return_;
    case ir::StatementKind::barrier:
        return Signal::none;
    case ir::StatementKind::call: {
        // Each acyclic definition owns a disjoint range of lane locals. Stage
        // all input values before exposing any updates to the caller.
        const auto &site = function.module.calls[statement.index];
        const auto &fn = function.module.functions[site.function];
        for (std::size_t i = 0; i < fn.parameters.size(); ++i) {
            auto id = fn.parameters[i];
            if (i < fn.value_count + fn.reference_count) {
                auto value = evaluate(site.arguments[i], context);
                if (!value) return std::unexpected(value.error());
                context.locals[id] = *value;
            } else {
                context.locals[id] = zero(function.node(id).type);
            }
        }
        auto result = execute_block(fn.entry_block, context);
        if (!result) return std::unexpected(result.error());
        for (auto i = fn.value_count; i < fn.parameters.size(); ++i)
            context.locals[site.arguments[i]] = context.locals[fn.parameters[i]];
        return Signal::none;
    }
    case ir::StatementKind::tile_dot:
        return execute_block(statement.body, context);
    case ir::StatementKind::expression: {
        if (function.node(statement.operands[0]).kind == ir::NodeKind::atomic_fetch_add)
            context.effects[statement.operands[0]].reset();
        auto value = evaluate(statement.operands[0], context);
        if (!value) {
            return std::unexpected(value.error());
        }
        return Signal::none;
    }
    }
    return Signal::none;
}

std::expected<Signal, Error> execute_block(ir::BlockId block_id, LaneContext &context, std::size_t begin,
                                           std::size_t end) {
    const auto &statements = context.function->block(block_id).statements;
    end = std::min(end, statements.size());
    for (auto i = begin; i < end; ++i) {
        auto signal = execute_statement(statements[i], context);
        if (!signal) {
            return std::unexpected(signal.error());
        }
        if (*signal != Signal::none) {
            return signal;
        }
    }
    return Signal::none;
}

std::expected<const ir::Statement *, Error> resume_lane(LaneContext &context, LaneContinuation &continuation) {
    auto &frames = continuation.frames;
    while (!frames.empty()) {
        auto &frame = frames.back();
        if (frame.loop) {
            const auto &loop = *frame.loop;
            bool active = true;
            if (loop.kind == ir::StatementKind::for_) {
                auto counter = evaluate(loop.operands[0], context);
                if (!counter) return std::unexpected(counter.error());
                if (frame.entered) {
                    auto step = evaluate(loop.operands[3], context);
                    if (!step) return std::unexpected(step.error());
                    counter->words[0] += as_u32(*step);
                    context.locals[loop.operands[0]] = *counter;
                }
                auto end = evaluate(loop.operands[2], context);
                if (!end) return std::unexpected(end.error());
                active = as_u32(*counter) < as_u32(*end);
            } else if (loop.kind == ir::StatementKind::while_) {
                auto condition = evaluate(loop.operands[0], context);
                if (!condition) return std::unexpected(condition.error());
                active = as_bool(*condition);
            }
            if (context.trace && loop.kind != ir::StatementKind::loop) trace_branch(context, loop, active);
            if (!active) {
                frames.pop_back();
                continue;
            }
            if (++context.loop_iterations > 1'000'000u)
                return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                             .message = "interpreter loop iteration limit exceeded",
                                             .location = loop.location});
            frame.entered = true;
            frames.push_back({.block = loop.body});
            continue;
        }
        const auto &statements = context.function->block(frame.block).statements;
        if (frame.next == statements.size()) {
            frames.pop_back();
            continue;
        }
        const auto &statement = statements[frame.next++];
        using S = ir::StatementKind;
        switch (statement.kind) {
        case S::barrier:
            return &statement;
        case S::if_: {
            auto condition = evaluate(statement.operands[0], context);
            if (!condition) return std::unexpected(condition.error());
            if (context.trace) trace_branch(context, statement, as_bool(*condition));
            const auto body = as_bool(*condition) ? statement.body : statement.else_body;
            if (body != ir::invalid_block) frames.push_back({.block = body});
            break;
        }
        case S::for_:
        case S::while_:
        case S::loop: {
            ContinuationFrame next{.loop = &statement};
            if (statement.kind == S::for_) {
                auto first = evaluate(statement.operands[1], context);
                if (!first) return std::unexpected(first.error());
                context.locals[statement.operands[0]] = *first;
            }
            frames.push_back(next);
            break;
        }
        case S::break_:
        case S::continue_:
            while (!frames.empty() && !frames.back().loop) frames.pop_back();
            if (frames.empty())
                return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                             .message = "loop exit has no enclosing loop",
                                             .location = statement.location});
            if (statement.kind == S::break_) frames.pop_back();
            break;
        case S::return_:
            frames.clear();
            break;
        default: {
            auto signal = execute_statement(statement, context);
            if (!signal) return std::unexpected(signal.error());
            break;
        }
        }
    }
    return nullptr;
}

} // namespace runes::interpreter::detail
