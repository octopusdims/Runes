#pragma once

#include <runes/error.hpp>
#include <expected>
#include <optional>
#include <utility>
#include <vector>

namespace runes::detail {
using UniformityState = std::vector<std::uint8_t>;

inline void intersect_uniformity(UniformityState &left, const UniformityState &right) {
    for (std::size_t i = 0; i < left.size(); ++i) left[i] &= right[i];
}
inline void intersect_uniformity(std::optional<UniformityState> &left, const UniformityState &right) {
    if (left)
        intersect_uniformity(*left, right);
    else
        left = right;
}

struct UniformityFlow {
    UniformityState values;
    bool falls_through{true};
    bool converged{true};
    std::optional<UniformityState> breaks;
    std::optional<UniformityState> continues;
    bool divergent_break{};
    bool divergent_continue{};

    // Executable IR has no callable return state.
    static constexpr bool diverged_on_return() { return false; }
    void merge_returns(const UniformityFlow &) {}
};

// AST and IR supply value uniformity and their own statement semantics. The
// common structured control transfers operate on the same two-point lattice.
struct UniformityControl {
    static std::unexpected<Error> fail(const auto &statement, std::string message) {
        return std::unexpected(
            Error{.code = ErrorCode::divergent_barrier, .message = std::move(message), .location = statement.location});
    }

    static std::expected<void, Error> step(auto &validator, const auto &statement, auto &result,
                                           bool loop_has_barrier) {
        using Kind = decltype(statement.kind);
        switch (statement.kind) {
        case Kind::expression: {
            auto kind = validator._function.node(statement.operands[0]).kind;
            if (!result.converged && kind == decltype(kind)::subgroup_sum)
                return fail(statement, "subgroup collective requires provably workgroup-uniform control flow");
            break;
        }
        case Kind::barrier:
            if (!result.converged) return fail(statement, "threadgroup barrier requires provably uniform control flow");
            break;
        case Kind::tile_dot: {
            if (!result.converged) return fail(statement, "tile dot requires provably uniform control flow");
            auto fallback = validator.block(statement.body, result.values, result.converged, loop_has_barrier);
            if (!fallback) return std::unexpected(fallback.error());
            result.values = std::move(fallback->values);
            break;
        }
        case Kind::break_:
        case Kind::continue_: {
            const bool is_break = statement.kind == Kind::break_;
            if (loop_has_barrier && !result.converged)
                return fail(statement, is_break ? "divergent break may skip a synchronization or collective iteration"
                                                : "divergent continue may skip a synchronization or collective");
            auto &exit = is_break ? result.breaks : result.continues;
            auto &divergent = is_break ? result.divergent_break : result.divergent_continue;
            intersect_uniformity(exit, result.values);
            divergent |= !result.converged;
            result.falls_through = false;
            break;
        }
        case Kind::if_: {
            const bool converged = result.converged && validator.uniform(statement.operands[0], result.values);
            auto yes = validator.block(statement.body, result.values, converged, loop_has_barrier);
            if (!yes) return std::unexpected(yes.error());
            auto no = validator.block(statement.else_body, result.values, converged, loop_has_barrier);
            if (!no) return std::unexpected(no.error());
            if (yes->falls_through && no->falls_through) {
                result.values = std::move(yes->values);
                intersect_uniformity(result.values, no->values);
            } else if (yes->falls_through) {
                result.values = std::move(yes->values);
            } else if (no->falls_through) {
                result.values = std::move(no->values);
            }
            result.falls_through = yes->falls_through || no->falls_through;
            for (const auto *arm : {&*yes, &*no}) {
                result.converged &= !divergent_exit(*arm);
                if (arm->breaks) intersect_uniformity(result.breaks, *arm->breaks);
                if (arm->continues) intersect_uniformity(result.continues, *arm->continues);
                result.divergent_break |= arm->divergent_break;
                result.divergent_continue |= arm->divergent_continue;
                result.merge_returns(*arm);
            }
            break;
        }
        case Kind::for_:
        case Kind::while_:
        case Kind::loop: {
            auto body = loop(validator, statement, std::move(result.values), result.converged);
            if (!body) return std::unexpected(body.error());
            result.values = std::move(body->values);
            result.falls_through = body->falls_through;
            result.converged = body->converged;
            // The loop consumes its own break and continue exits.
            result.merge_returns(*body);
            break;
        }
        default:
            break;
        }
        return {};
    }

  private:
    static bool divergent_exit(const auto &flow) {
        return flow.divergent_break || flow.divergent_continue || flow.diverged_on_return();
    }

    static auto loop(auto &validator, const auto &statement, UniformityState entry, bool converged) {
        using Kind = decltype(statement.kind);
        const bool has_barrier = validator.contains_barrier(statement.body);
        const bool counted = statement.kind == Kind::for_;
        const auto counter = counted ? validator.place(statement.operands[0]) : 0u;
        if (counted)
            entry[counter] = static_cast<std::uint8_t>(converged && validator.uniform(statement.operands[1], entry));
        auto header = entry;
        bool divergent_iteration = false;
        for (;;) {
            auto body_input = header;
            bool body_converged = converged && !divergent_iteration;
            if (counted) {
                body_converged &= header[counter] && validator.uniform(statement.operands[2], header);
                body_input[counter] = static_cast<std::uint8_t>(body_converged);
            } else if (statement.kind == Kind::while_) {
                body_converged &= validator.uniform(statement.operands[0], header);
            }
            auto body = validator.block(statement.body, std::move(body_input), body_converged, has_barrier);
            if (!body) return body;
            // The fixed step preserves the counter's uniformity on each backedge.
            auto next = entry;
            if (body->falls_through) intersect_uniformity(next, body->values);
            if (body->continues) intersect_uniformity(next, *body->continues);
            const bool divergent = divergent_iteration || divergent_exit(*body);
            if (header == next && divergent_iteration == divergent) {
                const bool unconditional = statement.kind == Kind::loop;
                // An unconditional loop can only exit through a break.
                body->falls_through = !unconditional || body->breaks.has_value();
                body->values = std::move(next);
                if (body->breaks) {
                    if (unconditional)
                        body->values = std::move(*body->breaks);
                    else
                        intersect_uniformity(body->values, *body->breaks);
                }
                body->converged = converged && !body->diverged_on_return();
                return body;
            }
            // The two-point lattice only loses uniformity at loop headers.
            header = std::move(next);
            divergent_iteration = divergent;
        }
    }
};
} // namespace runes::detail
