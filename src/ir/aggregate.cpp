#include <runes/ir/aggregate.hpp>
#include "reachable_blocks.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <unordered_map>

namespace runes::ir {
namespace {

std::vector<Type> leaves(Type type) {
    std::vector<Type> result;
    const auto visit = [&](auto &&self, Type value) -> void {
        if (value.is_aggregate()) {
            for (std::size_t i = 0; i < value.aggregate->member_count(); ++i)
                self(self, type_from_layout(value.aggregate->member_type(i)));
        } else {
            result.push_back(value);
        }
    };
    visit(visit, type);
    return result;
}

bool contains_aggregates(const Function &f) {
    return std::any_of(f.nodes.begin(), f.nodes.end(),
                       [](const auto &n) { return n.type.is_aggregate() || n.kind == NodeKind::aggregate_extract; });
}

class FunctionLowering {
    const Function &source;
    std::shared_ptr<Function> output;
    std::vector<std::vector<NodeId>> nodes;
    std::vector<bool> mapped;
    std::vector<std::vector<std::size_t>> anchors;
    std::vector<bool> reachable;

    NodeId append(Node n) {
        n.id = static_cast<NodeId>(output->nodes.size());
        output->nodes.push_back(std::move(n));
        return output->nodes.back().id;
    }

    NodeId zero(Type type, const SourceLocation &location) {
        Node n{.kind = NodeKind::constant, .type = type, .location = location};
        if (type.is_matrix()) {
            const auto column = zero(Type{type.scalar, type.lanes}, location);
            n.kind = NodeKind::construct;
            n.immediate[0] = type.columns;
            std::fill_n(n.operands.begin(), type.columns, column);
        }
        return append(std::move(n));
    }

    std::pair<std::size_t, std::size_t> member_range(Type type, std::size_t index) {
        std::size_t begin = 0;
        for (std::size_t i = 0; i < index; ++i)
            begin += leaves(type_from_layout(type.aggregate->member_type(i))).size();
        return {begin, leaves(type_from_layout(type.aggregate->member_type(index))).size()};
    }

    NodeId scalar_node(NodeId id) {
        if (id == invalid_node) return id;
        const auto &values = map_node(id);
        if (values.size() != 1) throw std::logic_error{"aggregate used by a primitive IR operation"};
        return values.front();
    }

    void emit(std::vector<Statement> &out, Statement s) { out.push_back(std::move(s)); }

    void snapshot(std::vector<Statement> &out, std::vector<NodeId> &values, const SourceLocation &location) {
        if (values.size() < 2) return;
        for (auto &value : values) {
            const auto saved =
                append(Node{.kind = NodeKind::local, .type = output->node(value).type, .location = location});
            emit(out, Statement{.kind = StatementKind::declare_local,
                                .operands = {saved, value, invalid_node, invalid_node},
                                .location = location});
            value = saved;
        }
    }

    void statement(std::vector<Statement> &out, Statement s) {
        if (s.kind == StatementKind::expression && s.operands[0] != invalid_node &&
            source.node(s.operands[0]).type.is_aggregate()) {
            for (const auto value : map_node(s.operands[0])) {
                auto leaf = s;
                leaf.operands[0] = value;
                emit(out, std::move(leaf));
            }
            return;
        }
        if (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local) {
            const auto targets = map_node(s.operands[0]);
            auto values = s.operands[1] == invalid_node ? std::vector<NodeId>(targets.size(), invalid_node)
                                                        : map_node(s.operands[1]);
            if (targets.size() != values.size()) throw std::logic_error{"aggregate assignment shape mismatch"};
            if (s.kind == StatementKind::assign_local) {
                // Read every source leaf before touching any destination. This
                // also handles overlapping references and nested self-copies.
                snapshot(out, values, s.location);
            }
            for (std::size_t i = 0; i < targets.size(); ++i) {
                auto leaf = s;
                leaf.operands[0] = targets[i];
                leaf.operands[1] = values[i];
                emit(out, std::move(leaf));
            }
            return;
        }
        for (auto &operand : s.operands) operand = scalar_node(operand);
        emit(out, std::move(s));
    }

  public:
    explicit FunctionLowering(const Function &f, bool discard_unreachable = false)
        : source{f}, output{std::make_shared<Function>(f)}, nodes(f.nodes.size()), mapped(f.nodes.size()),
          anchors(f.blocks.size()),
          reachable(discard_unreachable ? structurally_reachable_blocks(f) : std::vector<bool>{}) {
        output->nodes.clear();
    }

    const std::vector<NodeId> &map_node(NodeId id) {
        if (mapped.at(id)) return nodes[id];
        mapped[id] = true;
        const auto &n = source.node(id);
        auto &result = nodes[id];
        if (n.kind == NodeKind::aggregate_extract) {
            const auto &whole = map_node(n.operands[0]);
            const auto [begin, count] = member_range(source.node(n.operands[0]).type, n.index);
            result.assign(whole.begin() + begin, whole.begin() + begin + count);
        } else if (n.kind == NodeKind::aggregate_insert) {
            result = map_node(n.operands[0]);
            const auto &field = map_node(n.operands[1]);
            const auto [begin, count] = member_range(n.type, n.index);
            if (count != field.size()) throw std::logic_error{"aggregate insertion shape mismatch"};
            std::copy(field.begin(), field.end(), result.begin() + begin);
        } else if (n.type.is_aggregate()) {
            const auto fields = leaves(n.type);
            for (std::size_t i = 0; i < fields.size(); ++i) {
                if (n.kind == NodeKind::constant) {
                    result.push_back(zero(fields[i], n.location));
                    continue;
                }
                if (n.kind != NodeKind::local) throw std::logic_error{"unsupported aggregate IR operation"};
                auto leaf = n;
                leaf.type = fields[i];
                for (auto &operand : leaf.operands) operand = scalar_node(operand);
                result.push_back(append(std::move(leaf)));
            }
        } else {
            auto primitive = n;
            for (auto &operand : primitive.operands) operand = scalar_node(operand);
            result.push_back(append(std::move(primitive)));
        }
        return result;
    }

    std::shared_ptr<const Function> run() {
        for (const auto &n : source.nodes) (void)map_node(n.id);
        for (std::size_t i = 0; i < source.blocks.size(); ++i) {
            auto &block = output->blocks[i];
            block.statements.clear();
            if (!reachable.empty() && !reachable[i]) continue;
            for (const auto &s : source.blocks[i].statements) {
                anchors[i].push_back(block.statements.size());
                statement(block.statements, s);
            }
        }
        return output;
    }

    std::size_t anchor(BlockId block, std::size_t index) const { return anchors.at(block).at(index); }
};

class GraphLowering {
    std::unordered_map<const RecordedFunction *, std::shared_ptr<const RecordedFunction>> memo;

  public:
    std::shared_ptr<const RecordedFunction> run(const std::shared_ptr<const RecordedFunction> &source) {
        if (const auto found = memo.find(source.get()); found != memo.end()) return found->second;
        const auto has_aggregates = contains_aggregates(*source->body);
        bool changed = has_aggregates;
        std::vector<std::shared_ptr<const RecordedFunction>> callees;
        for (const auto &call : source->calls) {
            callees.push_back(run(call.callee));
            changed |= callees.back() != call.callee;
        }
        if (!changed) {
            memo.emplace(source.get(), source);
            return source;
        }
        auto result = std::make_shared<RecordedFunction>(*source);
        memo.emplace(source.get(), result);
        for (std::size_t i = 0; i < result->calls.size(); ++i) result->calls[i].callee = std::move(callees[i]);
        if (!has_aggregates) return result;
        FunctionLowering lowering{*source->body};
        result->body = lowering.run();
        result->formals.clear();
        for (const auto &formal : source->formals) {
            if (formal.mode == PassingMode::resource) {
                result->formals.push_back(formal);
                continue;
            }
            for (const auto node : lowering.map_node(formal.node))
                result->formals.push_back({formal.mode, result->body->node(node).type, node, 0});
        }
        result->return_types.clear();
        for (const auto type : source->return_types)
            for (const auto &leaf : leaves(type)) result->return_types.push_back(leaf);
        for (auto &call : result->calls) {
            call.statement = lowering.anchor(call.block, call.statement);
            std::vector<CallArgument> arguments;
            for (const auto &argument : call.arguments) {
                if (argument.mode == PassingMode::resource) {
                    arguments.push_back(argument);
                    continue;
                }
                for (const auto node : lowering.map_node(argument.node)) arguments.push_back({argument.mode, node, 0});
            }
            call.arguments = std::move(arguments);
            std::vector<NodeId> results;
            for (const auto node : call.results) {
                const auto &fields = lowering.map_node(node);
                results.insert(results.end(), fields.begin(), fields.end());
            }
            call.results = std::move(results);
        }
        for (auto &site : result->returns) {
            site.statement = lowering.anchor(site.block, site.statement);
            std::vector<NodeId> values;
            for (const auto value : site.values) {
                const auto &fields = lowering.map_node(value);
                values.insert(values.end(), fields.begin(), fields.end());
            }
            site.values = std::move(values);
        }
        for (auto &site : result->dispatch_cases) {
            site.statement = lowering.anchor(site.block, site.statement);
            site.selector = lowering.map_node(site.selector).front();
        }
        return result;
    }
};
} // namespace

bool has_aggregate_values(const Function &source) noexcept { return contains_aggregates(source); }

std::shared_ptr<const RecordedFunction> lower_aggregates(const std::shared_ptr<const RecordedFunction> &source) {
    return GraphLowering{}.run(source);
}

std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &source) {
    if (!contains_aggregates(*source)) return source;
    return FunctionLowering{*source, true}.run();
}

NodeId compose_aggregate(Type type, std::span<const NodeId> values, const std::function<NodeId(Node)> &append) {
    std::size_t index = 0;
    const auto compose = [&](auto &&self, Type type) -> NodeId {
        if (!type.is_aggregate()) {
            if (index >= values.size()) throw std::invalid_argument{"aggregate is missing a value"};
            return values[index++];
        }
        auto result = append(Node{.kind = NodeKind::constant, .type = type});
        for (std::size_t i = 0; i < type.aggregate->member_count(); ++i) {
            const auto field = self(self, type_from_layout(type.aggregate->member_type(i)));
            result = append(Node{.kind = NodeKind::aggregate_insert,
                                 .type = type,
                                 .operands = {result, field, invalid_node, invalid_node},
                                 .index = static_cast<std::uint32_t>(i)});
        }
        return result;
    };
    const auto result = compose(compose, type);
    if (index != values.size()) throw std::invalid_argument{"aggregate has too many values"};
    return result;
}

} // namespace runes::ir
