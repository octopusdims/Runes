#include "pass.hpp"
#include <unordered_set>

namespace runes::ir::detail {
namespace {
struct WorkLimit {};
struct DepthLimit {};
struct Cell {
    std::uint32_t storage{}, index{};
    bool local{};
    bool operator==(const Cell &) const = default;
};
struct CellHash {
    std::size_t operator()(Cell cell) const noexcept {
        auto hash = (static_cast<std::uint64_t>(cell.storage) << 32u) | cell.index;
        if (cell.local) hash ^= 0x9e3779b97f4a7c15ull;
        return std::hash<std::uint64_t>{}(hash);
    }
};
struct LiveCells {
    bool all{};
    // With all=true these are dead exceptions; otherwise they are live cells.
    std::unordered_set<Cell, CellHash> exceptions;
    bool contains(Cell cell) const { return all != exceptions.contains(cell); }
    void read(Cell cell) {
        if (all)
            exceptions.erase(cell);
        else
            exceptions.insert(cell);
    }
    void overwrite(Cell cell) {
        if (all)
            exceptions.insert(cell);
        else
            exceptions.erase(cell);
    }
};
class PrivateStoreDCE {
    PassContext &context;
    Function &function;
    std::vector<bool> eligible;
    std::vector<std::uint64_t> visited;
    std::uint64_t epoch{};
    struct Position {
        BlockId block;
        std::size_t statement;
    };
    std::vector<Position> dead;

    bool retain_anchor(NodeId value) const {
        const auto kind = function.node(value).kind;
        return kind == NodeKind::atomic_fetch_add || kind == NodeKind::subgroup_sum ||
               kind == NodeKind::trace_closest || kind == NodeKind::trace_occluded;
    }

    void charge(std::size_t amount = 1) {
        if (!context.work.charge(amount)) throw WorkLimit{};
    }
    Cell cell(std::uint32_t allocation, NodeId index) const { return {allocation, function.node(index).immediate[0]}; }
    void access(std::uint32_t allocation, NodeId index, Type type, std::uint32_t offset = 0) {
        if (!eligible[allocation]) return;
        const auto &value = function.node(index);
        const auto &storage = function.private_allocations[allocation];
        if (offset || type != storage.element_type || value.kind != NodeKind::constant ||
            value.immediate[0] >= storage.count)
            eligible[allocation] = false;
    }
    bool inspect() {
        const auto &reachable = context.analyses.reachable_blocks(function);
        std::vector<unsigned> parents(function.blocks.size());
        std::vector<NodeId> pending;
        for (const auto &block : function.blocks) {
            if (!reachable[block.id]) continue;
            for (const auto &statement : block.statements) {
                charge();
                for (auto child : {statement.body, statement.else_body})
                    if (child != invalid_block && ++parents[child] != 1) return false;
                if (statement.kind == StatementKind::private_write)
                    access(statement.index, statement.operands[0], function.node(statement.operands[1]).type,
                           statement.byte_offset);
                if (statement.kind == StatementKind::tile_dot)
                    eligible[function.tile_dots[statement.index].private_output] = false;
                for (auto operand : statement.operands)
                    if (operand != invalid_node) pending.push_back(operand);
            }
        }
        ++epoch;
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            charge();
            if (visited[id] == epoch) continue;
            visited[id] = epoch;
            const auto &node = function.node(id);
            if (node.kind == NodeKind::private_read) access(node.index, node.operands[0], node.type);
            for (auto operand : node.operands)
                if (operand != invalid_node) pending.push_back(operand);
        }
        return true;
    }
    void reads(const Statement &statement, LiveCells &live) {
        std::vector<NodeId> pending;
        for (unsigned i = 0; i < statement.operands.size(); ++i) {
            if (i == 0 && (statement.kind == StatementKind::assign_local ||
                           statement.kind == StatementKind::declare_local || statement.kind == StatementKind::for_))
                continue;
            const auto operand = statement.operands[i];
            if (operand != invalid_node) pending.push_back(operand);
        }
        ++epoch;
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            charge();
            if (visited[id] == epoch) continue;
            visited[id] = epoch;
            const auto &node = function.node(id);
            if (node.kind == NodeKind::local) live.read({0, id, true});
            if (node.kind == NodeKind::subgroup_sum || node.kind == NodeKind::atomic_fetch_add) live = {.all = true};
            if (node.kind == NodeKind::private_read && eligible[node.index])
                live.read(cell(node.index, node.operands[0]));
            for (auto operand : node.operands)
                if (operand != invalid_node) pending.push_back(operand);
        }
    }
    LiveCells join(LiveCells a, LiveCells b) {
        charge(a.exceptions.size() + b.exceptions.size());
        if (!a.all && !b.all) {
            a.exceptions.insert(b.exceptions.begin(), b.exceptions.end());
            return a;
        }
        if (!a.all) std::swap(a, b);
        for (auto it = a.exceptions.begin(); it != a.exceptions.end();) {
            const bool keep = b.all ? b.exceptions.contains(*it) : !b.exceptions.contains(*it);
            if (keep)
                ++it;
            else
                it = a.exceptions.erase(it);
        }
        return a;
    }
    LiveCells block(BlockId id, LiveCells live, unsigned depth = 0) {
        if (id == invalid_block) return live;
        if (depth > 256) throw DepthLimit{};
        const auto &statements = function.block(id).statements;
        for (std::size_t i = statements.size(); i-- > 0;) {
            charge();
            const auto &statement = statements[i];
            switch (statement.kind) {
            case StatementKind::if_: {
                charge(live.exceptions.size());
                auto yes = block(statement.body, live, depth + 1);
                auto no = block(statement.else_body, std::move(live), depth + 1);
                live = join(std::move(yes), std::move(no));
                break;
            }
            case StatementKind::for_:
            case StatementKind::while_:
            case StatementKind::loop:
            case StatementKind::tile_dot:
                // Neither a backedge nor a native/fallback choice supplies an
                // overwrite proof. Optimize only the body's straight regions.
                (void)block(statement.body, {.all = true}, depth + 1);
                live = {.all = true};
                break;
            case StatementKind::call: // May read private operands and write back references.
            case StatementKind::barrier:
            case StatementKind::break_:
            case StatementKind::continue_:
                live = {.all = true};
                break;
            case StatementKind::return_:
                live = {};
                break;
            case StatementKind::private_write:
                if (eligible[statement.index]) {
                    const auto target = cell(statement.index, statement.operands[0]);
                    if (!live.contains(target) && !retain_anchor(statement.operands[1])) dead.push_back({id, i});
                    live.overwrite(target);
                }
                break;
            case StatementKind::assign_local: {
                const Cell target{0, statement.operands[0], true};
                if (!live.contains(target) && !retain_anchor(statement.operands[1])) dead.push_back({id, i});
                live.overwrite(target);
                break;
            }
            case StatementKind::declare_local:
                live.overwrite({0, statement.operands[0], true});
                break;
            default:
                break;
            }
            // Even a removed store still evaluates its RHS at this exact site.
            reads(statement, live);
        }
        return live;
    }

  public:
    explicit PrivateStoreDCE(PassContext &ctx)
        : context{ctx}, function{ctx.function}, eligible(function.private_allocations.size()),
          visited(function.nodes.size()) {
        for (std::size_t i = 0; i < eligible.size(); ++i) {
            const auto type = function.private_allocations[i].element_type;
            eligible[i] = !type.is_aggregate() && type.columns == 1 && type.lanes == 1;
        }
    }
    bool run() {
        if (!inspect()) {
            context.fallback("private-store-shared-region", false);
            return false;
        }
        (void)block(function.entry_block, {});
        // Commit only after the complete bounded proof. A partial traversal
        // never changes a store, even if it found locally promising candidates.
        for (const auto position : dead) {
            auto &statement = function.block(position.block).statements[position.statement];
            statement.kind = StatementKind::expression;
            statement.operands = {statement.operands[1], invalid_node, invalid_node, invalid_node};
            statement.index = statement.byte_offset = 0;
            ++context.statistics.private_writes_removed;
        }
        return !dead.empty();
    }
};
} // namespace
PassResult private_store_dce(PassContext &context) {
    try {
        return {.changed = PrivateStoreDCE{context}.run()};
    } catch (const WorkLimit &) {
        context.fallback("private-store-work-budget");
        return {.budget_exhausted = true};
    } catch (const DepthLimit &) {
        context.fallback("private-store-depth-limit", false);
        return {};
    }
}
} // namespace runes::ir::detail
