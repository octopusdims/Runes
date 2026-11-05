#include <runes/ast/tile.hpp>
#include <runes/ast/function.hpp>
#include <functional>
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace runes::tile {
namespace {
struct Unsupported {};
std::size_t size(const Shape &s) { return std::accumulate(s.begin(), s.end(), std::size_t{1}, std::multiplies<>{}); }
enum class Kind { numbers, loaded, matrix, positive, relu };
struct Symbol {
    Shape shape;
    Kind kind{Kind::numbers};
    std::vector<double> numbers;
    std::uint32_t parameter{~0u};
    bool half{};
};
std::size_t mapped(std::size_t flat, const Shape &source, const Shape &target) {
    std::size_t result = 0, stride = 1;
    for (auto d = target.size(); d-- > 0;) {
        const auto coordinate = flat % target[d];
        flat /= target[d];
        const auto distance = target.size() - d;
        const auto extent = source.size() >= distance ? source[source.size() - distance] : 1;
        if (extent != 1) result += coordinate * stride;
        stride *= extent;
    }
    return result;
}
bool all(const Symbol &s, double number) {
    return s.kind == Kind::numbers &&
           std::all_of(s.numbers.begin(), s.numbers.end(), [&](auto n) { return n == number; });
}
bool linear(const Symbol &s) {
    if (s.kind != Kind::numbers) return false;
    for (std::size_t i = 0; i < s.numbers.size(); ++i)
        if (s.numbers[i] != double(i)) return false;
    return true;
}
double binary(runes::BinaryOp op, double a, double b) {
    switch (op) {
    case runes::BinaryOp::add:
        return a + b;
    case runes::BinaryOp::subtract:
        return a - b;
    case runes::BinaryOp::multiply:
        return a * b;
    case runes::BinaryOp::divide:
        if (!b) throw Unsupported{};
        return a / b;
    case runes::BinaryOp::modulo:
        if (!b) throw Unsupported{};
        return std::fmod(a, b);
    case runes::BinaryOp::equal:
        return a == b;
    case runes::BinaryOp::not_equal:
        return a != b;
    case runes::BinaryOp::less:
        return a < b;
    case runes::BinaryOp::less_equal:
        return a <= b;
    case runes::BinaryOp::greater:
        return a > b;
    case runes::BinaryOp::greater_equal:
        return a >= b;
    case runes::BinaryOp::logical_and:
        return a && b;
    case runes::BinaryOp::logical_or:
        return a || b;
    default:
        throw Unsupported{};
    }
}
} // namespace
std::optional<NativeMatmul> recognize_native_matmul(const Function &tiles, const ast::Function &scalar) {
    try {
        std::unordered_map<ast::ExprId, ast::ExprId> initializers;
        std::size_t stores = 0;
        for (const auto &block : scalar.blocks)
            for (const auto &s : block.statements) {
                if (s.kind == ast::StatementKind::return_) throw Unsupported{};
                if (s.kind == ast::StatementKind::call || s.kind == ast::StatementKind::texture_write)
                    throw Unsupported{};
                if (s.kind == ast::StatementKind::declare_local) initializers[s.operands[0]] = s.operands[1];
                if (s.kind == ast::StatementKind::assign_local) initializers[s.operands[0]] = ast::invalid_expr;
                stores += s.kind == ast::StatementKind::buffer_write;
            }
        std::unordered_map<ast::ExprId, double> memo;
        std::function<double(ast::ExprId)> evaluate = [&](ast::ExprId id) -> double {
            if (memo.contains(id)) return memo.at(id);
            const auto &node = scalar.node(id);
            double value;
            if (node.kind == ast::ExpressionKind::constant)
                value = node.type.scalar == runes::ScalarKind::f32 ? double(std::bit_cast<float>(node.immediate[0]))
                        : node.type.scalar == runes::ScalarKind::i32
                            ? double(std::bit_cast<std::int32_t>(node.immediate[0]))
                            : double(node.immediate[0]);
            else if (node.kind == ast::ExpressionKind::threadgroup_id)
                value = 0; // The native plan dispatches one program.
            else if (node.kind == ast::ExpressionKind::local && initializers.contains(id) &&
                     initializers.at(id) != ast::invalid_expr)
                value = evaluate(initializers.at(id));
            else if (node.kind == ast::ExpressionKind::cast)
                value = evaluate(node.operands[0]);
            else if (node.kind == ast::ExpressionKind::binary)
                value = binary(node.binary, evaluate(node.operands[0]), evaluate(node.operands[1]));
            else
                throw Unsupported{};
            return memo[id] = value;
        };
        std::vector<Symbol> symbols;
        std::optional<NativeMatmul> plan;
        unsigned tile_stores = 0;
        for (const auto &node : tiles.nodes) {
            if (node.group_size != tiles.group_size) throw Unsupported{};
            if (node.block != scalar.entry_block) throw Unsupported{};
            Symbol result{.shape = node.shape};
            const auto operand = [&](unsigned i) -> const Symbol & { return symbols.at(node.operands.at(i)); };
            switch (node.op) {
            case Op::splat:
                result.numbers.assign(size(node.shape), evaluate(node.scalar));
                break;
            case Op::arange:
                result.numbers.resize(size(node.shape));
                std::iota(result.numbers.begin(), result.numbers.end(), double(node.code));
                break;
            case Op::reshape:
            case Op::local:
                result = operand(0);
                result.shape = node.shape;
                break;
            case Op::assign:
                symbols.at(node.operands[0]) = operand(1);
                continue;
            case Op::cast:
                throw Unsupported{};
            case Op::binary: {
                const auto op = static_cast<runes::BinaryOp>(node.code);
                const auto &a = operand(0), &b = operand(1);
                if ((op == runes::BinaryOp::greater && a.kind == Kind::matrix && all(b, 0)) ||
                    (op == runes::BinaryOp::less && b.kind == Kind::matrix && all(a, 0)))
                    result.kind = Kind::positive;
                else {
                    if (a.kind != Kind::numbers || b.kind != Kind::numbers) throw Unsupported{};
                    result.numbers.resize(size(node.shape));
                    for (std::size_t i = 0; i < result.numbers.size(); ++i)
                        result.numbers[i] = binary(op, a.numbers.at(mapped(i, a.shape, node.shape)),
                                                   b.numbers.at(mapped(i, b.shape, node.shape)));
                }
                break;
            }
            case Op::load:
                if (node.base != ast::invalid_expr) throw Unsupported{};
                if (operand(0).shape != node.shape || !linear(operand(0)) || !all(operand(1), 1)) throw Unsupported{};
                result.kind = Kind::loaded;
                result.parameter = node.parameter;
                result.half = node.fp16_storage;
                break;
            case Op::dot: {
                const auto &a = operand(0), &b = operand(1);
                if (plan || a.kind != Kind::loaded || b.kind != Kind::loaded || !a.half || !b.half ||
                    a.shape.size() != 2 || b.shape.size() != 2 || a.shape[1] != b.shape[0])
                    throw Unsupported{};
                plan = NativeMatmul{a.parameter, b.parameter, ~0u, a.shape[0], b.shape[1], a.shape[1]};
                result.kind = Kind::matrix;
                break;
            }
            case Op::select:
                if (operand(0).kind != Kind::positive || operand(1).kind != Kind::matrix || !all(operand(2), 0))
                    throw Unsupported{};
                result.kind = Kind::relu;
                break;
            case Op::store:
                if (node.base != ast::invalid_expr) throw Unsupported{};
                if (!plan || ++tile_stores != 1 || operand(0).shape != node.shape || !linear(operand(0)) ||
                    !all(operand(2), 1) || (operand(1).kind != Kind::matrix && operand(1).kind != Kind::relu) ||
                    node.shape != Shape{plan->m, plan->n})
                    throw Unsupported{};
                plan->output = node.parameter;
                plan->relu = operand(1).kind == Kind::relu;
                continue;
            default:
                throw Unsupported{};
            }
            if (node.result != symbols.size()) throw Unsupported{};
            symbols.push_back(std::move(result));
        }
        if (!plan || tile_stores != 1 || !tiles.group_size || stores != 0) return {};
        return plan;
    } catch (const Unsupported &) {
        return {};
    }
}
} // namespace runes::tile
