#include "spirv_generator.hpp"
#include "ir/uniformity.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <stdexcept>

namespace runes::codegen::detail {

void SpirvGenerator::store(const std::string &p, const std::string &v) { body << "OpStore " << p << ' ' << v << '\n'; }

void SpirvGenerator::label(const std::string &l) {
    body << l << " = OpLabel\n";
    current_block = l;
    terminated = false;
}

void SpirvGenerator::branch(const std::string &l) {
    if (!terminated) body << "OpBranch " << l << '\n';
    terminated = true;
}

bool SpirvGenerator::speculatable(ir::NodeId node, std::size_t &cost) const {
    std::vector<ir::NodeId> pending{node};
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        const auto &n = f.node(id);
        using K = ir::NodeKind;
        if (n.kind == K::constant || n.kind == K::local) continue;
        if (++cost > selection_budget) return false;
        switch (n.kind) {
        case K::unary:
            if (n.type.scalar == S::f32 &&
                (options.fast_math || n.type.is_matrix() || n.unary != runes::UnaryOp::negate))
                return false;
            break;
        case K::binary:
            if (f.node(n.operands[0]).type.scalar == S::f32 || n.binary == runes::BinaryOp::divide ||
                n.binary == runes::BinaryOp::modulo)
                return false;
            break;
        case K::cast:
            if (f.node(n.operands[0]).type.scalar == S::f32) return false;
            break;
        case K::construct:
        case K::extract:
        case K::bitcast:
            break;
        default:
            return false;
        }
        for (auto operand : n.operands)
            if (operand != ir::invalid_node) pending.push_back(operand);
    }
    return true;
}

const ir::Statement *SpirvGenerator::selection_assignment(ir::BlockId block) const {
    const auto &statements = f.block(block).statements;
    // Bound speculation by counting snapshot
    // declarations and value operations per arm.
    if (statements.empty() || statements.size() > selection_budget) return nullptr;
    auto cost = statements.size();
    const auto &assignment = statements.back();
    if (assignment.kind != ir::StatementKind::assign_local || f.node(assignment.operands[0]).type.is_matrix() ||
        !speculatable(assignment.operands[1], cost))
        return nullptr;
    for (std::size_t i = 0; i + 1 < statements.size(); ++i) {
        const auto &s = statements[i];
        if (s.kind != ir::StatementKind::declare_local || !immutable_locals[s.operands[0]] ||
            !speculatable(s.operands[1], cost))
            return nullptr;
    }
    return &assignment;
}

bool SpirvGenerator::select_assignment(const ir::Statement &s, const std::string &condition) {
    const auto *yes = selection_assignment(s.body);
    if (!yes) return false;
    const bool has_else = s.else_body != ir::invalid_block && !f.block(s.else_body).statements.empty();
    const auto *no = has_else ? selection_assignment(s.else_body) : nullptr;
    if (has_else && (!no || no->operands[0] != yes->operands[0])) return false;

    // Only branch-local snapshots and one local assignment move here.
    // Resource reads/effects, integer division and other FP arithmetic retain
    // their control flow; both alternatives see the same incoming locals.
    auto incoming = [&](ir::BlockId block, const ir::Statement &assignment) {
        const auto &statements = f.block(block).statements;
        for (std::size_t i = 0; i + 1 < statements.size(); ++i) statement(statements[i]);
        return expression(assignment.operands[1]);
    };
    const auto y = incoming(s.body, *yes);
    const auto n = no ? incoming(s.else_body, *no) : expression(yes->operands[0]);
    const auto target = yes->operands[0];
    store(locals[target], value("OpSelect", f.node(target).type, condition + ' ' + y + ' ' + n));
    return true;
}

void SpirvGenerator::selection(const std::string &condition, const std::function<void()> &yes,
                               const std::function<void()> &no) {
    auto a = id(), merge = id();
    const auto b = no ? id() : merge;
    body << "OpSelectionMerge " << merge << " None\nOpBranchConditional " << condition << ' ' << a << ' ' << b << '\n';
    label(a);
    yes();
    branch(merge);
    if (no) {
        label(b);
        no();
        branch(merge);
    }
    label(merge);
}

void SpirvGenerator::block(ir::BlockId b) {
    for (auto &s : f.block(b).statements) {
        if (terminated) break;
        statement(s);
    }
}

// The generated loops use SSA induction values, so native matrix lowering
// adds no function variables or changes to the scalar/vector type system.
void SpirvGenerator::indexed_loop(const std::string &start, std::uint32_t end, std::uint32_t step,
                                  const std::function<void(const std::string &)> &emit) {
    const auto entry = current_block;
    const auto header = id(), begin = id(), cont = id(), merge = id(), index = id(), next_index = id();
    branch(header);
    label(header);
    const auto uint_type = type(u32);
    body << index << " = OpPhi " << uint_type << ' ' << start << ' ' << entry << ' ' << next_index << ' ' << cont
         << '\n';
    const auto condition = value("OpULessThan", boolean, index + ' ' + constant(end));
    body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional " << condition << ' ' << begin << ' '
         << merge << '\n';
    label(begin);
    emit(index);
    branch(cont);
    label(cont);
    body << next_index << " = OpIAdd " << uint_type << ' ' << index << ' ' << constant(step) << '\n';
    branch(header);
    label(merge);
}

std::string SpirvGenerator::matrix_pointer(const std::string &array, const std::string &element, bool half) {
    return result("OpAccessChain", pointer(half ? half_type : type(f32), "Workgroup"), array + ' ' + element);
}

void SpirvGenerator::matrix_barrier() {
    body << "OpControlBarrier " << constant(2) << ' ' << constant(2) << ' ' << constant(0x108) << '\n';
}

void SpirvGenerator::tile_dot(const ir::Statement &statement) {
    const auto &layout = matrices.layouts.at(statement.index);
    if (!layout) {
        block(statement.body);
        return;
    }
    const auto &dot = f.tile_dots[statement.index];
    const auto &mode = *options.native_tile_matmul;
    const auto lane = extract(u32, load({S::u32, 3}, local_id), 0);
    const auto fill = [&](const std::string &scratch, unsigned shared, std::uint32_t rows, std::uint32_t cols,
                          std::uint32_t padded_rows, std::uint32_t padded_cols) {
        indexed_loop(lane, padded_rows * padded_cols, dot.group_size, [&](const auto &index) {
            const auto row = value("OpUDiv", u32, index + ' ' + constant(padded_cols));
            const auto col = value("OpUMod", u32, index + ' ' + constant(padded_cols));
            const auto valid_row = value("OpULessThan", boolean, row + ' ' + constant(rows));
            const auto valid_col = value("OpULessThan", boolean, col + ' ' + constant(cols));
            const auto valid = value("OpLogicalAnd", boolean, valid_row + ' ' + valid_col);
            const auto destination = matrix_pointer(scratch, index, true);
            selection(
                valid,
                [&] {
                    const auto offset =
                        value("OpIAdd", u32, value("OpIMul", u32, row + ' ' + constant(cols)) + ' ' + col);
                    const auto source = load(f32, array_pointer(true, shared, offset));
                    store(destination, result("OpFConvert", half_type, source));
                },
                [&] { store(destination, zero(half_type)); });
        });
    };
    fill(matrix_a, dot.shared_a, dot.m, dot.k, layout->m, layout->k);
    fill(matrix_b, dot.shared_b, dot.k, dot.n, layout->k, layout->n);
    matrix_barrier();
    const auto subgroup = load(u32, subgroup_id);
    const auto columns = layout->n / mode.n;
    indexed_loop(subgroup, (layout->m / mode.m) * columns, dot.group_size / mode.subgroup_size, [&](const auto &tile) {
        const auto row =
            value("OpIMul", u32, value("OpUDiv", u32, tile + ' ' + constant(columns)) + ' ' + constant(mode.m));
        const auto col =
            value("OpIMul", u32, value("OpUMod", u32, tile + ' ' + constant(columns)) + ' ' + constant(mode.n));
        const auto a_base = value("OpIMul", u32, row + ' ' + constant(layout->k));
        const auto c_base = value("OpIAdd", u32, value("OpIMul", u32, row + ' ' + constant(layout->n)) + ' ' + col);
        const auto entry = current_block;
        const auto header = id(), begin = id(), cont = id(), merge = id();
        const auto k = id(), next_k = id(), acc = id(), next_acc = id();
        branch(header);
        label(header);
        body << k << " = OpPhi " << type(u32) << ' ' << constant(0) << ' ' << entry << ' ' << next_k << ' ' << cont
             << '\n';
        body << acc << " = OpPhi " << matrix_c_type << ' ' << matrix_zero << ' ' << entry << ' ' << next_acc << ' '
             << cont << '\n';
        const auto condition = value("OpULessThan", boolean, k + ' ' + constant(layout->k));
        body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional " << condition << ' ' << begin
             << ' ' << merge << '\n';
        label(begin);
        const auto a_index = value("OpIAdd", u32, a_base + ' ' + k);
        const auto b_index = value("OpIAdd", u32, value("OpIMul", u32, k + ' ' + constant(layout->n)) + ' ' + col);
        const auto av = result("OpCooperativeMatrixLoadKHR", matrix_a_type,
                               matrix_pointer(matrix_a, a_index, true) + ' ' + constant(0) + ' ' + constant(layout->k));
        const auto bv = result("OpCooperativeMatrixLoadKHR", matrix_b_type,
                               matrix_pointer(matrix_b, b_index, true) + ' ' + constant(0) + ' ' + constant(layout->n));
        body << next_acc << " = OpCooperativeMatrixMulAddKHR " << matrix_c_type << ' ' << av << ' ' << bv << ' ' << acc
             << '\n';
        branch(cont);
        label(cont);
        body << next_k << " = OpIAdd " << type(u32) << ' ' << k << ' ' << constant(mode.k) << '\n';
        branch(header);
        label(merge);
        const auto destination = matrix_pointer(matrix_output, c_base, false);
        body << "OpCooperativeMatrixStoreKHR " << destination << ' ' << acc << ' ' << constant(0) << ' '
             << constant(layout->n) << '\n';
    });
    matrix_barrier();
    indexed_loop(lane, dot.m * dot.n, dot.group_size, [&](const auto &index) {
        const auto row = value("OpUDiv", u32, index + ' ' + constant(dot.n));
        const auto col = value("OpUMod", u32, index + ' ' + constant(dot.n));
        const auto offset = value("OpIAdd", u32, value("OpIMul", u32, row + ' ' + constant(layout->n)) + ' ' + col);
        const auto slot = value("OpUDiv", u32, index + ' ' + constant(dot.group_size));
        store(array_pointer(false, dot.private_output, slot), load(f32, matrix_pointer(matrix_output, offset, false)));
    });
    matrix_barrier();
}

// Use value-in/value-out for Function locals. Reference aliases are folded
// into one formal by IR lowering. Take all inputs before the call and scatter
// the returned tuple afterwards, avoiding escaping pointers or alias rules.
void SpirvGenerator::emit_call(const ir::CallSite &site) {
    const auto &fn = f.module.functions.at(site.function);
    const auto &helper = helpers.at(site.function);
    auto operands = helper.name;
    for (std::size_t i = 0; i < fn.value_count + fn.reference_count; ++i)
        operands += ' ' + expression(site.arguments.at(i));
    const auto returned = result("OpFunctionCall", helper.return_type, operands);
    const auto outputs = fn.parameters.size() - fn.value_count;
    for (std::size_t k = 0; k < outputs; ++k) {
        const auto actual = site.arguments.at(fn.value_count + k);
        const auto field = outputs == 1 ? returned : extract(f.node(actual).type, returned, static_cast<unsigned>(k));
        store(locals.at(actual), field);
    }
}

void SpirvGenerator::emit_return() {
    const auto *fn = current_helper ? &f.module.functions[*current_helper] : nullptr;
    if (!fn || fn->parameters.size() == fn->value_count) {
        body << "OpReturn\n";
    } else {
        auto returned = expression(fn->parameters[fn->value_count]);
        if (fn->parameters.size() - fn->value_count > 1) {
            for (std::size_t i = fn->value_count + 1; i < fn->parameters.size(); ++i)
                returned += ' ' + expression(fn->parameters[i]);
            returned = result("OpCompositeConstruct", helpers[*current_helper].return_type, returned);
        }
        body << "OpReturnValue " << returned << '\n';
    }
    terminated = true;
}

void SpirvGenerator::statement(const ir::Statement &s) {
    using K = ir::StatementKind;
    switch (s.kind) {
    case K::declare_local:
        if (immutable_locals[s.operands[0]]) {
            // Evaluate exactly here, even when the initializer reads
            // mutable/resource storage. Never substitute its expression
            // tree at later uses: that would lose the snapshot semantics.
            immutable_values[s.operands[0]] = expression(s.operands[1]);
            break;
        }
        [[fallthrough]];
    case K::assign_local:
        store(locals.at(s.operands[0]),
              s.operands[1] == ir::invalid_node ? zero(type(f.node(s.operands[0]).type)) : expression(s.operands[1]));
        break;
    case K::buffer_write: {
        if (float_atomic_buffers.at(s.index)) {
            const auto index = expression(s.operands[0]);
            const auto operand = expression(s.operands[1]);
            store(float_pointer(args.at(s.index), index), operand);
            break;
        }
        const auto t = f.parameters[s.index].element_type;
        auto index =
            value("OpIMul", u32,
                  expression(s.operands[0]) + ' ' + constant(static_cast<std::uint32_t>(t.storage_scalar_count())));
        storage_write(f.node(s.operands[1]).type, args[s.index], add(index, s.byte_offset / 4),
                      expression(s.operands[1]));
        break;
    }
    case K::texture_write: {
        auto img = result("OpLoad", image_types[s.index], args[s.index]);
        auto coord = expression(s.operands[0]), v = expression(s.operands[1]);
        body << "OpImageWrite " << img << ' ' << coord << ' ' << v << '\n';
        break;
    }
    case K::private_write:
    case K::shared_write: {
        auto p = array_pointer(s.kind == K::shared_write, s.index, expression(s.operands[0]));
        store(p, expression(s.operands[1]));
        break;
    }
    case K::tile_dot:
        tile_dot(s);
        break;
    case K::if_: {
        auto c = expression(s.operands[0]);
        if (select_assignment(s, c)) break;
        std::function<void()> otherwise;
        if (s.else_body != ir::invalid_block && !f.block(s.else_body).statements.empty())
            otherwise = [&] { block(s.else_body); };
        selection(c, [&] { block(s.body); }, otherwise);
        break;
    }
    case K::for_:
    case K::while_:
    case K::loop: {
        const bool for_ = s.kind == K::for_;
        if (for_) store(locals[s.operands[0]], expression(s.operands[1]));
        auto header = id(), begin = id(), cont = id(), merge = id();
        branch(header);
        label(header);
        std::string condition = constant(1, boolean);
        if (for_)
            condition = value("OpULessThan", boolean, expression(s.operands[0]) + ' ' + expression(s.operands[2]));
        else if (s.kind == K::while_)
            condition = expression(s.operands[0]);
        body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional " << condition << ' ' << begin
             << ' ' << merge << '\n';
        loops.emplace_back(merge, cont);
        label(begin);
        block(s.body);
        branch(cont);
        label(cont);
        if (for_)
            store(locals[s.operands[0]],
                  value("OpIAdd", u32, expression(s.operands[0]) + ' ' + expression(s.operands[3])));
        branch(header);
        loops.pop_back();
        label(merge);
        break;
    }
    case K::break_:
        branch(loops.back().first);
        break;
    case K::continue_:
        branch(loops.back().second);
        break;
    case K::call:
        emit_call(f.module.calls.at(s.index));
        break;
    case K::return_:
        emit_return();
        break;
    case K::barrier:
        body << "OpControlBarrier " << constant(2) << ' ' << constant(2) << ' ' << constant(0x108) << '\n';
        break;
    case K::set_position:
        store(position, expression(s.operands[0]));
        break;
    case K::set_color:
        store(color, expression(s.operands[0]));
        break;
    case K::set_varying: {
        auto t = varying(s.index).type;
        store(varyings.at(s.index), cast(t, io_type(t), expression(s.operands[0])));
        break;
    }
    case K::expression: {
        const auto &n = f.node(s.operands[0]);
        if (n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded) {
            trace(n);
        } else if (n.kind == ir::NodeKind::subgroup_sum) {
            const auto operand = expression(n.operands[0]);
            store(locals[n.id], value("OpGroupNonUniformFAdd", f32, constant(3u) + " Reduce " + operand));
        } else if (n.kind == ir::NodeKind::atomic_fetch_add) {
            if (n.type == f32) {
                const auto index = expression(n.operands[0]);
                const auto operand = expression(n.operands[1]);
                const auto p = float_pointer(args.at(n.index), index);
                store(locals[n.id],
                      value("OpAtomicFAddEXT", f32, p + ' ' + constant(1) + ' ' + constant(0) + ' ' + operand));
                break;
            }
            auto p = word_pointer(args[n.index], expression(n.operands[0]));
            auto operand = expression(n.operands[1]);
            if (n.type.scalar == S::i32) operand = value("OpBitcast", u32, operand);
            auto v = value("OpAtomicIAdd", u32, p + ' ' + constant(1) + ' ' + constant(0) + ' ' + operand);
            if (n.type.scalar == S::i32) v = value("OpBitcast", i32, v);
            store(locals[n.id], v);
        } else
            (void)expression(s.operands[0]);
        break;
    }
    }
}

} // namespace runes::codegen::detail
