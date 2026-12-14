#include "lowering.hpp"
#include "compiler.hpp"
#include "ir/uniformity.hpp"
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/Module.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace runes::cpu::detail {
namespace {
using Values = std::vector<llvm::Value *>;
using Kind = runes::ScalarKind;
bool stored_effect(ir::NodeKind kind) {
    return kind == ir::NodeKind::atomic_fetch_add || kind == ir::NodeKind::trace_closest ||
           kind == ir::NodeKind::trace_occluded;
}
unsigned storage_words(const ir::Node &node) {
    return node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded
               ? 6u
               : node.type.scalar_count();
}

struct Lowering {
    const ir::Function &source;
    llvm::LLVMContext &context;
    llvm::Module &module;
    llvm::IRBuilder<> b;
    llvm::Function *function{};
    llvm::Value *invocation{};
    std::unordered_map<ir::NodeId, Values> memo;
    std::vector<Values> locals;
    std::vector<std::vector<ir::NodeId>> frame_locals;
    std::vector<llvm::Function *> callees;
    std::vector<std::size_t> offsets, private_offsets, shared_offsets;
    std::vector<std::pair<llvm::BasicBlock *, llvm::BasicBlock *>> loops;
    llvm::Value *iterations{};
    std::size_t local_words{}, private_words{}, shared_words{};
    llvm::Value *private_base{};
    bool stack_private{};
    bool persistent{};
    bool resumable{};
    bool simd{};
    unsigned width{1};
    llvm::Value *lane_ids{}, *active_mask{}, *alive_mask{};
    struct VectorLoop {
        llvm::Value *live, *running;
    };
    std::vector<VectorLoop> vector_loops;
    std::vector<llvm::MDNode *> alias_scopes, noalias_scopes;
    std::vector<unsigned> resource_scopes;
    std::vector<const FrozenBuffer *> frozen_buffers;
    std::vector<llvm::GlobalVariable *> frozen_globals;
    std::vector<std::vector<std::optional<std::uint32_t>>> frozen_words;
    std::string entry_prefix;
    std::size_t iteration_word{}, continuation_word{};
    llvm::Value *continuation{};
    llvm::SwitchInst *resume_switch{};
    unsigned next_continuation{1};

    Lowering(const ir::Function &s, llvm::LLVMContext &c, llvm::Module &m, std::span<const FrozenBuffer> frozen,
             std::string_view prefix, unsigned vector_width)
        : source(s), context(c), module(m), b(c), locals(s.nodes.size()), offsets(s.nodes.size()),
          frozen_buffers(s.parameters.size()), frozen_globals(s.parameters.size()), frozen_words(s.parameters.size()),
          entry_prefix(prefix) {
        width = vector_width;
        simd = width > 1;
        for (const auto &buffer : frozen) {
            const auto type = source.parameters.at(buffer.binding).element_type;
            std::vector<std::byte> normalized(buffer.bytes.size(), std::byte{});
            // Only semantic components enter constants; all record and vector
            // padding is deterministic even when host padding was unspecified.
            for (std::size_t i = 0; i < buffer.count; ++i)
                for (std::size_t component = 0; component < type.scalar_count(); ++component) {
                    const auto offset = i * buffer.stride + runes::component_layout(type, component).offset;
                    std::memcpy(normalized.data() + offset, buffer.bytes.data() + offset, sizeof(std::uint32_t));
                }
            const llvm::ArrayRef<std::uint8_t> bytes{reinterpret_cast<const std::uint8_t *>(normalized.data()),
                                                     normalized.size()};
            auto *value = llvm::ConstantDataArray::get(context, bytes);
            auto *global = new llvm::GlobalVariable(module, value->getType(), true, llvm::GlobalValue::PrivateLinkage,
                                                    value, "runes_cpu_capture_" + std::to_string(buffer.binding));
            global->setAlignment(llvm::Align(16));
            global->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
            frozen_buffers.at(buffer.binding) = &buffer;
            frozen_globals.at(buffer.binding) = global;
            auto &words = frozen_words.at(buffer.binding);
            for (std::size_t component = 0; component < type.scalar_count(); ++component) {
                const auto offset = runes::component_layout(type, component).offset;
                std::uint32_t value;
                std::memcpy(&value, buffer.bytes.data() + offset, sizeof(value));
                bool constant = true;
                for (std::size_t i = 1; i < buffer.count && constant; ++i) {
                    std::uint32_t next;
                    std::memcpy(&next, buffer.bytes.data() + i * buffer.stride + offset, sizeof(next));
                    constant = next == value;
                }
                words.push_back(constant ? std::optional{value} : std::nullopt);
            }
        }
        llvm::MDBuilder metadata(context);
        auto *domain = metadata.createAnonymousAliasScopeDomain("runes.cpu.storage");
        std::vector<llvm::MDNode *> scopes{
            metadata.createAnonymousAliasScope(domain, "invocation metadata"),
            metadata.createAnonymousAliasScope(domain, "runtime scratch and math state")};
        std::vector<runes::Type> types;
        for (const auto &parameter : source.parameters) {
            auto found = std::find(types.begin(), types.end(), parameter.element_type);
            if (found == types.end()) {
                types.push_back(parameter.element_type);
                scopes.push_back(metadata.createAnonymousAliasScope(domain, "validated resource type " +
                                                                                std::to_string(types.size())));
                resource_scopes.push_back(static_cast<unsigned>(scopes.size() - 1));
            } else
                resource_scopes.push_back(static_cast<unsigned>(found - types.begin()) + 2u);
        }
        for (unsigned i = 0; i < scopes.size(); ++i) {
            alias_scopes.push_back(llvm::MDNode::get(context, {scopes[i]}));
            std::vector<llvm::Metadata *> others;
            for (unsigned j = 0; j < scopes.size(); ++j)
                if (i != j) others.push_back(scopes[j]);
            noalias_scopes.push_back(llvm::MDNode::get(context, others));
        }
        resumable = ir::detail::has_nested_barriers(source);
        persistent = resumable;
        for (const auto &statement : source.block(source.entry_block).statements)
            persistent |= statement.kind == ir::StatementKind::barrier;
        partition_locals();
        if (persistent) iteration_word = local_words++; // per-lane loop budget survives barriers
        if (resumable) continuation_word = local_words++;
        for (const auto &allocation : source.private_allocations) {
            private_offsets.push_back(private_words);
            private_words += allocation.count * allocation.element_type.scalar_count();
        }
        for (const auto &allocation : source.shared_allocations) {
            shared_offsets.push_back(shared_words);
            shared_words += allocation.count * allocation.element_type.scalar_count();
        }
    }
    // IDs are shared across the module, native storage is not. A barrier
    // resumes only the entry frame, so never reserve per-lane scratch for
    // temporaries belonging to one of the device functions.
    void partition_locals() {
        const auto &functions = source.module.functions;
        frame_locals.resize(functions.size() + 1);
        std::vector<std::size_t> owners;
        if (!functions.empty()) {
            owners.resize(source.nodes.size());
            for (std::size_t i = 0; i < functions.size(); ++i) {
                const auto &fn = functions[i];
                for (auto id : fn.parameters) owners.at(id) = i + 1;
                auto visit = [&](auto &self, ir::BlockId block_id) -> void {
                    for (const auto &s : source.block(block_id).statements) {
                        using S = ir::StatementKind;
                        if (s.kind == S::declare_local || s.kind == S::for_ || s.kind == S::expression)
                            owners.at(s.operands[0]) = i + 1;
                        if (s.body != ir::invalid_block) self(self, s.body);
                        if (s.else_body != ir::invalid_block) self(self, s.else_body);
                    }
                };
                visit(visit, fn.entry_block);
            }
        }
        for (const auto &node : source.nodes) {
            if (node.kind != ir::NodeKind::local && !stored_effect(node.kind)) continue;
            auto frame = owners.empty() ? 0 : owners[node.id];
            frame_locals[frame].push_back(node.id);
            if (!frame) {
                offsets[node.id] = local_words;
                local_words += storage_words(node);
            }
        }
    }
    llvm::Type *scalar(Kind kind) {
        llvm::Type *type = kind == Kind::f32 ? b.getFloatTy() : kind == Kind::bool_ ? b.getInt1Ty() : b.getInt32Ty();
        return simd ? llvm::FixedVectorType::get(type, width) : type;
    }
    llvm::Value *splat(llvm::Value *v) { return simd ? b.CreateVectorSplat(width, v) : v; }
    llvm::Constant *integer(std::uint32_t v) { return llvm::ConstantInt::get(scalar(Kind::u32), v); }
    llvm::Value *mask() { return b.CreateLoad(scalar(Kind::bool_), active_mask); }
    llvm::Value *lane_indices() {
        std::vector<llvm::Constant *> lanes;
        for (unsigned lane = 0; lane < width; ++lane) lanes.push_back(b.getInt32(lane));
        return llvm::ConstantVector::get(lanes);
    }
    llvm::Value *mask_bits() { return b.CreateZExt(b.CreateBitCast(mask(), b.getIntNTy(width)), b.getInt32Ty()); }
    template <class T> T *memory(T *instruction, unsigned scope) {
        instruction->setMetadata(llvm::LLVMContext::MD_alias_scope, alias_scopes.at(scope));
        instruction->setMetadata(llvm::LLVMContext::MD_noalias, noalias_scopes.at(scope));
        return instruction;
    }
    llvm::Value *field(std::size_t offset, llvm::Type *type) {
        return memory(b.CreateLoad(type, b.CreateGEP(b.getInt8Ty(), invocation, b.getInt64(offset))), 0);
    }
    llvm::Value *pointer_field(std::size_t offset) { return field(offset, b.getPtrTy()); }
    llvm::Value *word(llvm::Value *base, llvm::Value *index) { return b.CreateGEP(b.getInt32Ty(), base, index); }
    llvm::Value *from_word(llvm::Value *value, Kind kind) {
        if (kind == Kind::f32) return b.CreateBitCast(value, scalar(Kind::f32));
        if (kind == Kind::bool_) return b.CreateICmpNE(value, integer(0));
        return value;
    }
    llvm::Value *to_word(llvm::Value *value) {
        if (value->getType()->getScalarType()->isFloatTy()) return b.CreateBitCast(value, scalar(Kind::u32));
        if (value->getType()->getScalarType()->isIntegerTy(1)) return b.CreateZExt(value, scalar(Kind::u32));
        return value;
    }
    void guard(llvm::Value *valid, unsigned status = 1) {
        if (simd && valid->getType()->isVectorTy())
            valid = b.CreateAndReduce(b.CreateSelect(mask(), valid, llvm::Constant::getAllOnesValue(valid->getType())));
        auto *ok = llvm::BasicBlock::Create(context, "valid", function);
        auto *bad = llvm::BasicBlock::Create(context, "invalid", function);
        // Invalid bindings and exhausted loop budgets are exceptional exits.
        b.CreateCondBr(valid, ok, bad, llvm::MDBuilder(context).createBranchWeights(4096, 1));
        b.SetInsertPoint(bad);
        // A failing callee has already recorded the original fault in status.
        if (status) b.CreateStore(b.getInt32(status), pointer_field(offsetof(Invocation, status)));
        if (function->getReturnType()->isVoidTy())
            b.CreateRetVoid();
        else
            b.CreateRet(llvm::Constant::getNullValue(function->getReturnType()));
        b.SetInsertPoint(ok);
    }
    void check_status() {
        auto *status = b.CreateLoad(b.getInt32Ty(), pointer_field(offsetof(Invocation, status)));
        guard(b.CreateICmpEQ(status, b.getInt32(0)), 0);
    }
    llvm::Value *binding_word(std::size_t member, unsigned index) {
        if (const auto *frozen = frozen_buffers.at(index)) {
            if (member == offsetof(Invocation, counts)) return b.getInt64(frozen->count);
            if (member == offsetof(Invocation, strides)) return b.getInt64(frozen->stride);
        }
        return memory(
            b.CreateLoad(b.getInt64Ty(), b.CreateGEP(b.getInt64Ty(), pointer_field(member), b.getInt64(index))), 0);
    }
    llvm::Value *buffer(unsigned binding, llvm::Value *index, bool checked = true, std::uint32_t offset = 0) {
        llvm::Type *wide_type = b.getInt64Ty();
        if (simd) wide_type = llvm::FixedVectorType::get(wide_type, width);
        auto *wide = b.CreateZExt(index, wide_type);
        if (checked) guard(b.CreateICmpULT(wide, splat(binding_word(offsetof(Invocation, counts), binding))));
        llvm::Value *base = frozen_globals.at(binding);
        if (!base) {
            auto *table = pointer_field(offsetof(Invocation, buffers));
            base = memory(b.CreateLoad(b.getPtrTy(), b.CreateGEP(b.getPtrTy(), table, b.getInt64(binding))), 0);
        }
        auto *stride = binding_word(offsetof(Invocation, strides), binding);
        return b.CreateGEP(b.getInt8Ty(), base,
                           b.CreateAdd(b.CreateMul(wide, splat(stride)), splat(b.getInt64(offset))));
    }
    llvm::Value *array(bool shared, unsigned allocation, llvm::Value *index) {
        const auto &a = (shared ? source.shared_allocations : source.private_allocations).at(allocation);
        guard(b.CreateICmpULT(index, b.getInt32(a.count)));
        const auto offset = (shared ? shared_offsets : private_offsets).at(allocation);
        auto *address = b.CreateAdd(b.getInt64(offset), b.CreateMul(b.CreateZExt(index, b.getInt64Ty()),
                                                                    b.getInt64(a.element_type.scalar_count())));
        return word(shared ? pointer_field(offsetof(Invocation, shared_memory)) : private_base, address);
    }
    llvm::Value *texture(unsigned binding, const Values &xy) {
        if (simd) {
            auto *wide = llvm::FixedVectorType::get(b.getInt64Ty(), width);
            auto *x = b.CreateZExt(xy[0], wide), *y = b.CreateZExt(xy[1], wide);
            auto *width = splat(binding_word(offsetof(Invocation, counts), binding));
            auto *height = splat(binding_word(offsetof(Invocation, strides), binding));
            guard(b.CreateAnd(b.CreateICmpULT(x, width), b.CreateICmpULT(y, height)));
            auto *base =
                b.CreateLoad(b.getPtrTy(), b.CreateGEP(b.getPtrTy(), pointer_field(offsetof(Invocation, buffers)),
                                                       b.getInt64(binding)));
            return b.CreateGEP(b.getFloatTy(), base,
                               b.CreateMul(b.CreateAdd(b.CreateMul(y, width), x), splat(b.getInt64(4))));
        }
        auto *x = b.CreateZExt(xy[0], b.getInt64Ty()), *y = b.CreateZExt(xy[1], b.getInt64Ty());
        auto *width = binding_word(offsetof(Invocation, counts), binding);
        auto *height = binding_word(offsetof(Invocation, strides), binding);
        guard(b.CreateAnd(b.CreateICmpULT(x, width), b.CreateICmpULT(y, height)));
        auto *table = pointer_field(offsetof(Invocation, buffers));
        auto *base = memory(b.CreateLoad(b.getPtrTy(), b.CreateGEP(b.getPtrTy(), table, b.getInt64(binding))), 0);
        return b.CreateGEP(b.getFloatTy(), base, b.CreateMul(b.CreateAdd(b.CreateMul(y, width), x), b.getInt64(4)));
    }
    Values load_words(llvm::Value *address, runes::Type type, bool padded = false, bool host_bool = false,
                      unsigned scope = 1) {
        Values result;
        if (simd) {
            for (unsigned col = 0; col < type.columns; ++col)
                for (unsigned row = 0; row < type.lanes; ++row) {
                    auto offset = col * (padded ? type.column_stride() : type.lanes) + row;
                    auto *element = host_bool ? b.getInt8Ty() : b.getInt32Ty();
                    auto *ptrs = b.CreateGEP(element, address, b.getInt64(offset));
                    auto *type_v = llvm::FixedVectorType::get(element, width);
                    auto *v = memory(b.CreateMaskedGather(type_v, ptrs, llvm::Align(host_bool ? 1 : 4), mask(),
                                                          llvm::Constant::getNullValue(type_v)),
                                     scope);
                    result.push_back(host_bool ? b.CreateICmpNE(v, llvm::Constant::getNullValue(type_v))
                                               : from_word(v, type.scalar));
                }
            return result;
        }
        for (unsigned col = 0; col < type.columns; ++col)
            for (unsigned row = 0; row < type.lanes; ++row) {
                auto index = col * (padded ? type.column_stride() : type.lanes) + row;
                if (host_bool) {
                    auto *v = memory(
                        b.CreateLoad(b.getInt8Ty(), b.CreateGEP(b.getInt8Ty(), address, b.getInt64(index))), scope);
                    result.push_back(b.CreateICmpNE(v, b.getInt8(0)));
                } else
                    result.push_back(from_word(
                        memory(b.CreateLoad(b.getInt32Ty(), word(address, b.getInt64(index))), scope), type.scalar));
            }
        return result;
    }
    void store_words(llvm::Value *address, runes::Type type, const Values &values, bool padded = false,
                     unsigned scope = 1) {
        if (simd) {
            for (unsigned col = 0; col < type.columns; ++col)
                for (unsigned row = 0; row < type.lanes; ++row) {
                    auto offset = col * (padded ? type.column_stride() : type.lanes) + row;
                    memory(b.CreateMaskedScatter(to_word(values[col * type.lanes + row]),
                                                 word(address, b.getInt64(offset)), llvm::Align(4), mask()),
                           scope);
                }
            return;
        }
        for (unsigned col = 0; col < type.columns; ++col)
            for (unsigned row = 0; row < type.lanes; ++row) {
                auto index = col * (padded ? type.column_stride() : type.lanes) + row;
                memory(b.CreateStore(to_word(values[col * type.lanes + row]), word(address, b.getInt64(index))), scope);
            }
    }
    Values local(ir::NodeId id) {
        Values result;
        for (auto *address : locals.at(id))
            result.push_back(b.CreateLoad(scalar(source.node(id).type.scalar), address));
        return result;
    }
    void assign(ir::NodeId id, const Values &values, bool preserve_inactive = true) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            auto *slot = locals.at(id).at(i);
            auto *value = values[i];
            if (simd && preserve_inactive) value = b.CreateSelect(mask(), value, b.CreateLoad(value->getType(), slot));
            b.CreateStore(value, slot);
        }
    }
    llvm::Value *binary(runes::BinaryOp op, Kind kind, llvm::Value *a, llvm::Value *v) {
        const bool fp = kind == Kind::f32, sign = kind == Kind::i32;
        using Op = runes::BinaryOp;
#ifndef NDEBUG
        if (!fp && (op == Op::divide || op == Op::modulo)) {
            auto *valid = b.CreateICmpNE(v, integer(0));
            if (sign)
                valid = b.CreateAnd(valid, b.CreateNot(b.CreateAnd(b.CreateICmpEQ(a, integer(0x80000000u)),
                                                                   b.CreateICmpEQ(v, integer(0xffffffffu)))));
            guard(valid, 2);
        }
#endif
        // LLVM integer division is undefined even in inactive lanes unless sanitized.
        if (simd && !fp && (op == Op::divide || op == Op::modulo)) {
            a = b.CreateSelect(mask(), a, integer(0));
            v = b.CreateSelect(mask(), v, integer(1));
        }
        switch (op) {
        case Op::add:
            return fp ? b.CreateFAdd(a, v) : b.CreateAdd(a, v);
        case Op::subtract:
            return fp ? b.CreateFSub(a, v) : b.CreateSub(a, v);
        case Op::multiply:
            return fp ? b.CreateFMul(a, v) : b.CreateMul(a, v);
        case Op::divide:
            return fp ? b.CreateFDiv(a, v) : (sign ? b.CreateSDiv(a, v) : b.CreateUDiv(a, v));
        case Op::modulo:
            return sign ? b.CreateSRem(a, v) : b.CreateURem(a, v);
        case Op::equal:
            return fp ? b.CreateFCmpOEQ(a, v) : b.CreateICmpEQ(a, v);
        case Op::not_equal:
            return fp ? b.CreateFCmpUNE(a, v) : b.CreateICmpNE(a, v);
        case Op::less:
            return fp ? b.CreateFCmpOLT(a, v) : (sign ? b.CreateICmpSLT(a, v) : b.CreateICmpULT(a, v));
        case Op::less_equal:
            return fp ? b.CreateFCmpOLE(a, v) : (sign ? b.CreateICmpSLE(a, v) : b.CreateICmpULE(a, v));
        case Op::greater:
            return fp ? b.CreateFCmpOGT(a, v) : (sign ? b.CreateICmpSGT(a, v) : b.CreateICmpUGT(a, v));
        case Op::greater_equal:
            return fp ? b.CreateFCmpOGE(a, v) : (sign ? b.CreateICmpSGE(a, v) : b.CreateICmpUGE(a, v));
        case Op::bit_and:
        case Op::logical_and:
            return b.CreateAnd(a, v);
        case Op::bit_or:
        case Op::logical_or:
            return b.CreateOr(a, v);
        case Op::bit_xor:
            return b.CreateXor(a, v);
        case Op::shift_left:
            return b.CreateShl(a, b.CreateAnd(v, integer(31)));
        case Op::shift_right:
            return b.CreateLShr(a, b.CreateAnd(v, integer(31)));
        }
        throw std::runtime_error("unsupported CPU binary operation");
    }
    Values expression(ir::NodeId id) {
        const auto &n = source.node(id);
        using N = ir::NodeKind;
        if (n.kind == N::trace_closest || n.kind == N::trace_occluded)
            return {b.CreateICmpNE(b.CreateLoad(scalar(Kind::u32), locals.at(id).front()), integer(0))};
        if (n.kind == N::local || stored_effect(n.kind)) {
            auto values = local(id);
            if (stored_effect(n.kind)) values.resize(1);
            return values;
        }
        if (auto it = memo.find(id); it != memo.end()) return it->second;
        Values result;
        switch (n.kind) {
        case N::trace_result: {
            const auto trace = n.operands[0];
            const unsigned offset = n.index == static_cast<unsigned>(runes::TraceResultKind::distance)       ? 1u
                                    : n.index == static_cast<unsigned>(runes::TraceResultKind::instance_id)  ? 2u
                                    : n.index == static_cast<unsigned>(runes::TraceResultKind::primitive_id) ? 3u
                                                                                                             : 4u;
            for (unsigned lane = 0; lane < n.type.scalar_count(); ++lane) {
                auto *value = b.CreateLoad(scalar(Kind::u32), locals.at(trace).at(offset + lane));
                result.push_back(from_word(value, n.type.scalar));
            }
            return result;
        }
        case N::constant:
            for (unsigned i = 0; i < n.type.scalar_count(); ++i)
                result.push_back(from_word(integer(n.immediate[i]), n.type.scalar));
            break;
        case N::unary: {
            auto values = expression(n.operands[0]);
            for (auto *value : values) {
                if (n.unary == runes::UnaryOp::negate)
                    result.push_back(n.type.scalar == Kind::f32 ? b.CreateFNeg(value) : b.CreateNeg(value));
                else
                    result.push_back(b.CreateNot(value));
            }
            break;
        }
        case N::binary: {
            const auto type = source.node(n.operands[0]).type;
            auto a = expression(n.operands[0]), v = expression(n.operands[1]);
            if (type.is_matrix() && n.binary == runes::BinaryOp::multiply) {
                for (unsigned col = 0; col < type.columns; ++col)
                    for (unsigned row = 0; row < type.lanes; ++row) {
                        llvm::Value *sum = llvm::ConstantFP::get(scalar(Kind::f32), 0.0);
                        for (unsigned k = 0; k < type.columns; ++k)
                            sum = b.CreateFAdd(sum, b.CreateFMul(a[k * type.lanes + row], v[col * type.lanes + k]));
                        result.push_back(sum);
                    }
            } else
                for (std::size_t i = 0; i < a.size(); ++i) result.push_back(binary(n.binary, type.scalar, a[i], v[i]));
            break;
        }
        case N::construct:
            for (unsigned i = 0; i < n.immediate[0]; ++i) {
                auto v = expression(n.operands[i]);
                result.insert(result.end(), v.begin(), v.end());
            }
            break;
        case N::extract: {
            auto v = expression(n.operands[0]);
            const auto begin = n.index * (source.node(n.operands[0]).type.is_matrix() ? n.type.lanes : 1u);
            result.assign(v.begin() + begin, v.begin() + begin + n.type.scalar_count());
            break;
        }
        case N::bitcast: {
            auto v = expression(n.operands[0]);
            for (auto *x : v) result.push_back(b.CreateBitCast(x, scalar(n.type.scalar)));
            break;
        }
        case N::cast: {
            const auto input = source.node(n.operands[0]).type.scalar;
            for (auto *v : expression(n.operands[0])) {
                llvm::Value *out = v;
                if (n.type.scalar == Kind::bool_) {
                    out = input == Kind::f32 ? b.CreateFCmpUNE(v, llvm::ConstantFP::get(scalar(Kind::f32), 0))
                                             : b.CreateICmpNE(v, llvm::ConstantInt::get(v->getType(), 0));
                } else if (n.type.scalar == Kind::f32 && input != Kind::f32)
                    out = input == Kind::i32 ? b.CreateSIToFP(v, scalar(Kind::f32))
                                             : b.CreateUIToFP(v, scalar(Kind::f32));
                else if (input == Kind::bool_)
                    out = b.CreateZExt(v, scalar(Kind::u32));
                else if (input == Kind::f32 && n.type.scalar != Kind::f32) {
                    const bool sign = n.type.scalar == Kind::i32;
                    auto *value = v;
#ifndef NDEBUG
                    auto *trunc =
                        llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::trunc, {scalar(Kind::f32)});
                    value = b.CreateCall(trunc, {v});
                    auto *lo = llvm::ConstantFP::get(scalar(Kind::f32), sign ? -2147483648.0 : 0.0);
                    auto *hi = llvm::ConstantFP::get(scalar(Kind::f32), sign ? 2147483648.0 : 4294967296.0);
                    guard(b.CreateAnd(b.CreateFCmpOGE(value, lo), b.CreateFCmpOLT(value, hi)), 2);
#endif
                    out = sign ? b.CreateFPToSI(value, scalar(Kind::u32)) : b.CreateFPToUI(value, scalar(Kind::u32));
                }
                result.push_back(out);
            }
            break;
        }
        case N::dispatch_id:
        case N::dispatch_size:
        case N::thread_id:
        case N::threadgroup_id:
        case N::threadgroup_size: {
            unsigned base = n.kind == N::dispatch_id      ? 0
                            : n.kind == N::dispatch_size  ? 3
                            : n.kind == N::thread_id      ? 6
                            : n.kind == N::threadgroup_id ? 9
                                                          : 12;
            if (simd && (base == 0 || base == 6)) {
                const auto component = (base == 0 ? 0u : 3u) + n.index;
                result.push_back(b.CreateAlignedLoad(scalar(Kind::u32), word(lane_ids, b.getInt32(width * component)),
                                                     llvm::Align(4)));
            } else
                result.push_back(splat(field(offsetof(Invocation, ids) + 4 * (base + n.index), b.getInt32Ty())));
            break;
        }
        case N::buffer_size:
            result.push_back(splat(b.CreateTrunc(binding_word(offsetof(Invocation, counts), n.index), b.getInt32Ty())));
            break;
        case N::buffer_read:
            result = load_words(buffer(n.index, expression(n.operands[0])[0], true, n.immediate[0]), n.type, true,
                                false, resource_scopes.at(n.index));
            // A field shared by every element is constant for any valid index.
            // Keep the bounds guard, including when all fields fold away.
            for (std::size_t i = 0; i < result.size() && n.immediate[1] + i < frozen_words.at(n.index).size(); ++i)
                if (const auto value = frozen_words[n.index][n.immediate[1] + i])
                    result[i] = from_word(integer(*value), n.type.scalar);
            break;
        case N::uniform_read:
            result = load_words(buffer(n.index, integer(0), true, n.immediate[0]), n.type, true,
                                n.type.is_bool() && !n.immediate[2] &&
                                    source.parameters.at(n.index).kind == ParameterKind::uniform,
                                resource_scopes.at(n.index));
            break;
        case N::texture_size:
            result.push_back(splat(b.CreateTrunc(
                binding_word(n.immediate[0] == 0 ? offsetof(Invocation, counts) : offsetof(Invocation, strides),
                             n.index),
                b.getInt32Ty())));
            break;
        case N::texture_read:
            result = load_words(texture(n.index, expression(n.operands[0])), n.type, false, false,
                                resource_scopes.at(n.index));
            break;
        case N::texture_sample_level: {
            auto uv = expression(n.operands[0]), lod = expression(n.operands[1]);
            if (simd) {
                result = vector_sample(n, uv, lod[0]);
                break;
            }
            llvm::IRBuilder<> entry_builder(&function->getEntryBlock(), function->getEntryBlock().begin());
            auto *output = entry_builder.CreateAlloca(b.getFloatTy(), b.getInt32(4));
            auto callee = module.getOrInsertFunction(
                "runes_cpu_sample_level",
                llvm::FunctionType::get(b.getVoidTy(),
                                        {b.getPtrTy(), b.getInt32Ty(), b.getInt32Ty(), b.getFloatTy(), b.getFloatTy(),
                                         b.getFloatTy(), b.getPtrTy()},
                                        false));
            b.CreateCall(callee,
                         {invocation, b.getInt32(n.index), b.getInt32(n.immediate[0]), uv[0], uv[1], lod[0], output});
            check_status();
            result = load_words(output, n.type);
            break;
        }
        case N::private_read:
        case N::shared_read:
            result = load_words(array(n.kind == N::shared_read, n.index, expression(n.operands[0])[0]), n.type);
            break;
        case N::intrinsic: {
            std::vector<Values> args;
            for (unsigned i = 0; i < runes::intrinsic_arity(n.intrinsic); ++i)
                args.push_back(expression(n.operands[i]));
            constexpr const char *names[] = {"sqrtf", "sinf", "cosf", "floorf", "atan2f", "acosf",
                                             "expf",  "",     "powf", "exp2f",  "log2f",  "fmaf"};
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                if (n.intrinsic == runes::IntrinsicOp::isfinite) {
                    auto *bits = b.CreateAnd(b.CreateBitCast(args[0][lane], scalar(Kind::u32)), integer(0x7f800000));
                    result.push_back(b.CreateICmpNE(bits, integer(0x7f800000)));
                } else if (n.intrinsic == runes::IntrinsicOp::abs || n.intrinsic == runes::IntrinsicOp::ordered_min ||
                           n.intrinsic == runes::IntrinsicOp::ordered_max) {
                    auto *a = b.CreateBitCast(args[0][lane], scalar(Kind::u32));
                    auto *am = b.CreateAnd(a, integer(0x7fffffff));
                    llvm::Value *bits = am;
                    if (n.intrinsic != runes::IntrinsicOp::abs) {
                        auto *other = b.CreateBitCast(args[1][lane], scalar(Kind::u32));
                        // A strict ordered comparison already preserves NaNs and
                        // signed-zero ties. Suppress inherited fast-math flags;
                        // integer selection preserves the chosen operand's bits.
                        llvm::IRBuilderBase::FastMathFlagGuard guard(b);
                        b.clearFastMathFlags();
                        auto *choose_b = n.intrinsic == runes::IntrinsicOp::ordered_min
                                             ? b.CreateFCmpOLT(args[1][lane], args[0][lane])
                                             : b.CreateFCmpOGT(args[1][lane], args[0][lane]);
                        bits = b.CreateSelect(choose_b, other, a);
                    }
                    result.push_back(b.CreateBitCast(bits, scalar(Kind::f32)));
                } else {
                    Values arguments;
                    for (const auto &a : args) arguments.push_back(a[lane]);
                    // These LLVM operations retain IEEE rounding without an
                    // external libm call or permission to reassociate arithmetic.
                    const auto native = n.intrinsic == runes::IntrinsicOp::sqrt    ? llvm::Intrinsic::sqrt
                                        : n.intrinsic == runes::IntrinsicOp::floor ? llvm::Intrinsic::floor
                                        : n.intrinsic == runes::IntrinsicOp::fma   ? llvm::Intrinsic::fma
                                                                                   : llvm::Intrinsic::not_intrinsic;
                    if (native != llvm::Intrinsic::not_intrinsic) {
                        auto *math = llvm::Intrinsic::getOrInsertDeclaration(&module, native, {scalar(Kind::f32)});
                        result.push_back(b.CreateCall(math, arguments));
                        continue;
                    }
                    result.push_back(math_call(names[static_cast<unsigned>(n.intrinsic)], arguments));
                }
            }
            break;
        }
        default:
            throw std::runtime_error("CPU code generation does not support node kind " +
                                     std::to_string(static_cast<unsigned>(n.kind)));
        }
        memo.emplace(id, result);
        return result;
    }
    llvm::Value *math_call(const char *name, const Values &arguments) {
        std::vector<llvm::Type *> types(arguments.size(), b.getFloatTy());
        auto callee = module.getOrInsertFunction(name, llvm::FunctionType::get(b.getFloatTy(), types, false));
        auto *math = llvm::cast<llvm::Function>(callee.getCallee());
        math->setMemoryEffects(llvm::MemoryEffects::none());
        math->addFnAttr(llvm::Attribute::NoUnwind);
        math->addFnAttr(llvm::Attribute::WillReturn);
        if (!simd) return b.CreateCall(callee, arguments);
        Values safe_arguments;
        for (auto *arg : arguments)
            safe_arguments.push_back(b.CreateSelect(mask(), arg, llvm::Constant::getNullValue(arg->getType())));
        // Keep scalar libm expansion out of the megakernel's optimizer and
        // register allocator. A vector ABI also prevents every call site from
        // duplicating the lane extraction/insertion graph. Results remain libm
        // values, without an approximation or a renderer accuracy switch.
        const auto helper_name = std::string{"runes_cpu_vector_"} + name;
        auto *helper = module.getFunction(helper_name);
        if (!helper) {
            auto *type = scalar(Kind::f32);
            std::vector<llvm::Type *> vector_types(arguments.size(), type);
            helper = llvm::Function::Create(llvm::FunctionType::get(type, vector_types, false),
                                            llvm::GlobalValue::InternalLinkage, helper_name, module);
            helper->setCallingConv(llvm::CallingConv::Fast);
            helper->setMemoryEffects(llvm::MemoryEffects::none());
            helper->addFnAttr(llvm::Attribute::NoUnwind);
            helper->addFnAttr(llvm::Attribute::WillReturn);
            helper->addFnAttr(llvm::Attribute::NoInline);
            llvm::IRBuilder<> body(llvm::BasicBlock::Create(context, "entry", helper));
            llvm::Value *result = llvm::Constant::getNullValue(type);
            for (unsigned lane = 0; lane < width; ++lane) {
                Values args;
                for (auto &arg : helper->args()) args.push_back(body.CreateExtractElement(&arg, lane));
                result = body.CreateInsertElement(result, body.CreateCall(callee, args), lane);
            }
            body.CreateRet(result);
        }
        auto *call = b.CreateCall(helper, safe_arguments);
        call->setCallingConv(llvm::CallingConv::Fast);
        return call;
    }
    llvm::AllocaInst *entry_alloca(llvm::Type *type, unsigned count = 1) {
        llvm::IRBuilder<> entry(&function->getEntryBlock(), function->getEntryBlock().begin());
        return entry.CreateAlloca(type, b.getInt32(count));
    }
    // Skip an entirely inactive region. Individual memory accesses and effects
    // still carry the lane mask, including after break/continue/return.
    template <class F> void vector_region(F body) {
        auto *yes = llvm::BasicBlock::Create(context, "mask.body", function);
        auto *end = llvm::BasicBlock::Create(context, "mask.end", function);
        b.CreateCondBr(b.CreateOrReduce(mask()), yes, end);
        b.SetInsertPoint(yes);
        memo.clear();
        body();
        b.CreateBr(end);
        b.SetInsertPoint(end);
        memo.clear();
    }
    template <class F> void vector_lane(unsigned lane, F body) {
        auto *yes = llvm::BasicBlock::Create(context, "lane.body", function);
        auto *end = llvm::BasicBlock::Create(context, "lane.end", function);
        b.CreateCondBr(b.CreateExtractElement(mask(), lane), yes, end);
        b.SetInsertPoint(yes);
        body();
        b.CreateBr(end);
        b.SetInsertPoint(end);
    }
    void restore_mask(llvm::Value *parent) {
        auto *value = b.CreateAnd(parent, b.CreateLoad(scalar(Kind::bool_), alive_mask));
        for (const auto &loop : vector_loops)
            value = b.CreateAnd(value, b.CreateLoad(scalar(Kind::bool_), loop.running));
        b.CreateStore(value, active_mask);
        memo.clear();
    }
    Values vector_sample(const ir::Node &n, const Values &uv, llvm::Value *lod) {
        auto *output = entry_alloca(b.getFloatTy(), 4);
        std::array<llvm::Value *, 4> slots;
        for (auto &slot : slots) {
            slot = entry_alloca(scalar(Kind::f32));
            b.CreateStore(llvm::Constant::getNullValue(scalar(Kind::f32)), slot);
        }
        auto callee = module.getOrInsertFunction(
            "runes_cpu_sample_level",
            llvm::FunctionType::get(b.getVoidTy(),
                                    {b.getPtrTy(), b.getInt32Ty(), b.getInt32Ty(), b.getFloatTy(), b.getFloatTy(),
                                     b.getFloatTy(), b.getPtrTy()},
                                    false));
        for (unsigned lane = 0; lane < width; ++lane)
            vector_lane(lane, [&] {
                b.CreateCall(callee, {invocation, b.getInt32(n.index), b.getInt32(n.immediate[0]),
                                      b.CreateExtractElement(uv[0], lane), b.CreateExtractElement(uv[1], lane),
                                      b.CreateExtractElement(lod, lane), output});
                check_status();
                for (unsigned c = 0; c < 4; ++c)
                    b.CreateStore(b.CreateInsertElement(b.CreateLoad(scalar(Kind::f32), slots[c]),
                                                        b.CreateLoad(b.getFloatTy(), word(output, b.getInt32(c))),
                                                        lane),
                                  slots[c]);
            });
        Values result;
        for (auto *slot : slots) result.push_back(b.CreateLoad(scalar(Kind::f32), slot));
        return result;
    }
    void vector_trace(const ir::Node &n) {
        vector_region([&] {
            const auto origin = expression(n.operands[0]), direction = expression(n.operands[1]);
            auto *visibility = expression(n.operands[2])[0];
            auto *rays = entry_alloca(scalar(Kind::f32), 8);
            auto *masks = entry_alloca(scalar(Kind::u32));
            auto *output = entry_alloca(scalar(Kind::u32), 6);
            for (unsigned i = 0; i < 4; ++i) {
                b.CreateStore(origin[i], word(rays, b.getInt32(i * width)));
                b.CreateStore(direction[i], word(rays, b.getInt32((i + 4) * width)));
            }
            b.CreateStore(visibility, masks);
            auto helper = module.getOrInsertFunction(
                "runes_cpu_trace_simd",
                llvm::FunctionType::get(b.getVoidTy(),
                                        {b.getPtrTy(), b.getInt32Ty(), b.getPtrTy(), b.getPtrTy(), b.getInt32Ty(),
                                         b.getInt32Ty(), b.getInt32Ty(), b.getPtrTy()},
                                        false));
            auto *query = llvm::cast<llvm::Function>(helper.getCallee());
            query->setMemoryEffects(llvm::MemoryEffects::argMemOnly());
            query->addParamAttr(0, llvm::Attribute::ReadOnly);
            query->addParamAttr(2, llvm::Attribute::ReadOnly);
            query->addParamAttr(3, llvm::Attribute::ReadOnly);
            query->addParamAttr(7, llvm::Attribute::WriteOnly);
            query->addParamAttr(7, llvm::Attribute::NoAlias);
            b.CreateCall(helper, {invocation, b.getInt32(n.index), rays, masks, mask_bits(),
                                  b.getInt32(n.kind == ir::NodeKind::trace_occluded), b.getInt32(width), output});
            Values result;
            for (unsigned i = 0; i < 6; ++i)
                result.push_back(b.CreateLoad(scalar(Kind::u32), word(output, b.getInt32(width * i))));
            assign(n.id, result, false);
        });
    }
    void vector_statement(const ir::Statement &s) {
        using S = ir::StatementKind;
        switch (s.kind) {
        case S::declare_local: {
            const auto &type = source.node(s.operands[0]).type;
            Values values(type.scalar_count(), llvm::Constant::getNullValue(scalar(type.scalar)));
            if (s.operands[1] != ir::invalid_node) values = expression(s.operands[1]);
            // Scope validation forbids uses before declaration or outside its
            // block. Inactive paths cannot observe this initialization; avoid
            // creating a loop-carried masked value for every temporary.
            assign(s.operands[0], values, false);
            break;
        }
        case S::assign_local:
            assign(s.operands[0], expression(s.operands[1]));
            break;
        case S::buffer_write:
        case S::texture_write: {
            auto index = expression(s.operands[0]), value = expression(s.operands[1]);
            auto *address =
                s.kind == S::buffer_write ? buffer(s.index, index[0], true, s.byte_offset) : texture(s.index, index);
            store_words(address, source.node(s.operands[1]).type, value, s.kind == S::buffer_write,
                        resource_scopes.at(s.index));
            break;
        }
        case S::if_: {
            auto *parent = mask();
            auto *condition = expression(s.operands[0])[0];
            // select suppresses poison from computations in inactive lanes;
            // bitwise and with a false mask does not provide that guarantee.
            auto *none = llvm::Constant::getNullValue(scalar(Kind::bool_));
            b.CreateStore(b.CreateSelect(parent, condition, none), active_mask);
            vector_region([&] { block(s.body); });
            restore_mask(b.CreateSelect(parent, b.CreateNot(condition), none));
            if (s.else_body != ir::invalid_block) vector_region([&] { block(s.else_body); });
            restore_mask(parent);
            break;
        }
        case S::for_:
        case S::while_:
        case S::loop: {
            auto *parent = mask();
            auto *live = entry_alloca(scalar(Kind::bool_));
            auto *running = entry_alloca(scalar(Kind::bool_));
            b.CreateStore(parent, live);
            if (s.kind == S::for_) assign(s.operands[0], expression(s.operands[1]));
            auto *head = llvm::BasicBlock::Create(context, "simd.loop.test", function);
            auto *body = llvm::BasicBlock::Create(context, "simd.loop.body", function);
            auto *end = llvm::BasicBlock::Create(context, "simd.loop.end", function);
            b.CreateBr(head);
            b.SetInsertPoint(head);
            memo.clear();
            b.CreateStore(
                b.CreateAnd(b.CreateLoad(scalar(Kind::bool_), live), b.CreateLoad(scalar(Kind::bool_), alive_mask)),
                active_mask);
            llvm::Value *condition = mask();
            if (s.kind == S::for_)
                condition = b.CreateSelect(condition,
                                           b.CreateICmpULT(expression(s.operands[0])[0], expression(s.operands[2])[0]),
                                           llvm::Constant::getNullValue(scalar(Kind::bool_)));
            else if (s.kind == S::while_)
                condition = b.CreateSelect(condition, expression(s.operands[0])[0],
                                           llvm::Constant::getNullValue(scalar(Kind::bool_)));
            b.CreateStore(condition, active_mask);
            b.CreateStore(condition, live);
            b.CreateStore(condition, running);
            b.CreateCondBr(b.CreateOrReduce(condition), body, end);
            b.SetInsertPoint(body);
            auto *ticks =
                b.CreateAdd(b.CreateLoad(scalar(Kind::u32), iterations), b.CreateZExt(mask(), scalar(Kind::u32)));
            b.CreateStore(ticks, iterations);
            guard(b.CreateICmpULE(ticks, integer(1000000)), 3);
            vector_loops.push_back({live, running});
            block(s.body);
            vector_loops.pop_back();
            memo.clear();
            b.CreateStore(b.CreateAnd(b.CreateLoad(scalar(Kind::bool_), live),
                                     b.CreateLoad(scalar(Kind::bool_), alive_mask)), active_mask);
            if (s.kind == S::for_)
                assign(s.operands[0], {b.CreateAdd(expression(s.operands[0])[0], expression(s.operands[3])[0])});
            b.CreateBr(head);
            b.SetInsertPoint(end);
            restore_mask(parent);
            break;
        }
        case S::break_:
        case S::continue_: {
            auto *inactive = b.CreateNot(mask());
            const auto &loop = vector_loops.back();
            if (s.kind == S::break_)
                b.CreateStore(b.CreateAnd(b.CreateLoad(scalar(Kind::bool_), loop.live), inactive), loop.live);
            b.CreateStore(b.CreateAnd(b.CreateLoad(scalar(Kind::bool_), loop.running), inactive), loop.running);
            b.CreateStore(llvm::Constant::getNullValue(scalar(Kind::bool_)), active_mask);
            break;
        }
        case S::return_:
            b.CreateStore(b.CreateAnd(b.CreateLoad(scalar(Kind::bool_), alive_mask), b.CreateNot(mask())), alive_mask);
            b.CreateStore(llvm::Constant::getNullValue(scalar(Kind::bool_)), active_mask);
            break;
        case S::expression: {
            const auto &n = source.node(s.operands[0]);
            if (n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded)
                vector_trace(n);
            else if (n.kind == ir::NodeKind::atomic_fetch_add) {
                auto *address = buffer(n.index, expression(n.operands[0])[0]);
                auto *increment = expression(n.operands[1])[0];
                auto *slot = locals.at(n.id).front();
                for (unsigned lane = 0; lane < width; ++lane)
                    vector_lane(lane, [&] {
                        auto *value = memory(b.CreateAtomicRMW(n.type.scalar == Kind::f32 ? llvm::AtomicRMWInst::FAdd
                                                                                          : llvm::AtomicRMWInst::Add,
                                                               b.CreateExtractElement(address, lane),
                                                               b.CreateExtractElement(increment, lane),
                                                               llvm::MaybeAlign(4), llvm::AtomicOrdering::Monotonic),
                                             resource_scopes.at(n.index));
                        b.CreateStore(b.CreateInsertElement(b.CreateLoad(scalar(n.type.scalar), slot), value, lane),
                                      slot);
                    });
            } else
                (void)expression(n.id);
            break;
        }
        case S::tile_dot:
            block(s.body);
            break;
        default:
            throw std::runtime_error("unsupported statement in CPU SIMD lowering");
        }
    }

    void tick() {
        auto *value = b.CreateAdd(b.CreateLoad(b.getInt32Ty(), iterations), b.getInt32(1));
        b.CreateStore(value, iterations);
        guard(b.CreateICmpULE(value, b.getInt32(1000000)), 3);
    }
    void block(ir::BlockId id) {
        for (const auto &s : source.block(id).statements) {
            if (b.GetInsertBlock()->getTerminator()) break;
            statement(s);
        }
    }
    void statement(const ir::Statement &s) {
        memo.clear();
        if (s.kind == ir::StatementKind::call) {
            auto emit = [&] { device_call(source.module.calls.at(s.index)); };
            if (simd)
                vector_region(emit);
            else
                emit();
            return;
        }
        if (simd) {
            vector_statement(s);
            return;
        }
        using S = ir::StatementKind;
        switch (s.kind) {
        case S::declare_local: {
            const auto &type = source.node(s.operands[0]).type;
            Values value(type.scalar_count(), llvm::Constant::getNullValue(scalar(type.scalar)));
            if (s.operands[1] != ir::invalid_node) value = expression(s.operands[1]);
            assign(s.operands[0], value);
            break;
        }
        case S::assign_local:
            assign(s.operands[0], expression(s.operands[1]));
            break;
        case S::texture_write: {
            auto xy = expression(s.operands[0]), value = expression(s.operands[1]);
            store_words(texture(s.index, xy), source.node(s.operands[1]).type, value, false,
                        resource_scopes.at(s.index));
            break;
        }
        case S::buffer_write:
        case S::private_write:
        case S::shared_write: {
            auto index = expression(s.operands[0])[0];
            auto value = expression(s.operands[1]);
            auto *address = s.kind == S::buffer_write ? buffer(s.index, index, true, s.byte_offset)
                                                      : array(s.kind == S::shared_write, s.index, index);
            store_words(address, source.node(s.operands[1]).type, value, s.kind == S::buffer_write,
                        s.kind == S::buffer_write ? resource_scopes.at(s.index) : 1u);
            break;
        }
        case S::if_: {
            auto *condition = expression(s.operands[0])[0];
            auto *yes = llvm::BasicBlock::Create(context, "then", function);
            auto *no = llvm::BasicBlock::Create(context, "else", function);
            auto *end = llvm::BasicBlock::Create(context, "merge", function);
            b.CreateCondBr(condition, yes, no);
            b.SetInsertPoint(yes);
            block(s.body);
            if (!b.GetInsertBlock()->getTerminator()) b.CreateBr(end);
            b.SetInsertPoint(no);
            if (s.else_body != ir::invalid_block) block(s.else_body);
            if (!b.GetInsertBlock()->getTerminator()) b.CreateBr(end);
            b.SetInsertPoint(end);
            break;
        }
        case S::while_:
        case S::loop:
        case S::for_: {
            if (s.kind == S::for_) assign(s.operands[0], expression(s.operands[1]));
            auto *head = llvm::BasicBlock::Create(context, "loop.test", function);
            auto *body = llvm::BasicBlock::Create(context, "loop.body", function);
            auto *next = llvm::BasicBlock::Create(context, "loop.next", function);
            auto *end = llvm::BasicBlock::Create(context, "loop.end", function);
            b.CreateBr(head);
            b.SetInsertPoint(head);
            memo.clear();
            llvm::Value *condition = b.getTrue();
            if (s.kind == S::for_)
                condition = b.CreateICmpULT(expression(s.operands[0])[0], expression(s.operands[2])[0]);
            else if (s.kind == S::while_)
                condition = expression(s.operands[0])[0];
            b.CreateCondBr(condition, body, end);
            b.SetInsertPoint(body);
            tick();
            loops.emplace_back(end, next);
            block(s.body);
            loops.pop_back();
            if (!b.GetInsertBlock()->getTerminator()) b.CreateBr(next);
            b.SetInsertPoint(next);
            memo.clear();
            if (s.kind == S::for_)
                assign(s.operands[0], {b.CreateAdd(expression(s.operands[0])[0], expression(s.operands[3])[0])});
            b.CreateBr(head);
            b.SetInsertPoint(end);
            break;
        }
        case S::break_:
            b.CreateBr(loops.back().first);
            break;
        case S::continue_:
            b.CreateBr(loops.back().second);
            break;
        case S::return_:
            if (resumable) b.CreateStore(b.getInt32(UINT32_MAX), continuation);
            b.CreateRetVoid();
            break;
        case S::expression: {
            const auto &n = source.node(s.operands[0]);
            if (n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded) {
                const auto origin = expression(n.operands[0]), direction = expression(n.operands[1]);
                const auto mask = expression(n.operands[2])[0];
                llvm::IRBuilder<> entry_builder(&function->getEntryBlock(), function->getEntryBlock().begin());
                auto *ray = entry_builder.CreateAlloca(b.getFloatTy(), b.getInt32(8));
                auto *output = entry_builder.CreateAlloca(b.getInt32Ty(), b.getInt32(6));
                for (unsigned i = 0; i < 4; ++i) {
                    b.CreateStore(origin[i], word(ray, b.getInt32(i)));
                    b.CreateStore(direction[i], word(ray, b.getInt32(i + 4)));
                }
                auto helper = module.getOrInsertFunction(
                    "runes_cpu_trace_ray", llvm::FunctionType::get(b.getVoidTy(),
                                                                   {b.getPtrTy(), b.getInt32Ty(), b.getPtrTy(),
                                                                    b.getInt32Ty(), b.getInt32Ty(), b.getPtrTy()},
                                                                   false));
                auto *query = llvm::cast<llvm::Function>(helper.getCallee());
                query->setMemoryEffects(llvm::MemoryEffects::argMemOnly());
                query->addParamAttr(0, llvm::Attribute::ReadOnly);
                query->addParamAttr(2, llvm::Attribute::ReadOnly);
                query->addParamAttr(5, llvm::Attribute::WriteOnly);
                query->addParamAttr(5, llvm::Attribute::NoAlias);
                b.CreateCall(helper, {invocation, b.getInt32(n.index), ray, mask,
                                      b.getInt32(n.kind == ir::NodeKind::trace_occluded), output});
                for (unsigned i = 0; i < 6; ++i)
                    b.CreateStore(b.CreateLoad(b.getInt32Ty(), word(output, b.getInt32(i))), locals.at(n.id).at(i));
            } else if (n.kind == ir::NodeKind::atomic_fetch_add) {
                auto *index = expression(n.operands[0])[0];
                auto *increment = expression(n.operands[1])[0];
                auto *address = buffer(n.index, index);
                assign(n.id,
                       {memory(b.CreateAtomicRMW(
                                   n.type.scalar == Kind::f32 ? llvm::AtomicRMWInst::FAdd : llvm::AtomicRMWInst::Add,
                                   address, increment, llvm::MaybeAlign(4), llvm::AtomicOrdering::Monotonic),
                               resource_scopes.at(n.index))});
            } else
                (void)expression(s.operands[0]);
            break;
        }
        case S::barrier:
            if (resumable) {
                auto *next = llvm::BasicBlock::Create(context, "barrier.resume", function);
                auto *id = b.getInt32(next_continuation++);
                b.CreateStore(id, continuation);
                b.CreateRetVoid();
                resume_switch->addCase(id, next);
                b.SetInsertPoint(next);
            }
            break;
        case S::tile_dot:
            block(s.body);
            break;
        default:
            throw std::runtime_error("CPU code generation does not support this statement");
        }
    }
    void allocate_locals(std::size_t frame) {
        for (auto id : frame_locals[frame]) {
            const auto &node = source.node(id);
            locals[id].clear();
            auto *type = scalar(stored_effect(node.kind) && node.kind != ir::NodeKind::atomic_fetch_add
                                    ? Kind::u32
                                    : node.type.scalar);
            for (unsigned i = 0; i < storage_words(node); ++i) {
                llvm::Value *address;
                if (!frame && persistent)
                    address = word(pointer_field(offsetof(Invocation, locals)), b.getInt64(offsets[id] + i));
                else
                    address = b.CreateAlloca(type);
                if (simd) b.CreateStore(llvm::Constant::getNullValue(type), address);
                locals[id].push_back(address);
            }
        }
    }
    void initialize_mask(llvm::Value *ids, llvm::Value *initial) {
        lane_ids = ids;
        active_mask = b.CreateAlloca(scalar(Kind::bool_));
        alive_mask = b.CreateAlloca(scalar(Kind::bool_));
        b.CreateStore(initial, active_mask);
        b.CreateStore(initial, alive_mask);
    }
    // A retained function takes the current invocation and loop budget, then
    // the SIMD execution context (if present), then flattened value and inout
    // arguments. Return success followed by the inouts and ordinary results.
    // This keeps the caller's locals in SSA even when the callee is noinline.
    void device_functions() {
        for (const auto &fn : source.module.functions) {
            std::vector<llvm::Type *> args{b.getPtrTy(), b.getPtrTy()};
            if (simd) {
                args.push_back(b.getPtrTy());
                args.push_back(scalar(Kind::bool_));
            }
            std::vector<llvm::Type *> outputs{b.getInt1Ty()};
            for (std::size_t i = 0; i < fn.parameters.size(); ++i) {
                const auto &type = source.node(fn.parameters[i]).type;
                if (i < fn.value_count + fn.reference_count)
                    args.insert(args.end(), type.scalar_count(), scalar(type.scalar));
                if (i >= fn.value_count)
                    outputs.insert(outputs.end(), type.scalar_count(), scalar(type.scalar));
            }
            auto *signature = llvm::FunctionType::get(llvm::StructType::get(context, outputs), args, false);
            auto *callee = llvm::Function::Create(signature, llvm::GlobalValue::InternalLinkage,
                                                   entry_prefix + "callable_" + std::to_string(callees.size()), module);
            callee->setCallingConv(llvm::CallingConv::Fast);
            callee->addFnAttr(llvm::Attribute::NoInline);
            callees.push_back(callee);
        }
        // Forward declarations also cover calls to functions later in the arena.
        for (std::size_t i = 0; i < callees.size(); ++i) {
            const auto &fn = source.module.functions[i];
            function = callees[i];
            b.SetInsertPoint(llvm::BasicBlock::Create(context, "entry", function));
            invocation = function->getArg(0);
            iterations = function->getArg(1);
            if (simd) initialize_mask(function->getArg(2), function->getArg(3));
            allocate_locals(i + 1);
            unsigned arg = simd ? 4u : 2u;
            for (std::size_t p = 0; p < fn.parameters.size(); ++p) {
                const auto id = fn.parameters[p];
                const auto &type = source.node(id).type;
                for (auto *slot : locals.at(id)) {
                    if (p < fn.value_count + fn.reference_count)
                        b.CreateStore(function->getArg(arg++), slot);
                    else
                        b.CreateStore(llvm::Constant::getNullValue(scalar(type.scalar)), slot);
                }
            }
            block(fn.entry_block);
            llvm::Value *result = llvm::PoisonValue::get(function->getReturnType());
            result = b.CreateInsertValue(result, b.getTrue(), 0);
            unsigned position = 1;
            for (std::size_t p = fn.value_count; p < fn.parameters.size(); ++p)
                for (auto *component : local(fn.parameters[p]))
                    result = b.CreateInsertValue(result, component, position++);
            b.CreateRet(result);
            annotate_memory();
        }
    }
    void device_call(const ir::CallSite &site) {
        const auto &fn = source.module.functions.at(site.function);
        Values args{invocation, iterations};
        if (simd) {
            args.push_back(lane_ids);
            args.push_back(mask());
        }
        // Snapshot every actual before executing any callee effect. The IR
        // already coalesces aliased inouts into a shared formal.
        for (std::size_t i = 0; i < fn.value_count + fn.reference_count; ++i) {
            auto value = expression(site.arguments.at(i));
            args.insert(args.end(), value.begin(), value.end());
        }
        auto *call = b.CreateCall(callees.at(site.function), args);
        call->setCallingConv(llvm::CallingConv::Fast);
        // A failed nested bounds or iteration check has set the invocation's
        // status. Unwind without writing back stale results or running more code.
        guard(b.CreateExtractValue(call, 0), 0);
        unsigned position = 1;
        for (std::size_t p = fn.value_count; p < fn.parameters.size(); ++p) {
            Values value;
            for (unsigned i = 0; i < source.node(fn.parameters[p]).type.scalar_count(); ++i)
                value.push_back(b.CreateExtractValue(call, position++));
            assign(site.arguments.at(p), value);
        }
    }
    void segment(unsigned number, std::size_t begin, std::size_t end) {
        function = llvm::Function::Create(
            llvm::FunctionType::get(b.getVoidTy(),
                                    simd ? std::vector<llvm::Type *>{b.getPtrTy(), b.getPtrTy(), b.getInt32Ty()}
                                         : std::vector<llvm::Type *>{b.getPtrTy()},
                                    false),
            llvm::GlobalValue::ExternalLinkage, entry_prefix + std::to_string(number), module);
        invocation = function->getArg(0);
        auto *entry = llvm::BasicBlock::Create(context, "entry", function);
        b.SetInsertPoint(entry);
        if (simd)
            initialize_mask(function->getArg(1), b.CreateICmpULT(lane_indices(), splat(function->getArg(2))));
        // Small independent private arrays stay in the native frame so LLVM
        // can scalarize them. Barrier state and large arrays retain worker
        // scratch, avoiding unbounded native stack growth.
        stack_private = !persistent && private_words && private_words <= 1024;
        private_base = nullptr;
        if (private_words) {
            if (stack_private) {
                private_base = b.CreateAlloca(b.getInt32Ty(), b.getInt64(private_words));
                b.CreateMemSet(private_base, b.getInt8(0), private_words * 4, llvm::MaybeAlign(4));
            } else
                private_base = pointer_field(offsetof(Invocation, private_memory));
        }
        memo.clear();
        loops.clear();
        allocate_locals(0);
        if (persistent)
            iterations = word(pointer_field(offsetof(Invocation, locals)), b.getInt64(iteration_word));
        else {
            iterations = b.CreateAlloca(scalar(Kind::u32));
            b.CreateStore(integer(0), iterations);
        }
        if (resumable) {
            auto *scratch = pointer_field(offsetof(Invocation, locals));
            continuation = word(scratch, b.getInt64(continuation_word));
            auto *start = llvm::BasicBlock::Create(context, "start", function);
            auto *invalid = llvm::BasicBlock::Create(context, "invalid.resume", function);
            resume_switch = b.CreateSwitch(b.CreateLoad(b.getInt32Ty(), continuation), invalid);
            resume_switch->addCase(b.getInt32(0), start);
            b.SetInsertPoint(invalid);
#ifndef NDEBUG
            b.CreateStore(b.getInt32(5), pointer_field(offsetof(Invocation, status)));
            b.CreateRetVoid();
#else
            b.CreateUnreachable();
#endif
            b.SetInsertPoint(start);
        }
        const auto &statements = source.block(source.entry_block).statements;
        for (auto i = begin; i < end && !b.GetInsertBlock()->getTerminator(); ++i) statement(statements[i]);
        if (!b.GetInsertBlock()->getTerminator()) {
            if (resumable) b.CreateStore(b.getInt32(UINT32_MAX), continuation);
            b.CreateRetVoid();
        }
        annotate_memory();
    }
    void annotate_memory() {
        // Command validation requires exact resource element types, and CPU
        // resources own their storage. Different types cannot share a concrete
        // state; same-type aliases keep the same scope. Metadata/scratch are
        // separate runtime allocations, including across barrier resumptions.
        for (auto &block : *function)
            for (auto &instruction : block)
                if ((llvm::isa<llvm::LoadInst>(instruction) || llvm::isa<llvm::StoreInst>(instruction)) &&
                    !instruction.getMetadata(llvm::LLVMContext::MD_alias_scope))
                    memory(&instruction, 1);
    }
};

} // namespace

LoweringResult lower_function(const ir::Function &source, llvm::LLVMContext &context, llvm::Module &module,
                              bool fast_math, std::span<const FrozenBuffer> frozen, std::string_view entry_prefix,
                              unsigned vector_width) {
    Lowering lower{source, context, module, frozen, entry_prefix, vector_width};
    if (fast_math) {
        llvm::FastMathFlags flags;
        flags.setFast();
        lower.b.setFastMathFlags(flags);
    }
    lower.device_functions();
    unsigned segments = 0;
    std::size_t begin = 0;
    const auto &statements = source.block(source.entry_block).statements;
    if (lower.resumable)
        lower.segment(segments++, 0, statements.size());
    else
        for (std::size_t i = 0; i <= statements.size(); ++i)
            if (i == statements.size() || statements[i].kind == ir::StatementKind::barrier) {
                lower.segment(segments++, begin, i);
                begin = i + 1;
            }
    return {segments,
            lower.persistent ? lower.local_words : 0,
            lower.stack_private ? 0 : lower.private_words,
            lower.shared_words,
            lower.resumable,
            lower.continuation_word};
}
} // namespace runes::cpu::detail
