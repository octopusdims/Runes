#include "lowering.hpp"
#include "compiler.hpp"
#include "../../ir/uniformity.hpp"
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

namespace runes::cpu::internal {
namespace {
using Values = std::vector<llvm::Value *>;
using Kind = ir::ScalarKind;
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
    std::vector<std::size_t> offsets, private_offsets, shared_offsets;
    std::vector<std::pair<llvm::BasicBlock *, llvm::BasicBlock *>> loops;
    llvm::Value *iterations{};
    std::size_t local_words{}, private_words{}, shared_words{};
    llvm::Value *private_base{};
    bool stack_private{};
    bool persistent{};
    bool resumable{};
    std::vector<llvm::MDNode *> alias_scopes, noalias_scopes;
    std::vector<unsigned> resource_scopes;
    std::vector<const FrozenBuffer *> frozen_buffers;
    std::vector<llvm::GlobalVariable *> frozen_globals;
    std::vector<std::vector<std::optional<std::uint32_t>>> frozen_words;
    std::string entry_prefix;
    std::size_t iteration_word{}, continuation_word{};
    std::unordered_map<const ir::Statement *, std::size_t> loop_offsets;
    std::unordered_map<const ir::Statement *, std::array<llvm::Value *, 3>> loop_storage;
    llvm::Value *continuation{};
    llvm::SwitchInst *resume_switch{};
    unsigned next_continuation{1};

    Lowering(const ir::Function &s, llvm::LLVMContext &c, llvm::Module &m, std::span<const FrozenBuffer> frozen,
             std::string_view prefix)
        : source(s), context(c), module(m), b(c), locals(s.nodes.size()), offsets(s.nodes.size()),
          frozen_buffers(s.parameters.size()), frozen_globals(s.parameters.size()), frozen_words(s.parameters.size()),
          entry_prefix(prefix) {
        for (const auto &buffer : frozen) {
            const auto type = source.parameters.at(buffer.binding).element_type;
            auto normalized = buffer.bytes;
            // Host vector/matrix padding is not shader data. Canonicalize only
            // the emitted constants; dispatch still guards the original bytes.
            // Otherwise identical captures get different cache keys between
            // processes when their padding contains allocator debris.
            for (std::size_t i = 0; i < buffer.count; ++i) {
                for (unsigned col = 0; col < type.columns; ++col)
                    for (unsigned row = type.lanes; row < type.column_stride(); ++row) {
                        const auto offset = (col * type.column_stride() + row) * sizeof(std::uint32_t);
                        if (offset + sizeof(std::uint32_t) <= buffer.stride)
                            std::fill_n(normalized.data() + i * buffer.stride + offset, sizeof(std::uint32_t),
                                        std::byte{});
                    }
                const auto used =
                    std::min<std::size_t>(type.storage_scalar_count() * sizeof(std::uint32_t), buffer.stride);
                std::fill(normalized.begin() + i * buffer.stride + used, normalized.begin() + (i + 1) * buffer.stride,
                          std::byte{});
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
            for (unsigned col = 0; col < type.columns; ++col)
                for (unsigned row = 0; row < type.lanes; ++row) {
                    const auto offset = (col * type.column_stride() + row) * sizeof(std::uint32_t);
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
        std::vector<ir::Type> types;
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
        for (const auto &node : source.nodes)
            if (node.kind == ir::NodeKind::local || stored_effect(node.kind)) {
                offsets[node.id] = local_words;
                local_words += storage_words(node);
            }
        if (persistent) iteration_word = local_words++; // per-lane loop budget survives barriers
        if (resumable) {
            continuation_word = local_words++;
            for (const auto &block : source.blocks)
                for (const auto &statement : block.statements)
                    if (statement.kind == ir::StatementKind::for_) {
                        loop_offsets.emplace(&statement, local_words);
                        local_words += 3; // counter and captured end/step
                    }
        }
        for (const auto &allocation : source.private_allocations) {
            private_offsets.push_back(private_words);
            private_words += allocation.count * allocation.element_type.scalar_count();
        }
        for (const auto &allocation : source.shared_allocations) {
            shared_offsets.push_back(shared_words);
            shared_words += allocation.count * allocation.element_type.scalar_count();
        }
    }
    llvm::Type *scalar(Kind kind) {
        if (kind == Kind::f32) return b.getFloatTy();
        if (kind == Kind::bool_) return b.getInt1Ty();
        return b.getInt32Ty();
    }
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
        if (kind == Kind::f32) return b.CreateBitCast(value, b.getFloatTy());
        if (kind == Kind::bool_) return b.CreateICmpNE(value, b.getInt32(0));
        return value;
    }
    llvm::Value *to_word(llvm::Value *value) {
        if (value->getType()->isFloatTy()) return b.CreateBitCast(value, b.getInt32Ty());
        if (value->getType()->isIntegerTy(1)) return b.CreateZExt(value, b.getInt32Ty());
        return value;
    }
    void guard(llvm::Value *valid, unsigned status = 1) {
        auto *ok = llvm::BasicBlock::Create(context, "valid", function);
        auto *bad = llvm::BasicBlock::Create(context, "invalid", function);
        // Invalid bindings and exhausted loop budgets are exceptional exits.
        b.CreateCondBr(valid, ok, bad, llvm::MDBuilder(context).createBranchWeights(4096, 1));
        b.SetInsertPoint(bad);
        b.CreateStore(b.getInt32(status), pointer_field(offsetof(Invocation, status)));
        b.CreateRetVoid();
        b.SetInsertPoint(ok);
    }
    llvm::Value *binding_word(std::size_t member, unsigned index) {
        if (const auto *frozen = frozen_buffers.at(index)) {
            if (member == offsetof(Invocation, counts)) return b.getInt64(frozen->count);
            if (member == offsetof(Invocation, strides)) return b.getInt64(frozen->stride);
        }
        return memory(
            b.CreateLoad(b.getInt64Ty(), b.CreateGEP(b.getInt64Ty(), pointer_field(member), b.getInt64(index))), 0);
    }
    llvm::Value *buffer(unsigned binding, llvm::Value *index, bool checked = true) {
        auto *wide = b.CreateZExt(index, b.getInt64Ty());
        if (checked) guard(b.CreateICmpULT(wide, binding_word(offsetof(Invocation, counts), binding)));
        llvm::Value *base = frozen_globals.at(binding);
        if (!base) {
            auto *table = pointer_field(offsetof(Invocation, buffers));
            base = memory(b.CreateLoad(b.getPtrTy(), b.CreateGEP(b.getPtrTy(), table, b.getInt64(binding))), 0);
        }
        auto *stride = binding_word(offsetof(Invocation, strides), binding);
        return b.CreateGEP(b.getInt8Ty(), base, b.CreateMul(wide, stride));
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
        auto *x = b.CreateZExt(xy[0], b.getInt64Ty()), *y = b.CreateZExt(xy[1], b.getInt64Ty());
        auto *width = binding_word(offsetof(Invocation, counts), binding);
        auto *height = binding_word(offsetof(Invocation, strides), binding);
        guard(b.CreateAnd(b.CreateICmpULT(x, width), b.CreateICmpULT(y, height)));
        auto *table = pointer_field(offsetof(Invocation, buffers));
        auto *base = memory(b.CreateLoad(b.getPtrTy(), b.CreateGEP(b.getPtrTy(), table, b.getInt64(binding))), 0);
        return b.CreateGEP(b.getFloatTy(), base, b.CreateMul(b.CreateAdd(b.CreateMul(y, width), x), b.getInt64(4)));
    }
    Values load_words(llvm::Value *address, ir::Type type, bool padded = false, bool host_bool = false,
                      unsigned scope = 1) {
        Values result;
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
    void store_words(llvm::Value *address, ir::Type type, const Values &values, bool padded = false,
                     unsigned scope = 1) {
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
    void assign(ir::NodeId id, const Values &values) {
        for (std::size_t i = 0; i < values.size(); ++i) b.CreateStore(values[i], locals.at(id).at(i));
    }
    llvm::Value *binary(ir::BinaryOp op, Kind kind, llvm::Value *a, llvm::Value *v) {
        const bool fp = kind == Kind::f32, sign = kind == Kind::i32;
        using Op = ir::BinaryOp;
#ifndef NDEBUG
        if (!fp && (op == Op::divide || op == Op::modulo)) {
            auto *valid = b.CreateICmpNE(v, b.getInt32(0));
            if (sign)
                valid = b.CreateAnd(valid, b.CreateNot(b.CreateAnd(b.CreateICmpEQ(a, b.getInt32(0x80000000u)),
                                                                   b.CreateICmpEQ(v, b.getInt32(0xffffffffu)))));
            guard(valid, 2);
        }
#endif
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
            return b.CreateShl(a, b.CreateAnd(v, b.getInt32(31)));
        case Op::shift_right:
            return b.CreateLShr(a, b.CreateAnd(v, b.getInt32(31)));
        }
        throw std::runtime_error("unsupported CPU binary operation");
    }
    Values expression(ir::NodeId id) {
        const auto &n = source.node(id);
        using N = ir::NodeKind;
        if (n.kind == N::trace_closest || n.kind == N::trace_occluded)
            return {b.CreateICmpNE(b.CreateLoad(b.getInt32Ty(), locals.at(id).front()), b.getInt32(0))};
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
            const unsigned offset = n.index == static_cast<unsigned>(ir::TraceResultKind::distance)       ? 1u
                                    : n.index == static_cast<unsigned>(ir::TraceResultKind::instance_id)  ? 2u
                                    : n.index == static_cast<unsigned>(ir::TraceResultKind::primitive_id) ? 3u
                                                                                                          : 4u;
            for (unsigned lane = 0; lane < n.type.scalar_count(); ++lane) {
                auto *value = b.CreateLoad(b.getInt32Ty(), locals.at(trace).at(offset + lane));
                result.push_back(from_word(value, n.type.scalar));
            }
            return result;
        }
        case N::constant:
            for (unsigned i = 0; i < n.type.scalar_count(); ++i)
                result.push_back(from_word(b.getInt32(n.immediate[i]), n.type.scalar));
            break;
        case N::unary: {
            auto values = expression(n.operands[0]);
            for (auto *value : values) {
                if (n.unary == ir::UnaryOp::negate)
                    result.push_back(n.type.scalar == Kind::f32 ? b.CreateFNeg(value) : b.CreateNeg(value));
                else
                    result.push_back(b.CreateNot(value));
            }
            break;
        }
        case N::binary: {
            const auto type = source.node(n.operands[0]).type;
            auto a = expression(n.operands[0]), v = expression(n.operands[1]);
            if (type.is_matrix() && n.binary == ir::BinaryOp::multiply) {
                for (unsigned col = 0; col < type.columns; ++col)
                    for (unsigned row = 0; row < type.lanes; ++row) {
                        llvm::Value *sum = llvm::ConstantFP::get(b.getFloatTy(), 0.0);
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
                    out = input == Kind::f32 ? b.CreateFCmpUNE(v, llvm::ConstantFP::get(b.getFloatTy(), 0))
                                             : b.CreateICmpNE(v, llvm::ConstantInt::get(v->getType(), 0));
                } else if (n.type.scalar == Kind::f32 && input != Kind::f32)
                    out = input == Kind::i32 ? b.CreateSIToFP(v, b.getFloatTy()) : b.CreateUIToFP(v, b.getFloatTy());
                else if (input == Kind::bool_)
                    out = b.CreateZExt(v, b.getInt32Ty());
                else if (input == Kind::f32 && n.type.scalar != Kind::f32) {
                    const bool sign = n.type.scalar == Kind::i32;
                    auto *value = v;
#ifndef NDEBUG
                    auto *trunc =
                        llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::trunc, {b.getFloatTy()});
                    value = b.CreateCall(trunc, {v});
                    auto *lo = llvm::ConstantFP::get(b.getFloatTy(), sign ? -2147483648.0 : 0.0);
                    auto *hi = llvm::ConstantFP::get(b.getFloatTy(), sign ? 2147483648.0 : 4294967296.0);
                    guard(b.CreateAnd(b.CreateFCmpOGE(value, lo), b.CreateFCmpOLT(value, hi)), 2);
#endif
                    out = sign ? b.CreateFPToSI(value, b.getInt32Ty()) : b.CreateFPToUI(value, b.getInt32Ty());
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
            result.push_back(field(offsetof(Invocation, ids) + 4 * (base + n.index), b.getInt32Ty()));
            break;
        }
        case N::buffer_size:
            result.push_back(b.CreateTrunc(binding_word(offsetof(Invocation, counts), n.index), b.getInt32Ty()));
            break;
        case N::buffer_read:
            result = load_words(buffer(n.index, expression(n.operands[0])[0]), n.type, true, false,
                                resource_scopes.at(n.index));
            // A field shared by every element is constant for any valid index.
            // Keep the bounds guard, including when all fields fold away.
            for (std::size_t i = 0; i < frozen_words.at(n.index).size(); ++i)
                if (const auto value = frozen_words[n.index][i])
                    result[i] = from_word(b.getInt32(*value), n.type.scalar);
            break;
        case N::uniform_read:
            result =
                load_words(buffer(n.index, b.getInt32(0)), n.type, true, n.type.is_bool(), resource_scopes.at(n.index));
            break;
        case N::texture_size:
            result.push_back(b.CreateTrunc(
                binding_word(n.immediate[0] == 0 ? offsetof(Invocation, counts) : offsetof(Invocation, strides),
                             n.index),
                b.getInt32Ty()));
            break;
        case N::texture_read:
            result = load_words(texture(n.index, expression(n.operands[0])), n.type, false, false,
                                resource_scopes.at(n.index));
            break;
        case N::texture_sample_level: {
            auto uv = expression(n.operands[0]), lod = expression(n.operands[1]);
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
            auto *status = b.CreateLoad(b.getInt32Ty(), pointer_field(offsetof(Invocation, status)));
            // Preserve the helper's error category.
            auto *valid = llvm::BasicBlock::Create(context, "sample.valid", function);
            auto *invalid = llvm::BasicBlock::Create(context, "sample.invalid", function);
            b.CreateCondBr(b.CreateICmpEQ(status, b.getInt32(0)), valid, invalid);
            b.SetInsertPoint(invalid);
            b.CreateRetVoid();
            b.SetInsertPoint(valid);
            result = load_words(output, n.type);
            break;
        }
        case N::private_read:
        case N::shared_read:
            result = load_words(array(n.kind == N::shared_read, n.index, expression(n.operands[0])[0]), n.type);
            break;
        case N::intrinsic: {
            std::vector<Values> args;
            for (unsigned i = 0; i < ir::intrinsic_arity(n.intrinsic); ++i) args.push_back(expression(n.operands[i]));
            constexpr const char *names[] = {"sqrtf", "sinf", "cosf", "floorf", "atan2f", "acosf",
                                             "expf",  "",     "powf", "exp2f",  "log2f",  "fmaf"};
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                if (n.intrinsic == ir::IntrinsicOp::isfinite) {
                    auto *bits = b.CreateAnd(b.CreateBitCast(args[0][lane], b.getInt32Ty()), b.getInt32(0x7f800000));
                    result.push_back(b.CreateICmpNE(bits, b.getInt32(0x7f800000)));
                } else {
                    Values arguments;
                    for (const auto &a : args) arguments.push_back(a[lane]);
                    // These LLVM operations retain IEEE rounding without an
                    // external libm call or permission to reassociate arithmetic.
                    const auto native = n.intrinsic == ir::IntrinsicOp::sqrt    ? llvm::Intrinsic::sqrt
                                        : n.intrinsic == ir::IntrinsicOp::floor ? llvm::Intrinsic::floor
                                        : n.intrinsic == ir::IntrinsicOp::fma   ? llvm::Intrinsic::fma
                                                                                : llvm::Intrinsic::not_intrinsic;
                    if (native != llvm::Intrinsic::not_intrinsic) {
                        auto *math = llvm::Intrinsic::getOrInsertDeclaration(&module, native, {b.getFloatTy()});
                        result.push_back(b.CreateCall(math, arguments));
                        continue;
                    }
                    std::vector<llvm::Type *> types(arguments.size(), b.getFloatTy());
                    auto callee = module.getOrInsertFunction(names[static_cast<unsigned>(n.intrinsic)],
                                                             llvm::FunctionType::get(b.getFloatTy(), types, false));
                    // DSL math exposes only its IEEE floating-point result;
                    // errno and the host floating-point exception flags are not
                    // shader state. Keep strict FP flags while allowing CSE.
                    auto *math = llvm::cast<llvm::Function>(callee.getCallee());
                    math->setMemoryEffects(llvm::MemoryEffects::none());
                    math->addFnAttr(llvm::Attribute::NoUnwind);
                    math->addFnAttr(llvm::Attribute::WillReturn);
                    result.push_back(b.CreateCall(callee, arguments));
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
            auto *address =
                s.kind == S::buffer_write ? buffer(s.index, index) : array(s.kind == S::shared_write, s.index, index);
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
            llvm::Value *first{}, *last{}, *step{};
            std::array<llvm::Value *, 3> storage{};
            if (s.kind == S::for_) {
                first = expression(s.operands[1])[0];
                last = expression(s.operands[2])[0];
                step = expression(s.operands[3])[0];
                if (resumable) {
                    storage = loop_storage.at(&s);
                    b.CreateStore(first, storage[0]);
                    b.CreateStore(last, storage[1]);
                    b.CreateStore(step, storage[2]);
                }
            }
            auto *predecessor = b.GetInsertBlock();
            auto *head = llvm::BasicBlock::Create(context, "loop.test", function);
            auto *body = llvm::BasicBlock::Create(context, "loop.body", function);
            auto *next = llvm::BasicBlock::Create(context, "loop.next", function);
            auto *end = llvm::BasicBlock::Create(context, "loop.end", function);
            b.CreateBr(head);
            b.SetInsertPoint(head);
            memo.clear();
            llvm::PHINode *counter{};
            llvm::Value *condition = b.getTrue();
            if (s.kind == S::for_) {
                if (resumable)
                    condition = b.CreateICmpULT(b.CreateLoad(b.getInt32Ty(), storage[0]),
                                                b.CreateLoad(b.getInt32Ty(), storage[1]));
                else {
                    counter = b.CreatePHI(b.getInt32Ty(), 2);
                    counter->addIncoming(first, predecessor);
                    condition = b.CreateICmpULT(counter, last);
                }
            } else if (s.kind == S::while_)
                condition = expression(s.operands[0])[0];
            b.CreateCondBr(condition, body, end);
            b.SetInsertPoint(body);
            tick();
            if (counter)
                assign(s.operands[0], {counter});
            else if (s.kind == S::for_)
                assign(s.operands[0], {b.CreateLoad(b.getInt32Ty(), storage[0])});
            loops.emplace_back(end, next);
            block(s.body);
            loops.pop_back();
            if (!b.GetInsertBlock()->getTerminator()) b.CreateBr(next);
            b.SetInsertPoint(next);
            if (counter)
                counter->addIncoming(b.CreateAdd(counter, step), next);
            else if (s.kind == S::for_)
                b.CreateStore(
                    b.CreateAdd(b.CreateLoad(b.getInt32Ty(), storage[0]), b.CreateLoad(b.getInt32Ty(), storage[2])),
                    storage[0]);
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
    void segment(unsigned number, std::size_t begin, std::size_t end) {
        function =
            llvm::Function::Create(llvm::FunctionType::get(b.getVoidTy(), {b.getPtrTy()}, false),
                                   llvm::GlobalValue::ExternalLinkage, entry_prefix + std::to_string(number), module);
        invocation = function->getArg(0);
        auto *entry = llvm::BasicBlock::Create(context, "entry", function);
        b.SetInsertPoint(entry);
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
        for (const auto &node : source.nodes) {
            locals[node.id].clear();
            if (node.kind != ir::NodeKind::local && !stored_effect(node.kind)) continue;
            for (unsigned i = 0; i < storage_words(node); ++i) {
                llvm::Value *address;
                if (persistent)
                    address = word(pointer_field(offsetof(Invocation, locals)), b.getInt64(offsets[node.id] + i));
                else
                    address = b.CreateAlloca(stored_effect(node.kind) && node.kind != ir::NodeKind::atomic_fetch_add
                                                 ? b.getInt32Ty()
                                                 : scalar(node.type.scalar));
                locals[node.id].push_back(address);
            }
        }
        if (persistent)
            iterations = word(pointer_field(offsetof(Invocation, locals)), b.getInt64(iteration_word));
        else {
            iterations = b.CreateAlloca(b.getInt32Ty());
            b.CreateStore(b.getInt32(0), iterations);
        }
        if (resumable) {
            auto *scratch = pointer_field(offsetof(Invocation, locals));
            continuation = word(scratch, b.getInt64(continuation_word));
            // Stable source order also keeps the persistent object-cache key
            // independent of host addresses and unordered-map iteration order.
            for (const auto &block : source.blocks)
                for (const auto &statement : block.statements)
                    if (statement.kind == ir::StatementKind::for_) {
                        const auto offset = loop_offsets.at(&statement);
                        loop_storage.emplace(&statement,
                                             std::array<llvm::Value *, 3>{word(scratch, b.getInt64(offset)),
                                                                          word(scratch, b.getInt64(offset + 1)),
                                                                          word(scratch, b.getInt64(offset + 2))});
                    }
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
                              bool fast_math, std::span<const FrozenBuffer> frozen, std::string_view entry_prefix) {
    Lowering lower{source, context, module, frozen, entry_prefix};
    if (fast_math) {
        llvm::FastMathFlags flags;
        flags.setFast();
        lower.b.setFastMathFlags(flags);
    }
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
} // namespace runes::cpu::internal
