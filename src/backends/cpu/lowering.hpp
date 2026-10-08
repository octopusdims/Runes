#pragma once

#include <cstddef>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm
namespace runes::ir {
struct Function;
}

namespace runes::cpu::internal {
struct LoweringResult {
    unsigned segment_count{};
    std::size_t local_words{}, private_words{}, shared_words{};
    bool resumable{};
    std::size_t continuation_word{};
};

// Context and Module remain owned by the compiler, including optimization and JIT handoff.
[[nodiscard]] LoweringResult lower_function(const ir::Function &, llvm::LLVMContext &, llvm::Module &, bool fast_math);
} // namespace runes::cpu::internal
