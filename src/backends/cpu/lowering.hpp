#pragma once

#include <cstddef>
#include <span>
#include <string_view>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm
namespace runes::ir {
struct Function;
}

namespace runes::cpu::internal {
struct FrozenBuffer;
struct LoweringResult {
    unsigned segment_count{};
    std::size_t local_words{}, private_words{}, shared_words{};
    bool resumable{};
    std::size_t continuation_word{};
};

// Context and Module remain owned by the compiler, including optimization and JIT handoff.
[[nodiscard]] LoweringResult lower_function(const ir::Function &, llvm::LLVMContext &, llvm::Module &, bool fast_math,
                                            std::span<const FrozenBuffer> = {},
                                            std::string_view entry_prefix = "runes_cpu_entry_",
                                            unsigned vector_width = 1);
} // namespace runes::cpu::internal
