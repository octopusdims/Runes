#include <runes/ast/function.hpp>
#include "function_hash.hpp"

namespace runes::ast {
std::uint64_t stable_hash(const Function &function) { return detail::FunctionHash{}.hash(function); }
} // namespace runes::ast
