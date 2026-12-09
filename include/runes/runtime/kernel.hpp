#pragma once
#include <runes/runtime/entry.hpp>
namespace runes {
class Kernel : public RecordedEntry {
    explicit Kernel(RecordedEntry entry) : RecordedEntry{std::move(entry)} {}
  public:
    [[nodiscard]] static std::expected<Kernel, Error> create(dsl::Function recording);
    [[nodiscard]] static std::expected<Kernel, Error> create(ir::Function function);
};
} // namespace runes
