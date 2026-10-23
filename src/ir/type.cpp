#include <runes/ir/type.hpp>

namespace runes::ir {

std::string Type::to_string() const {
    if (aggregate) {
        if (aggregate->kind == DataKind::structure) return std::string{aggregate->name};
        return type_from_layout(*aggregate->element).to_string() + "[" + std::to_string(aggregate->extent) + "]";
    }
    std::string base;
    switch (scalar) {
    case ScalarKind::void_:
        base = "void";
        break;
    case ScalarKind::bool_:
        base = "bool";
        break;
    case ScalarKind::i32:
        base = "i32";
        break;
    case ScalarKind::u32:
        base = "u32";
        break;
    case ScalarKind::f32:
        base = "f32";
        break;
    }
    if (lanes > 1u) {
        base += 'x' + std::to_string(lanes);
    }
    if (columns > 1u) {
        base += 'x' + std::to_string(columns);
    }
    return base;
}

std::size_t Type::size_bytes() const {
    if (aggregate) return aggregate->size;
    if (is_void()) {
        return 0u;
    }
    // Runes' canonical word-based storage ABI pads three-lane vectors to four.
    // Backends adapt their native types to this ABI; it is not a claim about every GPU ABI.
    const auto storage_lanes = lanes == 3u ? 4u : lanes;
    return static_cast<std::size_t>(storage_lanes) * columns * sizeof(std::uint32_t);
}

} // namespace runes::ir
