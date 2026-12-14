#include "spirv_generator.hpp"
#include "ir/uniformity.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <stdexcept>

namespace runes::codegen::detail {

std::string SpirvGenerator::id() { return "%r" + std::to_string(++next); }

std::string SpirvGenerator::type(T t) {
    if (auto it = types.find(t); it != types.end()) return it->second;
    const auto name = id();
    if (t.is_matrix()) {
        const auto column = type({t.scalar, t.lanes, 1});
        declarations << name << " = OpTypeMatrix " << column << ' ' << unsigned(t.columns) << '\n';
    } else if (t.is_vector()) {
        const auto scalar = type({t.scalar});
        declarations << name << " = OpTypeVector " << scalar << ' ' << unsigned(t.lanes) << '\n';
    } else {
        const char *op = t.scalar == S::void_   ? "OpTypeVoid"
                         : t.scalar == S::bool_ ? "OpTypeBool"
                         : t.scalar == S::f32   ? "OpTypeFloat 32"
                         : t.scalar == S::u32   ? "OpTypeInt 32 0"
                                                : "OpTypeInt 32 1";
        declarations << name << " = " << op << '\n';
    }
    return types[t] = name;
}

std::string SpirvGenerator::helper_type(const std::string &declaration) {
    auto [it, inserted] = helper_types.try_emplace(declaration);
    if (inserted) {
        it->second = id();
        declarations << it->second << " = " << declaration << '\n';
    }
    return it->second;
}

std::string SpirvGenerator::pointer(const std::string &t, const std::string &storage) {
    const auto key = storage + t;
    if (auto it = pointers.find(key); it != pointers.end()) return it->second;
    auto p = id();
    declarations << p << " = OpTypePointer " << storage << ' ' << t << '\n';
    return pointers[key] = p;
}

std::string SpirvGenerator::zero(const std::string &t) {
    if (auto it = nulls.find(t); it != nulls.end()) return it->second;
    auto z = id();
    declarations << z << " = OpConstantNull " << t << '\n';
    return nulls[t] = z;
}

std::string SpirvGenerator::constant(std::uint32_t word, T t) {
    const auto key = std::pair{t, word};
    if (auto it = constants.find(key); it != constants.end()) return it->second;
    auto n = id();
    const auto tid = type(t);
    if (t.is_vector()) {
        const auto scalar = constant(word, {t.scalar});
        declarations << n << " = OpConstantComposite " << tid;
        for (unsigned k = 0; k < t.lanes; ++k) declarations << ' ' << scalar;
    } else if (t.is_bool()) {
        declarations << n << " = " << (word ? "OpConstantTrue " : "OpConstantFalse ") << tid;
    } else if (t.scalar == S::f32) {
        const auto exponent = (word >> 23) & 255u;
        std::ostringstream literal;
        if (word >> 31) literal << '-';
        literal << (exponent ? "0x1." : "0x0.") << std::hex << std::setw(6) << std::setfill('0')
                << ((word & 0x7fffffu) << 1) << 'p' << std::dec << (exponent ? static_cast<int>(exponent) - 127 : -126);
        declarations << n << " = OpConstant " << tid << ' ' << literal.str();
    } else {
        declarations << n << " = OpConstant " << tid << ' ';
        if (t.scalar == S::i32)
            declarations << static_cast<std::int32_t>(word);
        else
            declarations << word;
    }
    declarations << '\n';
    constants[key] = n;
    constant_keys.emplace(n, key);
    return n;
}

SpirvGenerator::ConstantCandidates SpirvGenerator::matching_constants(T t, const std::string &x,
                                                                      const std::string &y) const {
    return matching_spirv_constants(constant_keys, t, x, y);
}

std::string SpirvGenerator::array_type(const std::string &tid, std::uint32_t count) {
    auto key = tid + ':' + std::to_string(count);
    if (auto it = arrays.find(key); it != arrays.end()) return it->second;
    auto n = id();
    auto size = constant(count);
    declarations << n << " = OpTypeArray " << tid << ' ' << size << '\n';
    return arrays[key] = n;
}

std::string SpirvGenerator::array_type(T t, std::uint32_t count) { return array_type(type(t), count); }

T SpirvGenerator::io_type(T t) {
    if (t.is_bool()) t.scalar = S::u32;
    return t;
}

} // namespace runes::codegen::detail
