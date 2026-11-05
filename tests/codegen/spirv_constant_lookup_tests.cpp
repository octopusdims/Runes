#include "../common/recording.hpp"
#include <runes/dsl.hpp>
#include <runes/codegen/spirv.hpp>
#include "codegen/spirv_generator.hpp"

#include <array>
#include <bit>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}

codegen::SpirvArtifact compile(const ir::Function &function, bool fast = false, bool immutable = true) {
    const auto valid = ir::validate(function);
    if (!valid) throw std::runtime_error{valid.error().describe()};
    auto artifact = codegen::compile_spirv(function, {.fast_math = fast, .immutable_locals = immutable});
    if (!artifact) throw std::runtime_error{artifact.error().describe()};
    check(!artifact->words.empty(), "Compilation produced no validated binary");
    return std::move(*artifact);
}

std::size_t occurrences(std::string_view text, std::string_view token) {
    std::size_t count = 0, offset = 0;
    while ((offset = text.find(token, offset)) != std::string_view::npos) {
        ++count;
        offset += token.size();
    }
    return count;
}

using Key = codegen::detail::SpirvConstantKey;
using Entry = std::pair<Key, std::string>;
struct CountingIndex {
    std::unordered_map<std::string, Key> entries;
    mutable std::size_t lookups{};
    auto find(const std::string &name) const {
        ++lookups;
        return entries.find(name);
    }
    auto end() const { return entries.end(); }
};

void bounded_queries() {
    using S = runes::ScalarKind;
    constexpr std::array types{runes::Type{S::f32}, runes::Type{S::u32}, runes::Type{S::i32}, runes::Type{S::f32, 4},
                               runes::Type{S::f32, 3, 3}};
    constexpr std::array<std::uint32_t, 12> words{0u,          0x80000000u, 1u,          0x80000001u,
                                                  0x00800000u, 0x3f800000u, 0xbf800000u, 0x7f800000u,
                                                  0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u};
    for (const unsigned pool_size : {128u, 512u, 2048u, 8192u}) {
        std::map<Key, std::string> forward;
        CountingIndex reverse;
        std::vector<std::string> special_names;
        const auto add = [&](Key key) {
            if (const auto found = forward.find(key); found != forward.end()) return found->second;
            const auto name = "%constant" + std::to_string(forward.size());
            forward.emplace(key, name);
            reverse.entries.emplace(name, key);
            return name;
        };
        for (auto type : types)
            for (auto word : words) special_names.push_back(add({type, word}));
        for (unsigned i = 0; i < pool_size; ++i) add({types[0], 0x40000000u + i});

        const auto query = [&](runes::Type type, const std::string &x, const std::string &y) {
            // Independent oracle: the original ordered map scan. In particular,
            // this does not sort the operand names or repeat the new lookup logic.
            std::vector<Entry> expected;
            for (const auto &[key, name] : forward)
                if (key.first == type && (name == x || name == y)) expected.emplace_back(key, name);
            reverse.lookups = 0;
            const auto actual = codegen::detail::matching_spirv_constants(reverse, type, x, y);
            check(std::vector<Entry>(actual.begin(), actual.end()) == expected,
                  "Reverse lookup changed the ordered typed candidates");
            check(actual.count <= 2, "A query returned more than its two operands");
            check(reverse.lookups == (x == y ? 1u : 2u), "Query cost grew with constant pool size");
        };
        for (auto type : types) {
            for (const auto &x : special_names) {
                query(type, x, x);
                query(type, x, "%ordinary_runtime_value");
                query(type, "%constant_null_not_in_forward_map", x);
            }
            for (std::size_t i = 0; i < special_names.size(); ++i) {
                const auto &x = special_names[i], &y = special_names[special_names.size() - i - 1];
                query(type, x, y);
                query(type, y, x);
            }
            query(type, "%missing_a", "%missing_b");
        }
    }
}

void typed_interning() {
    const Kernel1D kernel = [](BufferRead<float> input, BufferWrite<std::uint32_t> output,
                               BufferWrite<std::int32_t> signed_output) {
        output.write(0u, 0x3f800000u);
        signed_output.write(0u, std::int32_t{0x3f800000});
        const auto x = input.read(0u);
        output.write(1u, cast<std::uint32_t>(x < 1.f));
        output.write(2u, cast<std::uint32_t>(x > 1.f));
        output.write(3u, bitcast<std::uint32_t>(def(1.f)));
    };
    const auto artifact = compile(runes::tests::executable(kernel));
    // Decode only the standard SPIR-V type/constant records needed by this
    // assertion, without fixing result IDs, declaration order, or whole binaries.
    constexpr std::uint16_t type_int = 21, type_float = 22, constant = 43;
    std::map<std::uint32_t, runes::ScalarKind> types;
    std::map<std::pair<std::uint32_t, std::uint32_t>, unsigned> constants;
    for (std::size_t offset = 5; offset < artifact.words.size();) {
        const auto header = artifact.words[offset], size = header >> 16;
        const auto opcode = static_cast<std::uint16_t>(header);
        check(size && offset + size <= artifact.words.size(), "Malformed instruction extent");
        if (opcode == type_float && size == 3 && artifact.words[offset + 2] == 32)
            types[artifact.words[offset + 1]] = runes::ScalarKind::f32;
        if (opcode == type_int && size == 4 && artifact.words[offset + 2] == 32)
            types[artifact.words[offset + 1]] =
                artifact.words[offset + 3] ? runes::ScalarKind::i32 : runes::ScalarKind::u32;
        if (opcode == constant && size == 4) ++constants[{artifact.words[offset + 1], artifact.words[offset + 3]}];
        offset += size;
    }
    std::set<runes::ScalarKind> matching_types;
    for (const auto &[key, count] : constants) {
        check(count == 1, "Repeated typed constants were emitted more than once");
        if (key.second == 0x3f800000u && types.contains(key.first)) matching_types.insert(types.at(key.first));
    }
    check(matching_types == std::set{runes::ScalarKind::f32, runes::ScalarKind::u32, runes::ScalarKind::i32},
          "Equal raw words in different scalar types were conflated");
}

void ordered_literal_choice() {
    struct Case {
        std::uint32_t x, y;
        bool native;
    };
    constexpr std::array cases{Case{0u, 0x3f800000u, false},         Case{0x3f800000u, 0u, false},
                               Case{0x80000000u, 0x3f800000u, true}, Case{0x3f800000u, 0x80000000u, true},
                               Case{0x7fc12345u, 0xbf800000u, true}, Case{0xbf800000u, 0x7fc12345u, true},
                               Case{0u, 0x80000000u, false},         Case{0x3f800000u, 0x3f800000u, true}};
    for (auto entry : cases) {
        const Kernel1D kernel = [entry](BufferWrite<std::uint32_t> output) {
            output.write(0u,
                         cast<std::uint32_t>(def(std::bit_cast<float>(entry.x)) < def(std::bit_cast<float>(entry.y))));
        };
        const auto artifact = compile(runes::tests::executable(kernel));
        check(occurrences(artifact.assembly, "OpFOrdLessThan ") == (entry.native ? 1u : 0u),
              "First eligible literal no longer follows the original typed-key order");
    }
}

void minmax_continuation() {
    for (auto word : {1u, 0x7fc12345u, 0x80000001u, 0xffc12345u}) {
        const Kernel1D kernel = [word](BufferRead<float> input, BufferWrite<float> output) {
            const auto x = input.read(0u);
            const auto bound = def(std::bit_cast<float>(word));
            output.write(0u, min(x, bound));
            output.write(1u, max(bound, x));
        };
        const auto artifact = compile(runes::tests::executable(kernel));
        const bool nonnegative = (word & 0x80000000u) == 0u;
        check(occurrences(artifact.assembly, " SMin ") == (nonnegative ? 1u : 0u) &&
                  occurrences(artifact.assembly, " SMax ") == (nonnegative ? 1u : 0u),
              "Non-eligible positive literals lost the min/max continuation fact");
    }
}

void public_boundary_corpus() {
    constexpr std::array<std::uint32_t, 16> words{
        0u,          0x80000000u, 1u,          0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
        0x3f800000u, 0xbf800000u, 0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0xff800001u};
    for (auto word : words)
        for (unsigned dynamic = 0; dynamic != 4; ++dynamic) {
            const auto a = std::bit_cast<float>(word), b = std::bit_cast<float>(word ^ 0x80000000u);
            const Kernel1D kernel = [=](BufferRead<float> input, BufferWrite<std::uint32_t> output,
                                        BufferWrite<uint4> vectors) {
                const Float x = dynamic & 1 ? input.read(0u) : def(a);
                const Float y = dynamic & 2 ? input.read(1u) : def(b);
                output.write(0u, cast<std::uint32_t>(x == y));
                output.write(1u, cast<std::uint32_t>(x != y));
                output.write(2u, cast<std::uint32_t>(x < y));
                output.write(3u, cast<std::uint32_t>(x <= y));
                output.write(4u, cast<std::uint32_t>(x > y));
                output.write(5u, cast<std::uint32_t>(x >= y));
                output.write(6u, bitcast<std::uint32_t>(min(x, y)));
                output.write(7u, bitcast<std::uint32_t>(max(x, y)));
                // cast(bool -> float) uses OpConstantNull, which is deliberately
                // separate from the declaration-interner's literal-zero entry.
                const auto null_select = cast<float>(input.read(2u) != 0.f);
                output.write(8u, cast<std::uint32_t>(null_select < y));
                output.write(9u, bitcast<std::uint32_t>(min(null_select, x)));
                const Float4 vx = float4{a, a, a, a}, vy = float4{b, b, b, b};
                vectors.write(0u, bitcast<uint4>(min(vx, vy)));
                vectors.write(1u, bitcast<uint4>(max(vx, vy)));
                vectors.write(2u, cast<uint4>(cast<bool4>(vx)));
            };
            for (bool fast : {false, true})
                for (bool immutable : {false, true}) {
                    const auto artifact = compile(runes::tests::executable(kernel), fast, immutable);
                    check(occurrences(artifact.assembly, "OpConstantNull ") != 0,
                          "Public boundary fixture did not exercise null constants");
                    check(occurrences(artifact.assembly, "OpConstantComposite ") != 0,
                          "Public boundary fixture did not exercise recursive vector constants");
                }
        }

    const Kernel1D matrix = [](BufferRead<float> input, BufferWrite<float> output) {
        const auto x = input.read(0u);
        const auto column = make_float3(x, x, x);
        const auto value = make_float3x3(column, column, column);
        output.write(0u, extract<0>(extract<0>(-value)));
    };
    const auto artifact = compile(runes::tests::executable(matrix));
    check(occurrences(artifact.assembly, "OpTypeMatrix ") != 0 && occurrences(artifact.assembly, "OpFSub ") != 0,
          "The separate matrix lowering path was not exercised");
}

void live_large_pool() {
    constexpr std::uint32_t count = 512;
    const Kernel1D kernel = [](BufferRead<float> input, BufferWrite<std::uint32_t> output) {
        const auto x = input.read(0u);
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto word = 0x3f800000u + (((i * 4051u) & (count - 1u)) << 10u);
            output.write(i, cast<std::uint32_t>(x < std::bit_cast<float>(word)));
        }
    };
    const auto function = runes::tests::executable(kernel);
    std::size_t comparisons = 0, stores = 0;
    for (const auto &node : function.nodes)
        comparisons += node.kind == ir::NodeKind::binary && node.binary == runes::BinaryOp::less;
    for (const auto &block : function.blocks)
        for (const auto &statement : block.statements) stores += statement.kind == ir::StatementKind::buffer_write;
    check(comparisons == count && stores == count, "Large pool lost observable comparisons or stores");
    const auto artifact = compile(function);
    check(occurrences(artifact.assembly, "OpFOrdLessThan ") == count,
          "Large pool no longer emitted each distinct normal-bound comparison");
}
} // namespace

int main() {
    try {
        bounded_queries();
        typed_interning();
        ordered_literal_choice();
        minmax_continuation();
        public_boundary_corpus();
        live_large_pool();
        std::cout << "SPIR-V typed constant lookup contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
