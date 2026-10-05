#pragma once
#include <runes/ir.hpp>
#include <algorithm>
#include <optional>
#include <vector>

namespace runes::codegen::detail {
struct TileMatrixLayout { std::uint32_t m{}, n{}, k{}; };
struct TileMatrixStorage {
    std::vector<std::optional<TileMatrixLayout>> layouts;
    std::uint32_t a{}, b{}, output{};
    [[nodiscard]] bool used() const { return a != 0; }
};
inline TileMatrixStorage tile_matrix_storage(const ir::Function &function,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t subgroup,
    std::uint32_t group, std::size_t capacity) {
    TileMatrixStorage result;
    result.layouts.resize(function.tile_dots.size());
    if (!m || !n || !k || !subgroup || !group || group % subgroup) return result;
    std::uint64_t occupied=0;
    for (const auto &allocation:function.shared_allocations)
        occupied += std::uint64_t(allocation.count)*allocation.element_type.size_bytes();
    const auto pad=[](std::uint32_t size,std::uint32_t tile) -> std::uint64_t {
        return (std::uint64_t(size)+tile-1)/tile*tile;
    };
    for (std::size_t i=0;i<function.tile_dots.size();++i) {
        const auto &dot=function.tile_dots[i];
        if (!dot.fp16_inputs || dot.group_size!=group) continue;
        auto pm=pad(dot.m,m), pn=pad(dot.n,n), pk=pad(dot.k,k);
        auto a=std::max<std::uint64_t>(result.a,pm*pk);
        auto b=std::max<std::uint64_t>(result.b,pk*pn);
        auto out=std::max<std::uint64_t>(result.output,pm*pn);
        if (a>UINT32_MAX || b>UINT32_MAX || out>UINT32_MAX ||
            occupied+2*a+2*b+4*out>capacity) continue;
        result.a=static_cast<std::uint32_t>(a); result.b=static_cast<std::uint32_t>(b);
        result.output=static_cast<std::uint32_t>(out);
        result.layouts[i]=TileMatrixLayout{static_cast<std::uint32_t>(pm),
            static_cast<std::uint32_t>(pn),static_cast<std::uint32_t>(pk)};
    }
    return result;
}
}
