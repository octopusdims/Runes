#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace runes {

template<typename T, std::size_t N>
struct alignas(N == 3u || N == 4u ? sizeof(T) * 4u : sizeof(T) * N) Vec {
    static_assert(N >= 2u && N <= 4u);
    std::array<T, N> data{};

    constexpr Vec() noexcept = default;

    template<typename... U>
        requires(sizeof...(U) == N && (std::convertible_to<U, T> && ...))
    constexpr Vec(U... values) noexcept : data{static_cast<T>(values)...} {}

    [[nodiscard]] constexpr T &operator[](std::size_t i) noexcept { return data[i]; }
    [[nodiscard]] constexpr const T &operator[](std::size_t i) const noexcept { return data[i]; }
    [[nodiscard]] constexpr T &x() noexcept { return data[0]; }
    [[nodiscard]] constexpr const T &x() const noexcept { return data[0]; }
    [[nodiscard]] constexpr T &y() noexcept { return data[1]; }
    [[nodiscard]] constexpr const T &y() const noexcept { return data[1]; }
    [[nodiscard]] constexpr T &z() noexcept
        requires(N >= 3u)
    {
        return data[2];
    }
    [[nodiscard]] constexpr const T &z() const noexcept
        requires(N >= 3u)
    {
        return data[2];
    }
    [[nodiscard]] constexpr T &w() noexcept
        requires(N >= 4u)
    {
        return data[3];
    }
    [[nodiscard]] constexpr const T &w() const noexcept
        requires(N >= 4u)
    {
        return data[3];
    }
    [[nodiscard]] constexpr auto operator<=>(const Vec &) const = default;
};

template<std::size_t N>
using BoolVec = Vec<bool, N>;
template<std::size_t N>
using IntVec = Vec<std::int32_t, N>;
template<std::size_t N>
using UIntVec = Vec<std::uint32_t, N>;
template<std::size_t N>
using FloatVec = Vec<float, N>;

using bool2 = BoolVec<2>;
using bool3 = BoolVec<3>;
using bool4 = BoolVec<4>;
using int2 = IntVec<2>;
using int3 = IntVec<3>;
using int4 = IntVec<4>;
using uint2 = UIntVec<2>;
using uint3 = UIntVec<3>;
using uint4 = UIntVec<4>;
using float2 = FloatVec<2>;
using float3 = FloatVec<3>;
using float4 = FloatVec<4>;

template<std::size_t N>
struct alignas(16) FloatMatrix {
    static_assert(N >= 2u && N <= 4u);
    std::array<FloatVec<N>, N> columns{};
    [[nodiscard]] constexpr float &operator()(std::size_t row, std::size_t column) noexcept { return columns[column][row]; }
    [[nodiscard]] constexpr float operator()(std::size_t row, std::size_t column) const noexcept { return columns[column][row]; }
    [[nodiscard]] constexpr auto operator<=>(const FloatMatrix &) const = default;
};

using float2x2 = FloatMatrix<2>;
using float3x3 = FloatMatrix<3>;
using float4x4 = FloatMatrix<4>;

template<typename T>
struct is_vec : std::false_type {};

template<typename T, std::size_t N>
struct is_vec<Vec<T, N>> : std::true_type {
    using scalar_type = T;
    static constexpr std::size_t size = N;
};

template<typename T>
inline constexpr bool is_vec_v = is_vec<std::remove_cv_t<T>>::value;

template<typename T>
struct is_float_matrix : std::false_type {};

template<std::size_t N>
struct is_float_matrix<FloatMatrix<N>> : std::true_type {
    static constexpr std::size_t size = N;
};

template<typename T>
inline constexpr bool is_float_matrix_v =
    is_float_matrix<std::remove_cv_t<T>>::value;

template<typename T>
concept DslPrimitive = std::same_as<std::remove_cv_t<T>, bool> ||
                       std::same_as<std::remove_cv_t<T>, std::int32_t> ||
                       std::same_as<std::remove_cv_t<T>, std::uint32_t> ||
                       std::same_as<std::remove_cv_t<T>, float> || is_vec_v<T> ||
                       is_float_matrix_v<T>;

} // namespace runes
