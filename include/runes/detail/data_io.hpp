#pragma once

#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include <runes/struct.hpp>

namespace runes::detail {

// Preserve the established host ABI for standalone primitives (notably bool
// uniforms). Aggregate storage always follows the canonical registered layout.
template <DataType T> inline constexpr std::size_t storage_stride = DslPrimitive<T> ? sizeof(T) : data_layout<T>().size;

template <DataType T, typename F> void visit_data_words(const T &value, std::size_t offset, F &&visit) {
    if constexpr (AggregateType<T>) {
        for_each_field(value, [&](std::size_t index, const auto &field) {
            visit_data_words(field, offset + data_layout<T>().member_offset(index), visit);
        });
    } else if constexpr (is_vec_v<T>) {
        for (std::size_t i = 0; i < is_vec<T>::size; ++i) visit_data_words(value[i], offset + i * 4, visit);
    } else if constexpr (is_float_matrix_v<T>) {
        for (std::size_t i = 0; i < is_float_matrix<T>::size; ++i)
            visit_data_words(value.columns[i], offset + i * data_layout<T>().size / is_float_matrix<T>::size, visit);
    } else if constexpr (std::same_as<T, bool>) {
        visit(offset, value ? 1u : 0u);
    } else {
        visit(offset, std::bit_cast<std::uint32_t>(value));
    }
}

template <DataType T> void unpack_data(T &value, std::span<const std::byte> bytes) {
    if constexpr (AggregateType<T>) {
        for_each_field(value, [&](std::size_t index, auto &field) {
            const auto &layout = data_layout<T>();
            unpack_data(field, bytes.subspan(layout.member_offset(index), layout.member_type(index).size));
        });
    } else if constexpr (is_vec_v<T>) {
        for (std::size_t i = 0; i < is_vec<T>::size; ++i) unpack_data(value[i], bytes.subspan(i * 4, 4));
    } else if constexpr (is_float_matrix_v<T>) {
        constexpr auto stride = data_layout<T>().size / is_float_matrix<T>::size;
        for (std::size_t i = 0; i < is_float_matrix<T>::size; ++i)
            unpack_data(value.columns[i], bytes.subspan(i * stride, stride));
    } else {
        std::uint32_t word;
        std::memcpy(&word, bytes.data(), 4);
        if constexpr (std::same_as<T, bool>)
            value = word != 0;
        else
            value = std::bit_cast<T>(word);
    }
}

template <DataType T> [[nodiscard]] std::vector<std::byte> pack_storage(std::span<const T> values) {
    if (values.size() > std::vector<std::byte>{}.max_size() / storage_stride<T>)
        throw std::length_error{"buffer allocation size exceeds the storage limit"};
    if constexpr (DslPrimitive<T> && data_layout<T>().kind != DataKind::boolean &&
                  sizeof(T) == data_layout<T>().scalar_count * sizeof(std::uint32_t)) {
        // Packed primitives already have the canonical storage representation.
        const auto bytes = std::as_bytes(values);
        return {bytes.begin(), bytes.end()};
    }
    std::vector<std::byte> result(values.size() * storage_stride<T>, std::byte{0});
    for (std::size_t i = 0; i < values.size(); ++i) {
        auto *destination = result.data() + i * storage_stride<T>;
        if constexpr (DslPrimitive<T> &&
                      (std::same_as<T, bool> || (is_vec_v<T> && data_layout<T>().kind == DataKind::boolean))) {
            // Existing standalone bool uniform layout is byte-based.
            if constexpr (std::same_as<T, bool>)
                destination[0] = std::byte(values[i] ? 1 : 0);
            else
                for (std::size_t j = 0; j < is_vec<T>::size; ++j) destination[j] = std::byte(values[i][j] ? 1 : 0);
        } else {
            visit_data_words(values[i], 0, [&](std::size_t offset, std::uint32_t word) {
                std::memcpy(destination + offset, &word, 4);
            });
        }
    }
    return result;
}

template <DataType T> void unpack_storage(std::span<const std::byte> bytes, std::span<T> values) {
    if (values.size() > bytes.size() / storage_stride<T> || bytes.size() != values.size() * storage_stride<T>)
        throw std::length_error{"download size does not match the data layout"};
    if constexpr (DslPrimitive<T>) {
        if (!bytes.empty()) std::memcpy(values.data(), bytes.data(), bytes.size());
    } else {
        for (std::size_t i = 0; i < values.size(); ++i)
            unpack_data(values[i], bytes.subspan(i * storage_stride<T>, storage_stride<T>));
    }
}

template <DataType T> [[nodiscard]] std::vector<std::uint32_t> semantic_words(std::span<const T> values) {
    std::vector<std::uint32_t> result;
    if (data_layout<T>().scalar_count && values.size() > result.max_size() / data_layout<T>().scalar_count)
        throw std::length_error{"semantic data size exceeds the storage limit"};
    result.reserve(values.size() * data_layout<T>().scalar_count);
    for (const auto &value : values)
        visit_data_words(value, 0, [&](std::size_t, std::uint32_t word) { result.push_back(word); });
    return result;
}

} // namespace runes::detail
