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
    if constexpr (RegisteredStruct<T>) {
        std::size_t index = 0;
        for_each_member<T>([&](auto member) {
            visit_data_words(value.*member.pointer, offset + data_layout<T>().fields[index++].offset, visit);
        });
    } else if constexpr (fixed_array<T>::value) {
        using E = typename fixed_array<T>::element_type;
        for (std::size_t i = 0; i < fixed_array<T>::size; ++i)
            visit_data_words(value[i], offset + i * data_layout<E>().size, visit);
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
    if constexpr (RegisteredStruct<T>) {
        std::size_t index = 0;
        for_each_member<T>([&](auto member) {
            const auto &field = data_layout<T>().fields[index++];
            unpack_data(value.*member.pointer, bytes.subspan(field.offset, field.type->size));
        });
    } else if constexpr (fixed_array<T>::value) {
        using E = typename fixed_array<T>::element_type;
        for (std::size_t i = 0; i < fixed_array<T>::size; ++i)
            unpack_data(value[i], bytes.subspan(i * data_layout<E>().size, data_layout<E>().size));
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
    for (std::size_t i = 0; i < values.size(); ++i) {
        auto source = bytes.subspan(i * storage_stride<T>, storage_stride<T>);
        if constexpr (DslPrimitive<T>) {
            std::memcpy(&values[i], source.data(), sizeof(T));
        } else {
            unpack_data(values[i], source);
        }
    }
}

template <DataType T> [[nodiscard]] std::vector<std::uint32_t> semantic_words(std::span<const T> values) {
    std::vector<std::uint32_t> result;
    if (values.size() > result.max_size() / data_layout<T>().scalar_count)
        throw std::length_error{"semantic data size exceeds the storage limit"};
    result.reserve(values.size() * data_layout<T>().scalar_count);
    for (const auto &value : values)
        visit_data_words(value, 0, [&](std::size_t, std::uint32_t word) { result.push_back(word); });
    return result;
}

} // namespace runes::detail
