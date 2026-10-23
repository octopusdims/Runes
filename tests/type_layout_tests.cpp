#include <runes/detail/data_io.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace fixture {
struct Flags {
    bool enabled{true};
    runes::bool3 mask{true, false, true};
};
struct Particle {
    std::uint32_t id{7};
    runes::float3 position{1, 2, 3};
    Flags flags;
    std::array<float, 3> weights{4, 5, 6};
    runes::float2x2 transform;
    std::uint32_t indices[2]{8, 9};
};
struct Wide {
    float a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t;
};
struct Different {
    std::uint32_t label;
};
struct SameSize {
    std::uint32_t index;
};
} // namespace fixture

RUNES_STRUCT(fixture::Flags, enabled, mask);
RUNES_STRUCT(fixture::Particle, id, position, flags, weights, transform, indices);
RUNES_STRUCT(fixture::Wide, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t);
RUNES_STRUCT(fixture::Different, label);
RUNES_STRUCT(fixture::SameSize, index);

static_assert(runes::data_layout<float>().fields.empty());
static_assert(runes::data_layout<runes::float3>().size == 16);
static_assert(runes::data_layout<std::tuple<bool, runes::float3>>().fields[1].offset == 16);
static_assert(runes::data_layout<fixture::Flags>().size == 32);
static_assert(runes::data_layout<fixture::Flags>().fields[1].offset == 16);
static_assert(runes::data_layout<fixture::Particle>().fields[1].offset == 16);
static_assert(runes::data_layout<fixture::Particle>().fields[2].offset == 32);
static_assert(runes::data_layout<fixture::Particle>().fields[3].offset == 64);
static_assert(runes::data_layout<fixture::Particle>().fields[4].offset == 80);
static_assert(runes::data_layout<fixture::Particle>().fields[5].offset == 96);
static_assert(runes::data_layout<fixture::Particle>().size == 112);
static_assert(runes::data_layout<fixture::Particle>().alignment == 16);
static_assert(runes::data_layout<fixture::Particle>().scalar_count == 17);
static_assert(runes::data_layout<fixture::Wide>().fields.size() == 20);
static_assert(runes::member_index<fixture::Wide, &fixture::Wide::t>() == 19);
static_assert(!runes::same_layout(runes::data_layout<fixture::Different>(), runes::data_layout<fixture::SameSize>()));
static_assert(!runes::DataType<float *> && !runes::DataType<const float> && !runes::DataType<double>);
static_assert(!runes::DataType<std::array<float, 0>> && !runes::DataType<runes::Vec<double, 3>>);
static_assert(runes::detail::storage_stride<runes::float3> == sizeof(runes::float3));
static_assert(runes::detail::storage_stride<bool> == sizeof(bool));

template <typename T> struct Field {
    T value;
};
struct Factory {
    const fixture::Wide &value;
    template <auto Pointer> auto get() const { return Field{value.*Pointer}; }
};

int main() {
    const auto require = [](bool ok) {
        if (!ok) throw std::runtime_error{"type layout contract failed"};
    };
    fixture::Wide wide{};
    wide.t = 21;
    runes::struct_traits<fixture::Wide>::member_views<Field> fields{Factory{wide}};
    require(fields.t.value == 21);

    // Poison host padding: equal semantic values must produce equal storage
    // and cache words regardless of their original object representation.
    fixture::Particle a, b;
    std::memset(&a, 0x55, sizeof(a));
    std::memset(&b, 0xaa, sizeof(b));
    const auto initialize = [](fixture::Particle &p) {
        p.id = 7;
        p.position = runes::float3{1, 2, 3};
        p.flags.enabled = true;
        p.flags.mask = runes::bool3{true, false, true};
        p.weights = {4, 5, 6};
        p.transform = {};
        p.transform(1, 0) = -2.0f;
        p.indices[0] = 8;
        p.indices[1] = 9;
    };
    initialize(a);
    initialize(b);
    const auto packed_a = runes::detail::pack_storage<fixture::Particle>(std::span{&a, 1});
    const auto packed_b = runes::detail::pack_storage<fixture::Particle>(std::span{&b, 1});
    require(packed_a == packed_b && packed_a.size() == 112);
    require(packed_a[4] == std::byte{0} && packed_a[28] == std::byte{0});
    require(packed_a[32] == std::byte{1} && packed_a[33] == std::byte{0});
    const auto words_a = runes::detail::semantic_words<fixture::Particle>(std::span{&a, 1});
    const auto words_b = runes::detail::semantic_words<fixture::Particle>(std::span{&b, 1});
    require(words_a == words_b && words_a.size() == 17);
    fixture::Particle result;
    runes::detail::unpack_storage<fixture::Particle>(packed_a, std::span{&result, 1});
    require(result.id == 7 && result.position == a.position && result.flags.mask == a.flags.mask &&
            result.flags.enabled && result.weights == a.weights && result.transform == a.transform &&
            result.indices[1] == 9);
    bool rejected = false;
    try {
        runes::detail::unpack_storage<fixture::Particle>(std::span{packed_a}.first(4), std::span{&result, 1});
    } catch (const std::length_error &) {
        rejected = true;
    }
    require(rejected);
    std::cout << "type layouts and host conversion passed\n";
}
