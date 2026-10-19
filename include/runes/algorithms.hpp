#pragma once
#include <runes/algorithms/host.hpp>
#include <runes/runtime.hpp>
#include <runes/compute.hpp>
#include <runes/math/functions.hpp>
#include <limits>

namespace runes::algorithms {
enum class Access { read, write };
struct Range {
    std::shared_ptr<runes::detail::BufferState> state;
    std::size_t begin, end;
};
template <DslPrimitive T, Access A> struct ArrayView {
    Buffer<T> buffer;
    std::size_t offset{}, count{};
    using value_type = T;
    static constexpr auto access = A;
    auto ranges() const { return std::array{Range{buffer.state(), offset * sizeof(T), (offset + count) * sizeof(T)}}; }
    template <class I>
    auto read(I i) const
        requires(A == Access::read)
    {
        return buffer->read(static_cast<std::uint32_t>(offset) + i);
    }
    template <class I, class V>
    void write(I i, V v) const
        requires(A == Access::write)
    {
        buffer->write(static_cast<std::uint32_t>(offset) + i, v);
    }
};
template <std::size_t N, Access A> struct SoAView {
    std::array<Buffer<float>, N> components;
    std::size_t offset{}, count{};
    using value_type = FloatVec<N>;
    static constexpr auto access = A;
    auto ranges() const {
        std::array<Range, N> r;
        for (std::size_t i = 0; i < N; ++i)
            r[i] = {components[i].state(), offset * sizeof(float), (offset + count) * sizeof(float)};
        return r;
    }
    template <class I>
    auto read(I i) const
        requires(A == Access::read)
    {
        return [&]<std::size_t... C>(std::index_sequence<C...>) {
            return dsl::detail::make_vector<float, N>(components[C]->read(static_cast<std::uint32_t>(offset) + i)...);
        }(std::make_index_sequence<N>{});
    }
    template <class I, class V>
    void write(I i, V v) const
        requires(A == Access::write)
    {
        [&]<std::size_t... C>(std::index_sequence<C...>) {
            (components[C]->write(static_cast<std::uint32_t>(offset) + i, dsl::extract<C>(v)), ...);
        }(std::make_index_sequence<N>{});
    }
};
template <class T> auto read_view(Buffer<T> b) {
    auto n = b.size();
    return ArrayView<T, Access::read>{std::move(b), 0, n};
}
template <class T> auto write_view(Buffer<T> b) {
    auto n = b.size();
    return ArrayView<T, Access::write>{std::move(b), 0, n};
}

namespace detail {
inline Error invalid(std::string message) {
    return {.code = ErrorCode::invalid_binding, .message = std::move(message)};
}
template <class... V> std::vector<Range> ranges(const std::tuple<V...> &views) {
    std::vector<Range> r;
    std::apply(
        [&](const auto &...v) {
            (
                [&] {
                    for (auto x : v.ranges()) r.push_back(std::move(x));
                }(),
                ...);
        },
        views);
    return r;
}
template <class... V> bool valid(const Device &device, const std::tuple<V...> &views, std::size_t count) {
    bool ok = device.valid();
    std::apply(
        [&](const auto &...v) {
            ((ok &= v.count == count && v.offset <= UINT32_MAX && v.count <= UINT32_MAX - v.offset), ...);
        },
        views);
    if (!ok) return false;
    for (const auto &r : ranges(views))
        if (!r.state || r.state->device_id != device.id() || r.begin > r.end || r.end > r.state->size_bytes())
            return false;
    return true;
}
inline bool overlaps(const Range &a, const Range &b) {
    return a.state == b.state && a.begin < b.end && b.begin < a.end;
}
inline bool aliases(const std::vector<Range> &in, const std::vector<Range> &out, bool pointwise) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j)
            if (overlaps(out[i], out[j])) return true;
        for (const auto &a : in)
            if (overlaps(a, out[i]) && !(pointwise && a.begin == out[i].begin && a.end == out[i].end)) return true;
    }
    return false;
}
} // namespace detail

class Prepared {
    struct Stage {
        BoundKernel kernel;
        std::uint32_t count, group;
    };
    std::vector<Stage> stages_;

  public:
    void append(BoundKernel kernel, std::uint32_t count, std::uint32_t group = 64) {
        stages_.push_back({std::move(kernel), count, group});
    }
    [[nodiscard]] std::expected<void, Error> encode(CommandEncoder &encoder) const {
        for (const auto &stage : stages_)
            if (auto result = encoder.dispatch(stage.kernel, stage.count, stage.group); !result) return result;
        return {};
    }
    [[nodiscard]] std::size_t dispatch_count() const { return stages_.size(); }
};

template <class... In, class... Out, class F>
std::expected<Prepared, Error> prepare_map(const Device &device, std::tuple<In...> inputs, std::tuple<Out...> outputs,
                                           F function) {
    static_assert(sizeof...(In) && sizeof...(Out));
    static_assert(((In::access == Access::read) && ...) && ((Out::access == Access::write) && ...));
    const auto count = std::get<0>(inputs).count;
    if (!detail::valid(device, inputs, count) || !detail::valid(device, outputs, count))
        return std::unexpected(detail::invalid("map length, range or device mismatch"));
    if (detail::aliases(detail::ranges(inputs), detail::ranges(outputs), true))
        return std::unexpected(detail::invalid("map ranges overlap"));
    Prepared result;
    if (!count) return result;
    Kernel1D kernel = [=] {
        const auto i = dsl::dispatch_id().x;
        dsl::if_(i < static_cast<std::uint32_t>(count), [&] {
            auto values = std::apply([&](auto... v) { return function(v.read(i)...); }, inputs);
            [&]<std::size_t... O>(std::index_sequence<O...>) {
                (std::get<O>(outputs).write(i, std::get<O>(values)), ...);
            }(std::index_sequence_for<Out...>{});
        });
    };
    auto pipeline = device.compile(kernel, {.initial_threadgroup = {64, 1, 1}});
    if (!pipeline) return std::unexpected(pipeline.error());
    result.append((*pipeline)(), static_cast<std::uint32_t>(count));
    return result;
}

// Each output status is 0 (valid) or 1 (index out of range); invalid gathers
// leave the destination untouched. Inspect it after explicit submission/wait.
template <class... In, class... Out>
std::expected<Prepared, Error>
prepare_gather(const Device &device, std::tuple<In...> inputs, ArrayView<std::uint32_t, Access::read> indices,
               std::tuple<Out...> outputs, ArrayView<std::uint32_t, Access::write> status) {
    static_assert(sizeof...(In) == sizeof...(Out) && sizeof...(In) > 0);
    static_assert(((In::access == Access::read) && ...) && ((Out::access == Access::write) && ...));
    const auto count = indices.count, source_count = std::get<0>(inputs).count;
    auto all_inputs = std::tuple_cat(inputs, std::tuple{indices});
    auto all_outputs = std::tuple_cat(outputs, std::tuple{status});
    if (!detail::valid(device, inputs, source_count) || !detail::valid(device, std::tuple{indices}, count) ||
        !detail::valid(device, all_outputs, count))
        return std::unexpected(detail::invalid("gather length, range or device mismatch"));
    if (detail::aliases(detail::ranges(all_inputs), detail::ranges(all_outputs), false))
        return std::unexpected(detail::invalid("gather ranges overlap"));
    Prepared result;
    if (!count) return result;
    Kernel1D kernel = [=] {
        auto i = dsl::dispatch_id().x;
        dsl::if_(i < static_cast<std::uint32_t>(count), [&] {
            auto index = indices.read(i);
            status.write(i, dsl::cast<std::uint32_t>(index >= static_cast<std::uint32_t>(source_count)));
            dsl::if_(index < static_cast<std::uint32_t>(source_count), [&] {
                auto values = std::apply([&](auto... v) { return std::tuple{v.read(index)...}; }, inputs);
                [&]<std::size_t... O>(std::index_sequence<O...>) {
                    (std::get<O>(outputs).write(i, std::get<O>(values)), ...);
                }(std::index_sequence_for<Out...>{});
            });
        });
    };
    auto pipeline = device.compile(kernel, {.initial_threadgroup = {64, 1, 1}});
    if (!pipeline) return std::unexpected(pipeline.error());
    result.append((*pipeline)(), static_cast<std::uint32_t>(count));
    return result;
}

enum class Reduction { sum, min, max };
inline std::size_t reduction_workspace_size(std::size_t count) {
    if (count > UINT32_MAX) throw std::length_error("reduction exceeds u32 indexing");
    std::size_t size = 0;
    while (count > 64) {
        count = (count + 63) / 64;
        size += count;
    }
    return size;
}
namespace detail {
template <Reduction R, class T> constexpr T identity() {
    if constexpr (R == Reduction::sum)
        return T(0);
    else if constexpr (R == Reduction::min) {
        if constexpr (std::same_as<T, float>)
            return std::numeric_limits<T>::infinity();
        else
            return std::numeric_limits<T>::max();
    } else {
        if constexpr (std::same_as<T, float>)
            return -std::numeric_limits<T>::infinity();
        else
            return std::numeric_limits<T>::lowest();
    }
}
template <Reduction R, class T> auto combine(dsl::Value<T> a, dsl::Value<T> b) {
    if constexpr (R == Reduction::sum)
        return a + b;
    else if constexpr (std::same_as<T, float> && R == Reduction::min)
        return dsl::min(a, b);
    else if constexpr (std::same_as<T, float> && R == Reduction::max)
        return dsl::max(a, b);
    else {
        dsl::Var<T> value = a;
        if constexpr (R == Reduction::min)
            dsl::if_(b < a, [&] { value.store(b); });
        else
            dsl::if_(b > a, [&] { value.store(b); });
        return value.load();
    }
}
// A balanced tree expressed as immutable scalars: CPU SIMD spans independent
// chunks and does not need a private array or barrier fallback.
template <Reduction R, std::size_t Width, class T> auto tree(ArrayView<T, Access::read> input, dsl::UInt base) {
    if constexpr (Width == 1) {
        dsl::Var<T> value = identity<R, T>();
        dsl::if_(base < static_cast<std::uint32_t>(input.count), [&] { value.store(input.read(base)); });
        return value.load();
    } else
        return combine<R>(tree<R, Width / 2>(input, base),
                          tree<R, Width / 2>(input, base + static_cast<std::uint32_t>(Width / 2)));
}
} // namespace detail
template <Reduction R, class T>
    requires(std::same_as<T, float> || std::same_as<T, std::uint32_t>)
std::expected<Prepared, Error> prepare_reduce(const Device &device, ArrayView<T, Access::read> input,
                                              ArrayView<T, Access::write> output, Buffer<T> workspace) {
    if (input.count > UINT32_MAX)
        return std::unexpected(detail::invalid("reduction exceeds u32 indexing"));
    const auto needed = reduction_workspace_size(input.count);
    auto scratch = write_view(workspace);
    if (!detail::valid(device, std::tuple{input}, input.count) || !detail::valid(device, std::tuple{output}, 1) ||
        !detail::valid(device, std::tuple{scratch}, scratch.count) || scratch.count < needed)
        return std::unexpected(detail::invalid("reduction range, device or workspace mismatch"));
    if (detail::aliases(detail::ranges(std::tuple{input}), detail::ranges(std::tuple{output, scratch}), false))
        return std::unexpected(detail::invalid("reduction ranges overlap"));
    const auto kind = device.implementation()->kind();
    const bool parallel = kind == runes::detail::BackendKind::vulkan || kind == runes::detail::BackendKind::metal;
    Prepared result;
    std::size_t offset = 0;
    do {
        const auto groups = std::max<std::size_t>(1, (input.count + 63) / 64);
        auto target = groups == 1 ? output : ArrayView<T, Access::write>{workspace, offset, groups};
        Kernel1D kernel = [=] {
            if (parallel) {
                dsl::ThreadgroupArray<T, 64> shared;
                auto lane = dsl::thread_id().x, group = dsl::threadgroup_id().x;
                auto i = group * 64u + lane;
                dsl::Var<T> value = detail::identity<R, T>();
                dsl::if_(i < static_cast<std::uint32_t>(input.count), [&] { value.store(input.read(i)); });
                shared.write(lane, value.load());
                dsl::threadgroup_barrier();
                for (std::uint32_t step = 1; step < 64; step *= 2) {
                    dsl::if_((lane % (step * 2)) == 0u, [&] {
                        shared.write(lane, detail::combine<R>(shared.read(lane), shared.read(lane + step)));
                    });
                    dsl::threadgroup_barrier();
                }
                dsl::if_(lane == 0u, [&] { target.write(group, shared.read(0u)); });
            } else {
                auto group = dsl::dispatch_id().x;
                dsl::if_(group < static_cast<std::uint32_t>(groups),
                         [&] { target.write(group, detail::tree<R, 64>(input, group * 64u)); });
            }
        };
        auto pipeline = device.compile(kernel, {.initial_threadgroup = {64, 1, 1}});
        if (!pipeline) return std::unexpected(pipeline.error());
        if (parallel && groups > UINT32_MAX / 64)
            return std::unexpected(detail::invalid("reduction dispatch exceeds u32"));
        result.append((*pipeline)(), static_cast<std::uint32_t>(parallel ? groups * 64 : groups));
        if (groups == 1) break;
        input = {workspace, offset, groups};
        offset += groups;
    } while (true);
    return result;
}
template <class T>
auto prepare_reduce_sum(const Device &d, ArrayView<T, Access::read> a, ArrayView<T, Access::write> b, Buffer<T> w) {
    return prepare_reduce<Reduction::sum>(d, a, b, w);
}
template <class T>
auto prepare_reduce_min(const Device &d, ArrayView<T, Access::read> a, ArrayView<T, Access::write> b, Buffer<T> w) {
    return prepare_reduce<Reduction::min>(d, a, b, w);
}
template <class T>
auto prepare_reduce_max(const Device &d, ArrayView<T, Access::read> a, ArrayView<T, Access::write> b, Buffer<T> w) {
    return prepare_reduce<Reduction::max>(d, a, b, w);
}
} // namespace runes::algorithms
