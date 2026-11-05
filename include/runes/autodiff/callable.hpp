#pragma once

#include <concepts>
#include <expected>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>
#include <runes/autodiff/detail/transform.hpp>
#include <runes/dsl/callable.hpp>

namespace runes::ad {

namespace detail {
template <typename T>
inline constexpr bool native_float_value_v =
    std::same_as<T, float> || std::same_as<T, float2> || std::same_as<T, float3> || std::same_as<T, float4>;

template <typename T>
concept FloatValue = !std::is_reference_v<T> && !dsl::detail::is_var_v<T> &&
                     native_float_value_v<dsl::detail::native_callable_type_t<T>>;

template <typename R, typename... A>
using canonical_signature_t = dsl::detail::native_callable_type_t<R>(dsl::detail::native_callable_type_t<A>...);
} // namespace detail

template <typename Signature> class JvpCallable;
template <typename Signature> class VjpCallable;
template <typename Signature> class GradCallable;

// All primals precede all tangents. Transform factories canonicalize DSL Value
// signatures to native float/float2/float3/float4 before constructing a wrapper.
template <typename R, typename... A>
    requires(detail::native_float_value_v<R> && (detail::native_float_value_v<A> && ...))
class JvpCallable<R(A...)> {
    friend struct detail::CallableAccess;
    static constexpr Mode mode = Mode::jvp;
    using result_type = std::tuple<R, R>;
    using signature = dsl::Struct<R, R>(A..., A...);
    dsl::Callable<signature> _callable;
    TransformReport _report;
    JvpCallable(dsl::Callable<signature> callable, TransformReport report)
        : _callable{std::move(callable)}, _report{std::move(report)} {}

  public:
    JvpCallable(const JvpCallable &) = default;
    JvpCallable(JvpCallable &&) noexcept = default;
    JvpCallable &operator=(const JvpCallable &) = default;
    JvpCallable &operator=(JvpCallable &&) noexcept = default;

    template <typename... Actual>
        requires(sizeof...(Actual) == 2 * sizeof...(A))
    [[nodiscard]] dsl::Struct<R, R> operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }
    template <typename... Actual>
        requires(sizeof...(Actual) == 2 * sizeof...(A))
    [[nodiscard]] dsl::Struct<R, R> call_at(std::source_location where, Actual &&...actual) const {
        return _callable.call_at(where, std::forward<Actual>(actual)...);
    }
    [[nodiscard]] const TransformReport &report() const noexcept { return _report; }
    [[nodiscard]] std::string dump_ast() const { return _callable.dump_ast(); }
};

// Invocation takes all primals followed by one output cotangent seed. The
// returned Struct contains the primal result followed by input cotangents.
template <typename R, typename... A>
    requires(detail::native_float_value_v<R> && (detail::native_float_value_v<A> && ...))
class VjpCallable<R(A...)> {
    friend struct detail::CallableAccess;
    static constexpr Mode mode = Mode::vjp;
    using result_type = std::tuple<R, A...>;
    using signature = dsl::Struct<R, A...>(A..., R);
    dsl::Callable<signature> _callable;
    TransformReport _report;
    VjpCallable(dsl::Callable<signature> callable, TransformReport report)
        : _callable{std::move(callable)}, _report{std::move(report)} {}

  public:
    VjpCallable(const VjpCallable &) = default;
    VjpCallable(VjpCallable &&) noexcept = default;
    VjpCallable &operator=(const VjpCallable &) = default;
    VjpCallable &operator=(VjpCallable &&) noexcept = default;

    template <typename... Actual>
        requires(sizeof...(Actual) == sizeof...(A) + 1)
    [[nodiscard]] dsl::Struct<R, A...> operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }
    template <typename... Actual>
        requires(sizeof...(Actual) == sizeof...(A) + 1)
    [[nodiscard]] dsl::Struct<R, A...> call_at(std::source_location where, Actual &&...actual) const {
        return _callable.call_at(where, std::forward<Actual>(actual)...);
    }
    [[nodiscard]] const TransformReport &report() const noexcept { return _report; }
    [[nodiscard]] std::string dump_ast() const { return _callable.dump_ast(); }
};

// Scalar-output reverse mode with an internal +1 seed. Only input cotangents
// are returned; a zero-argument source therefore returns Struct<>.
template <typename... A>
    requires((detail::native_float_value_v<A> && ...))
class GradCallable<float(A...)> {
    friend struct detail::CallableAccess;
    static constexpr Mode mode = Mode::grad;
    using result_type = std::tuple<A...>;
    using signature = dsl::Struct<A...>(A...);
    dsl::Callable<signature> _callable;
    TransformReport _report;
    GradCallable(dsl::Callable<signature> callable, TransformReport report)
        : _callable{std::move(callable)}, _report{std::move(report)} {}

  public:
    GradCallable(const GradCallable &) = default;
    GradCallable(GradCallable &&) noexcept = default;
    GradCallable &operator=(const GradCallable &) = default;
    GradCallable &operator=(GradCallable &&) noexcept = default;

    template <typename... Actual>
        requires(sizeof...(Actual) == sizeof...(A))
    [[nodiscard]] dsl::Struct<A...> operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }
    template <typename... Actual>
        requires(sizeof...(Actual) == sizeof...(A))
    [[nodiscard]] dsl::Struct<A...> call_at(std::source_location where, Actual &&...actual) const {
        return _callable.call_at(where, std::forward<Actual>(actual)...);
    }
    [[nodiscard]] const TransformReport &report() const noexcept { return _report; }
    [[nodiscard]] std::string dump_ast() const { return _callable.dump_ast(); }
};

namespace detail {
// The transform owns construction and validation of the derivative. This
// private import seam only wraps its successful result in the typed Callable.
struct CallableAccess {
    template <typename Wrapper, typename R, typename... A>
    [[nodiscard]] static std::expected<Wrapper, Error> transform(const dsl::Callable<R(A...)> &source,
                                                                 TransformOptions options) {
        constexpr auto mode = Wrapper::mode;
        if (source.build_error()) return std::unexpected{*source.build_error()};
        auto product = transform_recorded(
            source.ast_ptr(), TransformRequest{mode, options, runes::type_of<typename Wrapper::result_type>()});
        if (!product) return std::unexpected{product.error()};
        dsl::Callable<typename Wrapper::signature> callable;
        callable._recording = {std::move(product->recorded), std::make_shared<const dsl::CaptureBindings>()};
        return Wrapper{std::move(callable), std::move(product->report)};
    }
};
template <typename T> struct is_derivative_callable : std::false_type {};
template <typename S> struct is_derivative_callable<JvpCallable<S>> : std::true_type {};
template <typename S> struct is_derivative_callable<VjpCallable<S>> : std::true_type {};
template <typename S> struct is_derivative_callable<GradCallable<S>> : std::true_type {};
} // namespace detail

template <detail::FloatValue R, detail::FloatValue... A>
[[nodiscard]] std::expected<JvpCallable<detail::canonical_signature_t<R, A...>>, Error>
jvp(const dsl::Callable<R(A...)> &source, TransformOptions options = {}) {
    using Wrapper = JvpCallable<detail::canonical_signature_t<R, A...>>;
    return detail::CallableAccess::transform<Wrapper>(source, options);
}

template <detail::FloatValue R, detail::FloatValue... A>
[[nodiscard]] std::expected<VjpCallable<detail::canonical_signature_t<R, A...>>, Error>
vjp(const dsl::Callable<R(A...)> &source, TransformOptions options = {}) {
    using Wrapper = VjpCallable<detail::canonical_signature_t<R, A...>>;
    return detail::CallableAccess::transform<Wrapper>(source, options);
}

template <detail::FloatValue R, detail::FloatValue... A>
    requires std::same_as<dsl::detail::native_callable_type_t<R>, float>
[[nodiscard]] std::expected<GradCallable<detail::canonical_signature_t<R, A...>>, Error>
grad(const dsl::Callable<R(A...)> &source, TransformOptions options = {}) {
    using Wrapper = GradCallable<detail::canonical_signature_t<R, A...>>;
    return detail::CallableAccess::transform<Wrapper>(source, options);
}

// Higher-order differentiation is intentionally unavailable. Wrappers do not
// expose their stored Callable; transitive provenance is checked by the bridge.
template <typename T>
    requires detail::is_derivative_callable<std::remove_cvref_t<T>>::value
void jvp(const T &, TransformOptions = {}) = delete;
template <typename T>
    requires detail::is_derivative_callable<std::remove_cvref_t<T>>::value
void vjp(const T &, TransformOptions = {}) = delete;
template <typename T>
    requires detail::is_derivative_callable<std::remove_cvref_t<T>>::value
void grad(const T &, TransformOptions = {}) = delete;

} // namespace runes::ad
