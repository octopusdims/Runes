#pragma once

#include <array>
#include <concepts>
#include <exception>
#include <expected>
#include <source_location>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>
#include <runes/autodiff/detail/transform.hpp>
#include <runes/dsl/callable.hpp>

namespace runes::ad {

namespace detail {
template<typename T>
inline constexpr bool native_float_value_v = std::same_as<T, float> ||
    std::same_as<T, float2> || std::same_as<T, float3> || std::same_as<T, float4>;

template<typename T>
concept FloatValue = !std::is_reference_v<T> && !dsl::detail::is_var_v<T> &&
    native_float_value_v<dsl::detail::native_callable_type_t<T>>;

template<typename R, typename... A>
using canonical_signature_t = dsl::detail::native_callable_type_t<R>(
    dsl::detail::native_callable_type_t<A>...);
} // namespace detail

template<typename Signature> class JvpCallable;
template<typename Signature> class VjpCallable;
template<typename Signature> class GradCallable;

// All primals precede all tangents. Transform factories canonicalize DSL Value
// signatures to native float/float2/float3/float4 before constructing a wrapper.
template<typename R, typename... A>
    requires(detail::native_float_value_v<R> && (detail::native_float_value_v<A> && ...))
class JvpCallable<R(A...)> {
    friend struct detail::CallableAccess;
    static constexpr Mode mode = Mode::jvp;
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

    template<typename... Actual> requires(sizeof...(Actual) == 2 * sizeof...(A))
    [[nodiscard]] dsl::Struct<R, R> operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }
    template<typename... Actual> requires(sizeof...(Actual) == 2 * sizeof...(A))
    [[nodiscard]] dsl::Struct<R, R> call_at(std::source_location where, Actual &&...actual) const {
        return _callable.call_at(where, std::forward<Actual>(actual)...);
    }
    [[nodiscard]] const TransformReport &report() const noexcept { return _report; }
    [[nodiscard]] std::string dump_ir() const { return _callable.dump_ir(); }
};

// Invocation takes all primals followed by one output cotangent seed. The
// returned Struct contains the primal result followed by input cotangents.
template<typename R, typename... A>
    requires(detail::native_float_value_v<R> && (detail::native_float_value_v<A> && ...))
class VjpCallable<R(A...)> {
    friend struct detail::CallableAccess;
    static constexpr Mode mode = Mode::vjp;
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

    template<typename... Actual> requires(sizeof...(Actual) == sizeof...(A) + 1)
    [[nodiscard]] dsl::Struct<R, A...> operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }
    template<typename... Actual> requires(sizeof...(Actual) == sizeof...(A) + 1)
    [[nodiscard]] dsl::Struct<R, A...> call_at(std::source_location where, Actual &&...actual) const {
        return _callable.call_at(where, std::forward<Actual>(actual)...);
    }
    [[nodiscard]] const TransformReport &report() const noexcept { return _report; }
    [[nodiscard]] std::string dump_ir() const { return _callable.dump_ir(); }
};

// Scalar-output reverse mode with an internal +1 seed. Only input cotangents
// are returned; a zero-argument source therefore returns Struct<>.
template<typename... A>
    requires((detail::native_float_value_v<A> && ...))
class GradCallable<float(A...)> {
    friend struct detail::CallableAccess;
    static constexpr Mode mode = Mode::grad;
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

    template<typename... Actual> requires(sizeof...(Actual) == sizeof...(A))
    [[nodiscard]] dsl::Struct<A...> operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }
    template<typename... Actual> requires(sizeof...(Actual) == sizeof...(A))
    [[nodiscard]] dsl::Struct<A...> call_at(std::source_location where, Actual &&...actual) const {
        return _callable.call_at(where, std::forward<Actual>(actual)...);
    }
    [[nodiscard]] const TransformReport &report() const noexcept { return _report; }
    [[nodiscard]] std::string dump_ir() const { return _callable.dump_ir(); }
};

namespace detail {
// The only import seam into Callable remains private. Even the erased bridge's
// successful product must pass typed signature and provenance checks here.
struct CallableAccess {
private:
    [[nodiscard]] static constexpr ir::DerivativeOrigin origin(Mode mode) noexcept {
        switch (mode) {
        case Mode::jvp: return ir::DerivativeOrigin::jvp;
        case Mode::vjp: return ir::DerivativeOrigin::vjp;
        case Mode::grad: return ir::DerivativeOrigin::grad;
        }
        return ir::DerivativeOrigin::none;
    }
    [[nodiscard]] static std::unexpected<Error> invalid(std::string message) {
        return std::unexpected{Error{.code = ErrorCode::invalid_program,
                                    .message = std::move(message)}};
    }
    template<typename R, typename... A>
    [[nodiscard]] static std::expected<dsl::Callable<R(A...)>, Error> adopt(
        const TransformProduct &product, Mode mode, std::type_identity<R(A...)>) {
        if (!product.recorded || !product.recorded->body || !product.recorded->callable) {
            return invalid("AD transform returned an empty or non-callable function");
        }
        if (product.report.mode != mode || product.report.algorithm_version != algorithm_version) {
            return invalid("AD transform report has incompatible mode or version");
        }
        const auto &function = *product.recorded;
        const std::array<ir::Type, sizeof...(A)> inputs{ir::type_of<A>()...};
        if (function.formals.size() != inputs.size() ||
            function.return_types != dsl::detail::callable_return_types<R>()) {
            return invalid("AD transform returned an incompatible value signature");
        }
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (function.formals[i].mode != ir::PassingMode::value ||
                function.formals[i].type != inputs[i]) {
                return invalid("AD transform returned an incompatible value formal");
            }
        }
        if (auto valid = ir::validate_recorded(function); !valid) {
            return std::unexpected{valid.error()};
        }
        std::vector<const ir::RecordedFunction *> pending{&function};
        std::unordered_set<const ir::RecordedFunction *> visited;
        while (!pending.empty()) {
            const auto *current = pending.back();
            pending.pop_back();
            if (!visited.insert(current).second) { continue; }
            if (!current->body || !current->callable || !current->captures.empty() ||
                !current->body->parameters.empty() ||
                current->derivative_origin != origin(mode) ||
                current->derivative_version != algorithm_version) {
                return invalid("AD transform returned captures, resources, or incompatible derivative provenance");
            }
            for (const auto &call : current->calls) {
                if (!call.callee) { return invalid("AD transform returned an empty callee"); }
                pending.push_back(call.callee.get());
            }
        }
        dsl::Callable<R(A...)> result;
        result._recorded = product.recorded;
        return result;
    }
public:
    template<typename Wrapper, typename R, typename... A>
    [[nodiscard]] static std::expected<Wrapper, Error> transform(
        const dsl::Callable<R(A...)> &source, TransformOptions options) {
        constexpr auto mode = Wrapper::mode;
        try {
            if (dsl::detail::FunctionBuilder::try_current()) {
                return std::unexpected{Error{.code = ErrorCode::unsupported,
                    .message = "AD transforms cannot run inside an active DSL recording context"}};
            }
            if (source.build_error()) { return std::unexpected{*source.build_error()}; }
            if (!source.recorded_ir_ptr()) { return invalid("AD transform requires a nonempty Callable"); }
            auto product = transform_recorded(source.recorded_ir_ptr(), TransformRequest{mode, options});
            if (!product) { return std::unexpected{product.error()}; }
            auto callable = adopt(*product, mode, std::type_identity<typename Wrapper::signature>{});
            if (!callable) { return std::unexpected{callable.error()}; }
            return Wrapper{std::move(*callable), std::move(product->report)};
        } catch (const dsl::detail::BuildFailure &error) {
            return std::unexpected{error.error()};
        } catch (const std::exception &error) {
            return invalid(std::string{"AD transform failed: "} + error.what());
        }
    }
};
template<typename T> struct is_derivative_callable : std::false_type {};
template<typename S> struct is_derivative_callable<JvpCallable<S>> : std::true_type {};
template<typename S> struct is_derivative_callable<VjpCallable<S>> : std::true_type {};
template<typename S> struct is_derivative_callable<GradCallable<S>> : std::true_type {};
} // namespace detail

template<detail::FloatValue R, detail::FloatValue... A>
[[nodiscard]] std::expected<JvpCallable<detail::canonical_signature_t<R, A...>>, Error>
jvp(const dsl::Callable<R(A...)> &source, TransformOptions options = {}) {
    using Wrapper = JvpCallable<detail::canonical_signature_t<R, A...>>;
    return detail::CallableAccess::transform<Wrapper>(source, options);
}

template<detail::FloatValue R, detail::FloatValue... A>
[[nodiscard]] std::expected<VjpCallable<detail::canonical_signature_t<R, A...>>, Error>
vjp(const dsl::Callable<R(A...)> &source, TransformOptions options = {}) {
    using Wrapper = VjpCallable<detail::canonical_signature_t<R, A...>>;
    return detail::CallableAccess::transform<Wrapper>(source, options);
}

template<detail::FloatValue R, detail::FloatValue... A>
    requires std::same_as<dsl::detail::native_callable_type_t<R>, float>
[[nodiscard]] std::expected<GradCallable<detail::canonical_signature_t<R, A...>>, Error>
grad(const dsl::Callable<R(A...)> &source, TransformOptions options = {}) {
    using Wrapper = GradCallable<detail::canonical_signature_t<R, A...>>;
    return detail::CallableAccess::transform<Wrapper>(source, options);
}

// Higher-order differentiation is intentionally unavailable. Wrappers do not
// expose their stored Callable; transitive provenance is checked by the bridge.
template<typename T> requires detail::is_derivative_callable<std::remove_cvref_t<T>>::value
void jvp(const T &, TransformOptions = {}) = delete;
template<typename T> requires detail::is_derivative_callable<std::remove_cvref_t<T>>::value
void vjp(const T &, TransformOptions = {}) = delete;
template<typename T> requires detail::is_derivative_callable<std::remove_cvref_t<T>>::value
void grad(const T &, TransformOptions = {}) = delete;

} // namespace runes::ad
