#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <source_location>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/syntax.hpp>

namespace runes::graphics {

template<std::size_t N>
struct FixedString {
    char value[N]{};

    consteval FixedString(const char (&text)[N]) { std::copy_n(text, N, value); }
    [[nodiscard]] constexpr std::string_view view() const noexcept {
        return {value, N - 1u};
    }
    [[nodiscard]] constexpr auto operator<=>(const FixedString &) const = default;
};

enum class IOSemantic : std::uint8_t { attribute, varying, position, color };

template<FixedString Name, DslPrimitive T, std::uint32_t Location>
struct Attribute {
    using value_type = T;
    static constexpr auto name = Name;
    static constexpr auto semantic = IOSemantic::attribute;
    static constexpr std::uint32_t location = Location;
};

template<FixedString Name, DslPrimitive T, std::uint32_t Location>
struct Varying {
    using value_type = T;
    static constexpr auto name = Name;
    static constexpr auto semantic = IOSemantic::varying;
    static constexpr std::uint32_t location = Location;
};

struct Position {
    using value_type = float4;
    static constexpr auto semantic = IOSemantic::position;
    static constexpr std::uint32_t location = 0u;
};

template<std::uint32_t Attachment = 0u, DslPrimitive T = float4>
struct Color {
    using value_type = T;
    static constexpr auto semantic = IOSemantic::color;
    static constexpr std::uint32_t location = Attachment;
};

namespace detail {

template<typename... Fields>
[[nodiscard]] consteval bool unique_io_fields() {
    if constexpr (sizeof...(Fields) == 0u) {
        return true;
    } else {
        constexpr std::array semantics{Fields::semantic...};
        constexpr std::array locations{Fields::location...};
        for (std::size_t i = 0; i < sizeof...(Fields); ++i) {
            for (std::size_t j = i + 1u; j < sizeof...(Fields); ++j) {
                if (semantics[i] == semantics[j] && locations[i] == locations[j]) {
                    return false;
                }
            }
        }
        return true;
    }
}

template<IOSemantic Semantic, std::uint32_t Location, typename... Fields>
struct find_io_field;

template<IOSemantic Semantic, std::uint32_t Location>
struct find_io_field<Semantic, Location> { using type = void; };

template<IOSemantic Semantic, std::uint32_t Location, typename First,
         typename... Rest>
struct find_io_field<Semantic, Location, First, Rest...> {
    using type = std::conditional_t<
        First::semantic == Semantic && First::location == Location, First,
        typename find_io_field<Semantic, Location, Rest...>::type>;
};

template<typename T>
struct stage_io_traits;

} // namespace detail

template<typename... Fields>
struct StageIO {
    static_assert(detail::unique_io_fields<Fields...>(),
                  "stage I/O locations must be unique for each semantic");
    using fields = std::tuple<Fields...>;
    static constexpr std::size_t size = sizeof...(Fields);
};

namespace detail {

template<typename... Fields>
struct stage_io_traits<StageIO<Fields...>> {
    template<IOSemantic Semantic, std::uint32_t Location>
    using field = typename find_io_field<Semantic, Location, Fields...>::type;

    template<IOSemantic Semantic, std::uint32_t Location>
    static constexpr bool contains =
        !std::is_void_v<field<Semantic, Location>>;
};

template<typename VertexOutputs, typename FragmentInputs>
struct stage_link_compatible;

template<typename... VertexFields, typename... FragmentFields>
struct stage_link_compatible<StageIO<VertexFields...>, StageIO<FragmentFields...>> {
private:
    template<typename Field>
    [[nodiscard]] static consteval bool matches() {
        if constexpr (Field::semantic != IOSemantic::varying) {
            return false;
        } else {
            using source = typename find_io_field<IOSemantic::varying,
                                                  Field::location,
                                                  VertexFields...>::type;
            return !std::is_void_v<source> &&
                   std::same_as<typename source::value_type,
                                typename Field::value_type>;
        }
    }

public:
    static constexpr bool value = (matches<FragmentFields>() && ...);
};

template<typename Outputs>
inline constexpr bool has_position_v =
    stage_io_traits<Outputs>::template contains<IOSemantic::position, 0u> &&
    std::same_as<typename stage_io_traits<Outputs>::template field<
                     IOSemantic::position, 0u>::value_type,
                 float4>;

template<typename Outputs>
inline constexpr bool has_color0_v =
    stage_io_traits<Outputs>::template contains<IOSemantic::color, 0u> &&
    std::same_as<typename stage_io_traits<Outputs>::template field<
                     IOSemantic::color, 0u>::value_type,
                 float4>;

} // namespace detail

using EmptyIO = StageIO<>;

template<typename Inputs>
class VertexInput {
private:
    dsl::detail::FunctionBuilder *_builder;
    std::weak_ptr<const ir::Function> _context;

    [[nodiscard]] dsl::detail::FunctionBuilder &builder() const {
        auto *current = dsl::detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw dsl::detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "stage I/O proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }

public:
    explicit VertexInput(dsl::detail::FunctionBuilder &builder) : _builder{&builder}, _context{builder.function_ptr()} {}

    template<std::uint32_t Location>
    [[nodiscard]] auto get(
        const std::source_location &where = std::source_location::current()) const {
        using field = typename detail::stage_io_traits<Inputs>::template field<
            IOSemantic::attribute, Location>;
        static_assert(!std::is_void_v<field>,
                      "vertex attribute is not declared in the input contract");
        using T = typename field::value_type;
        const auto location = SourceLocation::current(where);
        return dsl::detail::materialize<T>(builder(),
            builder().stage_input(Location, ir::type_of<T>(), location), location);
    }

    [[nodiscard]] dsl::Var<std::uint32_t> vertex_id(
        const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return dsl::detail::materialize<std::uint32_t>(builder(),
            builder().builtin(ir::NodeKind::vertex_id, 0u, location), location);
    }

    [[nodiscard]] dsl::Var<std::uint32_t> instance_id(
        const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return dsl::detail::materialize<std::uint32_t>(builder(),
            builder().builtin(ir::NodeKind::instance_id, 0u, location), location);
    }
};

template<typename Outputs>
class VertexOutput {
private:
    dsl::detail::FunctionBuilder *_builder;
    std::weak_ptr<const ir::Function> _context;

    [[nodiscard]] dsl::detail::FunctionBuilder &builder() const {
        auto *current = dsl::detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw dsl::detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "stage I/O proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }

public:
    explicit VertexOutput(dsl::detail::FunctionBuilder &builder) : _builder{&builder}, _context{builder.function_ptr()} {}

    template<typename V>
        requires(dsl::detail::is_dsl_value_v<V> || std::convertible_to<V, float4>)
    void position(V &&value,
                  const std::source_location &where = std::source_location::current()) const {
        static_assert(detail::has_position_v<Outputs>,
                      "vertex output contract must declare Position");
        auto expression = dsl::detail::as_expr<float4>(std::forward<V>(value));
        builder().set_position(expression.node(), SourceLocation::current(where));
    }

    template<std::uint32_t Location, typename V>
    void set(V &&value,
             const std::source_location &where = std::source_location::current()) const {
        using field = typename detail::stage_io_traits<Outputs>::template field<
            IOSemantic::varying, Location>;
        static_assert(!std::is_void_v<field>,
                      "varying is not declared in the vertex output contract");
        using T = typename field::value_type;
        static_assert(dsl::detail::is_dsl_value_v<V> || std::convertible_to<V, T>,
                      "varying value does not match its declared type");
        auto expression = dsl::detail::as_expr<T>(std::forward<V>(value));
        builder().set_varying(Location, expression.node(), SourceLocation::current(where));
    }
};

template<typename Inputs>
class FragmentInput {
private:
    dsl::detail::FunctionBuilder *_builder;
    std::weak_ptr<const ir::Function> _context;

    [[nodiscard]] dsl::detail::FunctionBuilder &builder() const {
        auto *current = dsl::detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw dsl::detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "stage I/O proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }

public:
    explicit FragmentInput(dsl::detail::FunctionBuilder &builder) : _builder{&builder}, _context{builder.function_ptr()} {}

    template<std::uint32_t Location>
    [[nodiscard]] auto get(
        const std::source_location &where = std::source_location::current()) const {
        using field = typename detail::stage_io_traits<Inputs>::template field<
            IOSemantic::varying, Location>;
        static_assert(!std::is_void_v<field>,
                      "varying is not declared in the fragment input contract");
        using T = typename field::value_type;
        const auto location = SourceLocation::current(where);
        return dsl::detail::materialize<T>(builder(),
            builder().stage_input(Location, ir::type_of<T>(), location), location);
    }
};

template<typename Outputs>
class FragmentOutput {
private:
    dsl::detail::FunctionBuilder *_builder;
    std::weak_ptr<const ir::Function> _context;

    [[nodiscard]] dsl::detail::FunctionBuilder &builder() const {
        auto *current = dsl::detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw dsl::detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "stage I/O proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }

public:
    explicit FragmentOutput(dsl::detail::FunctionBuilder &builder) : _builder{&builder}, _context{builder.function_ptr()} {}

    template<std::uint32_t Attachment = 0u, typename V>
    void color(V &&value,
               const std::source_location &where = std::source_location::current()) const {
        using field = typename detail::stage_io_traits<Outputs>::template field<
            IOSemantic::color, Attachment>;
        static_assert(!std::is_void_v<field>,
                      "color attachment is not declared in the fragment output contract");
        using T = typename field::value_type;
        static_assert(std::same_as<T, float4>,
                      "v0.1 graphics supports float4 color outputs");
        auto expression = dsl::detail::as_expr<T>(std::forward<V>(value));
        builder().set_color(Attachment, expression.node(), SourceLocation::current(where));
    }
};

} // namespace runes::graphics
