#pragma once

#include <array>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <runes/dsl/stmt.hpp>
#include <runes/dsl/var.hpp>

namespace runes::dsl {

// An implementation registry, not a promise about the selector's runtime
// range. Unregistered tags still execute the required default. The registry
// owns its tags; callbacks/spans are consumed synchronously during recording.
class DispatchCandidates {
    bool _all{true};
    std::vector<std::uint32_t> _tags;

  public:
    DispatchCandidates() = default;
    explicit DispatchCandidates(std::span<const std::uint32_t> tags) : _all{false}, _tags{tags.begin(), tags.end()} {
        std::sort(_tags.begin(), _tags.end());
        _tags.erase(std::unique(_tags.begin(), _tags.end()), _tags.end());
    }
    [[nodiscard]] bool contains(std::uint32_t tag) const noexcept {
        return _all || std::binary_search(_tags.begin(), _tags.end(), tag);
    }
    [[nodiscard]] bool unrestricted() const noexcept { return _all; }
    [[nodiscard]] std::span<const std::uint32_t> tags() const noexcept { return _tags; }
};

template <typename Function> struct DispatchCase {
    std::uint32_t tag;
    Function function;
};

// Candidate functions record their bodies once. Device execution selects one
// candidate or the required fallback; the tag is not a device function pointer.
template <typename Function> [[nodiscard]] auto dispatch_case(std::uint32_t tag, Function &&function) {
    return DispatchCase<std::decay_t<Function>>{tag, std::forward<Function>(function)};
}

namespace detail {
template <typename Match, typename Otherwise>
void dispatch_branch(const UInt &tag, std::uint32_t candidate, Match &&match, Otherwise &&otherwise) {
    auto &builder = tag.builder();
    const auto body = builder.create_block(), fallback = builder.create_block();
    const auto key = builder.literal(runes::type_of<std::uint32_t>(), {candidate, 0, 0, 0});
    const auto condition = builder.binary(runes::BinaryOp::equal, tag.node(), key, runes::type_of<bool>());
    builder.append_statement(
        ast::Statement{.kind = ast::StatementKind::if_,
                       .operands = {condition, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                       .body = body,
                       .else_body = fallback,
                       .dispatch_selector = tag.node(),
                       .dispatch_tag = candidate});
    builder.push_block(body);
    std::invoke(std::forward<Match>(match));
    builder.pop_block();
    builder.push_block(fallback);
    std::invoke(std::forward<Otherwise>(otherwise));
    builder.pop_block();
}

template <typename Result, typename Fallback>
void dispatch_record(const UInt &, const DispatchCandidates &, Result &&result, Fallback &fallback) {
    std::invoke(result, fallback);
}

template <typename Result, typename Fallback, typename Candidate, typename... Rest>
void dispatch_record(const UInt &tag, const DispatchCandidates &registry, Result &&result, Fallback &fallback,
                     Candidate &candidate, Rest &...rest) {
    if (!registry.contains(candidate.tag)) {
        dispatch_record(tag, registry, result, fallback, rest...);
        return;
    }
    dispatch_branch(
        tag, candidate.tag, [&] { std::invoke(result, candidate.function); },
        [&] { dispatch_record(tag, registry, result, fallback, rest...); });
}

template <typename Result, typename Fallback, typename Function>
void dispatch_record_range(const UInt &tag, const DispatchCandidates &registry, Result &result, Fallback &fallback,
                           std::span<const DispatchCase<Function>> candidates) {
    if (candidates.empty()) {
        std::invoke(result, fallback);
        return;
    }
    if (!registry.contains(candidates.front().tag)) {
        dispatch_record_range(tag, registry, result, fallback, candidates.subspan(1u));
        return;
    }
    dispatch_branch(
        tag, candidates.front().tag, [&] { std::invoke(result, candidates.front().function); },
        [&] { dispatch_record_range(tag, registry, result, fallback, candidates.subspan(1u)); });
}
} // namespace detail

// All callbacks take no arguments and return either void or the same Value<T>.
// Captures pass typed DSL inputs without erasing host callable types. A finite
// candidate set bounds recorded code independently of a scene's instance count.
template <typename Fallback, typename... Functions>
auto dispatch(const UInt &tag, const DispatchCandidates &registry, Fallback &&fallback,
              DispatchCase<Functions>... candidates) {
    (void)tag.builder();
    const std::array<std::uint32_t, sizeof...(Functions)> tags{candidates.tag...};
    for (std::size_t i = 0; i < tags.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (tags[i] == tags[j])
                throw detail::BuildFailure{
                    Error{.code = ErrorCode::invalid_program, .message = "dispatch candidate tags must be unique"}};

    using Result = std::invoke_result_t<Fallback &>;
    static_assert((std::same_as<Result, std::invoke_result_t<Functions &>> && ...),
                  "dispatch callbacks must return the same Value<T> or void");
    if constexpr (std::is_void_v<Result>) {
        auto record = [](auto &function) { std::invoke(function); };
        detail::dispatch_record(tag, registry, record, fallback, candidates...);
    } else {
        static_assert(detail::is_value_v<Result>, "dispatch callbacks must return Value<T> or void");
        Var<typename Result::value_type> result;
        auto record = [&](auto &function) { result.store(std::invoke(function)); };
        detail::dispatch_record(tag, registry, record, fallback, candidates...);
        return result.load();
    }
}

template <typename Fallback, typename... Functions>
auto dispatch(const UInt &tag, Fallback &&fallback, DispatchCase<Functions>... candidates) {
    return dispatch(tag, DispatchCandidates{}, std::forward<Fallback>(fallback), std::move(candidates)...);
}

namespace detail {
template <auto Tag> consteval std::uint32_t dispatch_tag() {
    static_assert(std::is_integral_v<decltype(Tag)> || std::is_enum_v<decltype(Tag)>,
                  "dispatch tags must be integer or enum constants");
    constexpr auto value = [] {
        if constexpr (std::is_enum_v<decltype(Tag)>)
            return std::to_underlying(Tag);
        else
            return Tag;
    }();
    if constexpr (std::is_signed_v<decltype(value)>) static_assert(value >= 0, "dispatch tags must fit uint32_t");
    static_assert(static_cast<std::uint64_t>(value) <= std::uint32_t(-1), "dispatch tags must fit uint32_t");
    return static_cast<std::uint32_t>(value);
}
} // namespace detail

// Compile-time tags share one templated host callback. Each admitted tag records
// match.operator()<Tag>() once; absent implementations are not recorded and
// unmatched runtime tags still execute the required fallback.
template <auto First, auto... Rest, typename Fallback, typename Match>
auto dispatch(const UInt &tag, const DispatchCandidates &registry, Fallback &&fallback, Match &&match) {
    return dispatch(tag, registry, std::forward<Fallback>(fallback),
                    dispatch_case(detail::dispatch_tag<First>(), [&] { return match.template operator()<First>(); }),
                    dispatch_case(detail::dispatch_tag<Rest>(), [&] { return match.template operator()<Rest>(); })...);
}

template <auto First, auto... Rest, typename Fallback, typename Match>
auto dispatch(const UInt &tag, Fallback &&fallback, Match &&match) {
    return dispatch<First, Rest...>(tag, DispatchCandidates{}, std::forward<Fallback>(fallback),
                                    std::forward<Match>(match));
}

// A host-sized finite table keeps a single callable type (for example resource
// bank handles). The span is consumed during recording and is never captured by
// the device program. Tags still select exactly one body or the fallback.
template <typename Fallback, typename Function, std::size_t Extent>
auto dispatch(const UInt &tag, const DispatchCandidates &registry, Fallback &&fallback,
              std::span<const DispatchCase<Function>, Extent> candidates) {
    (void)tag.builder();
    for (std::size_t i = 0; i < candidates.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (candidates[i].tag == candidates[j].tag)
                throw detail::BuildFailure{
                    Error{.code = ErrorCode::invalid_program, .message = "dispatch candidate tags must be unique"}};
    using Result = std::invoke_result_t<Fallback &>;
    static_assert(std::same_as<Result, std::invoke_result_t<const Function &>>,
                  "dispatch callbacks must return the same Value<T> or void");
    if constexpr (std::is_void_v<Result>) {
        auto record = [](auto &function) { std::invoke(function); };
        detail::dispatch_record_range(tag, registry, record, fallback,
                                      std::span<const DispatchCase<Function>>{candidates});
    } else {
        static_assert(detail::is_value_v<Result>, "dispatch callbacks must return Value<T> or void");
        Var<typename Result::value_type> result;
        auto record = [&](auto &function) { result.store(std::invoke(function)); };
        detail::dispatch_record_range(tag, registry, record, fallback,
                                      std::span<const DispatchCase<Function>>{candidates});
        return result.load();
    }
}

template <typename Fallback, typename Function, std::size_t Extent>
auto dispatch(const UInt &tag, Fallback &&fallback, std::span<const DispatchCase<Function>, Extent> candidates) {
    return dispatch(tag, DispatchCandidates{}, std::forward<Fallback>(fallback), candidates);
}

// The types describe host implementations. No instance, function pointer or
// type identity is stored in the device program.
template <typename... Implementations> struct DispatchTable {
  private:
    template <typename M> static consteval std::uint32_t tag_of() {
        if constexpr (requires { typename std::integral_constant<decltype(M::tag), M::tag>; }) {
            return detail::dispatch_tag<M::tag>();
        } else {
            static_assert(sizeof(M) == 0, "DispatchTable members require a static constant integer or enum tag");
            return 0u;
        }
    }
    static consteval bool unique_tags() {
        constexpr std::array<std::uint32_t, sizeof...(Implementations)> tags{tag_of<Implementations>()...};
        for (std::size_t i = 0; i < tags.size(); ++i)
            for (std::size_t j = 0; j < i; ++j)
                if (tags[i] == tags[j]) return false;
        return true;
    }
    static_assert(unique_tags(), "DispatchTable tags must be unique");

    // A constrained generic lambda selects the implementations of this operation
    // before the runtime candidate registry further restricts recording.
    template <typename M, typename Match> static auto make_case(Match &match) {
        if constexpr (requires { match.template operator()<M>(); }) {
            return std::tuple{dispatch_case(tag_of<M>(), [&]() -> decltype(auto) {
                return match.template operator()<M>();
            })};
        } else {
            return std::tuple{};
        }
    }

  public:
    template <typename Fallback, typename Match>
    static auto dispatch(const UInt &selector, const DispatchCandidates &candidates, Fallback &&fallback, Match &&match) {
        return std::apply(
            [&](auto... cases) {
                return dsl::dispatch(selector, candidates, std::forward<Fallback>(fallback), std::move(cases)...);
            },
            std::tuple_cat(make_case<Implementations>(match)...));
    }

    template <typename Fallback, typename Match>
    static auto dispatch(const UInt &selector, Fallback &&fallback, Match &&match) {
        return dispatch(selector, DispatchCandidates{}, std::forward<Fallback>(fallback), std::forward<Match>(match));
    }
};

} // namespace runes::dsl

namespace runes {
using dsl::DispatchTable;
} // namespace runes
