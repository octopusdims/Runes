#pragma once

#include <runes/dsl/value.hpp>

namespace runes {

template <typename T> struct binding_group_traits;
template <typename T>
concept RegisteredBindingGroup = requires { binding_group_traits<T>::members; };

namespace dsl {
template <RegisteredBindingGroup T> class BindingGroup;
namespace detail {
// Runtime supplies the resource-handle mappings. Pure data and nested
// groups are also usable by a standalone DSL consumer.
template <typename T> struct binding_proxy;
template <DataType T> struct binding_proxy<T> {
    using type = Value<T>;
};
template <RegisteredBindingGroup T> struct binding_proxy<T> {
    using type = BindingGroup<T>;
};
template <typename T> using binding_proxy_t = typename binding_proxy<T>::type;

template <typename T> struct is_binding_group : std::false_type {};
template <RegisteredBindingGroup T> struct is_binding_group<BindingGroup<T>> : std::true_type {};
} // namespace detail

template <RegisteredBindingGroup T>
class BindingGroup : public binding_group_traits<T>::template member_views<detail::binding_proxy_t> {
    using Base = typename binding_group_traits<T>::template member_views<detail::binding_proxy_t>;

  public:
    using Base::Base;
};
} // namespace dsl
using dsl::BindingGroup;
} // namespace runes

// Construct members in declaration order, the same order used to flatten
// the corresponding host handles and dispatch values at bind time.
#define RUNES_DETAIL_GROUP_INIT(m) , m(factory.template operator()<decltype(m)>(#m))
#define RUNES_DETAIL_GROUP_VISIT(m) visitor(this->m);
#define RUNES_BINDING_GROUP(T, ...)                                                                                    \
    template <> struct runes::binding_group_traits<T> {                                                                \
        using this_type = T;                                                                                          \
        static constexpr auto members = std::tuple{RUNES_DETAIL_MAP(RUNES_DETAIL_MEMBER, __VA_ARGS__)};              \
        template <template <typename> typename Field> struct member_views : private std::tuple<> {                     \
            RUNES_DETAIL_MAP(RUNES_DETAIL_MEMBER_VIEW, __VA_ARGS__)                                                    \
            template <typename Factory> explicit member_views(std::in_place_t, Factory factory) : std::tuple<> {}     \
                RUNES_DETAIL_MAP(RUNES_DETAIL_GROUP_INIT, __VA_ARGS__) {}                                             \
            template <typename Visitor> void visit_bindings(Visitor &&visitor) const {                                \
                RUNES_DETAIL_MAP(RUNES_DETAIL_GROUP_VISIT, __VA_ARGS__)                                               \
            }                                                                                                         \
        };                                                                                                            \
    };                                                                                                                \
    static_assert(!::runes::RegisteredStruct<T> && std::tuple_size_v<decltype(runes::binding_group_traits<T>::members)> \
                      > 0, "a binding group requires at least one field and cannot also be a RUNES_STRUCT")
