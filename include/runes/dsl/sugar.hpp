#pragma once

#ifndef RUNES_ENABLE_DOLLAR_SYNTAX
#error "Link Runes::DollarSyntax before including <runes/dsl/sugar.hpp>"
#endif

#if !defined(RUNES_DOLLAR_SYNTAX_SUPPORTED) || !RUNES_DOLLAR_SYNTAX_SUPPORTED
#error "This compiler does not support '$' identifiers; use the standard C++ control-flow builders from <runes/dsl.hpp>"
#endif

#include <source_location>
#include <runes/dsl/syntax.hpp>

#define $if(...)                                                                                               \
    ::runes::dsl::detail::IfBuilder{::runes::dsl::detail::predicate_value((__VA_ARGS__)),                      \
                                    ::runes::SourceLocation::current()} %                                      \
        [&]() -> void

#define $else / [&]() -> void

#define $elif(...)                                                                                             \
    *::runes::dsl::detail::ElseIfCondition{                                                                     \
        [&]() { return ::runes::dsl::detail::predicate_value((__VA_ARGS__)); }, ::runes::SourceLocation::current()} % \
        [&]() -> void

#define $while(...)                                                                                            \
    ::runes::dsl::detail::WhileBuilder{[&]() { return ::runes::dsl::detail::predicate_value((__VA_ARGS__)); }, \
                                       ::runes::SourceLocation::current()} %                                   \
        [&]() -> void

#define $loop                                                                                                  \
    ::runes::dsl::detail::LoopBuilder{::runes::SourceLocation::current()} %                                    \
        [&]() -> void

#define $for(variable, ...)                                                                                    \
    ::runes::dsl::detail::make_for(::runes::SourceLocation::current(),                                         \
                                   __VA_ARGS__) %                                                              \
        [&](auto variable) -> void

#define $break ::runes::dsl::break_(std::source_location::current())
#define $continue ::runes::dsl::continue_(std::source_location::current())
#define $return(...)                                                                                           \
    ::runes::dsl::return_at(::runes::SourceLocation::current() __VA_OPT__(,)                                   \
                                __VA_ARGS__)
