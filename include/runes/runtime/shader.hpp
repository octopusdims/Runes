#pragma once

#include <concepts>
#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <runes/dsl/func.hpp>
#include <runes/runtime/buffer.hpp>
#include <runes/runtime/image.hpp>
#include <runes/runtime/rhi/pipeline.hpp>
#include <runes/runtime/sampler.hpp>

namespace runes {

namespace detail {

template<typename T>
struct is_runtime_buffer : std::false_type {};

template<typename Parameter, typename Argument>
struct binding_compatible : std::false_type {};

template<DslPrimitive T>
struct is_runtime_buffer<Buffer<T>> : std::true_type { using element_type = T; };

template<typename T, ir::Access A, typename U>
struct binding_compatible<dsl::BufferArg<T, A>, Buffer<U>>
    : std::bool_constant<std::same_as<T, U>> {};

template<typename T, ir::Access A, typename U>
struct binding_compatible<dsl::TextureArg<T, A>, Texture2D<U>>
    : std::bool_constant<std::same_as<T, U>> {};

template<>
struct binding_compatible<dsl::SamplerRef, Sampler> : std::true_type {};

template<typename T, typename U>
struct binding_compatible<dsl::Uniform<T>, UniformValue<U>>
    : std::bool_constant<std::same_as<T, U>> {};

// A const host handle does not make device storage read-only. The shader's
// resource proxy Access is the device-side permission contract.
template<typename Parameter, typename Argument>
inline constexpr bool binding_compatible_v =
    binding_compatible<std::remove_cvref_t<Parameter>,
                       std::remove_cvref_t<Argument>>::value;

} // namespace detail

class BoundKernel {
private:
    std::shared_ptr<detail::PipelineImpl> _pipeline;
    std::vector<detail::ResourceBinding> _bindings;

    BoundKernel(std::shared_ptr<detail::PipelineImpl> pipeline,
                std::vector<detail::ResourceBinding> bindings)
        : _pipeline{std::move(pipeline)}, _bindings{std::move(bindings)} {}

    template<unsigned, typename>
    friend class ComputePipeline;
    friend class CommandEncoder;
};

template<unsigned Dimensions, typename ParameterTuple>
class ComputePipeline;

template<unsigned Dimensions, typename... Parameters>
class ComputePipeline<Dimensions, std::tuple<Parameters...>> {
private:
    std::shared_ptr<detail::PipelineImpl> _impl;
    std::vector<ir::CapturedResource> _captures;
    explicit ComputePipeline(std::shared_ptr<detail::PipelineImpl> impl,
                             std::vector<ir::CapturedResource> captures)
        : _impl{std::move(impl)}, _captures{std::move(captures)} {}
    friend class Device;

public:
    static constexpr unsigned dimensions = Dimensions;

    ComputePipeline() = default;

    template<typename... Arguments>
        requires(sizeof...(Arguments) == sizeof...(Parameters) &&
                 (detail::binding_compatible_v<Parameters, Arguments> && ...))
    [[nodiscard]] BoundKernel operator()(Arguments &&...arguments) const {
        return BoundKernel{_impl, detail::merge_captured_bindings(
                                      {arguments.binding()...}, _captures)};
    }

    [[nodiscard]] std::string_view generated_source() const noexcept {
        return _impl ? std::string_view{_impl->generated_source} : std::string_view{};
    }
};

} // namespace runes
