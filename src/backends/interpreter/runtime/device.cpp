#include <runes/interpreter.hpp>
#include "pipeline.hpp"
#include "resource.hpp"
#include "stream.hpp"
#include "../execution/value.hpp"
#include <limits>

namespace runes::interpreter::internal {

class InterpreterDevice final : public detail::DeviceImpl {
public:
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::interpreter; }
    std::string name() const override { return "Runes CPU interpreter"; }
    DeviceCapabilities capabilities() const noexcept override {
        // The interpreter materializes only active lanes in partial groups.
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        return {.max_threadgroup_size_x = limit, .max_threadgroup_size_y = limit,
                .max_threadgroup_size_z = limit, .max_threads_per_threadgroup = limit};
    }

    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc desc) override {
        auto state = std::make_shared<CpuBuffer>(desc.element_size * desc.count);
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->type = desc.type;
        state->element_size = desc.element_size;
        state->count = desc.count;
        return state;
    }
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc desc) override {
        auto size = static_cast<std::size_t>(desc.width) * desc.height *
                    (desc.format == detail::TextureFormat::rgba32float ? sizeof(float4) : sizeof(float));
        auto state = std::make_shared<CpuTexture>(size);
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->type = ir::type_of<float4>();
        state->width = desc.width;
        state->height = desc.height;
        state->format = desc.format;
        return state;
    }
    std::shared_ptr<detail::SamplerState> create_sampler(
        detail::Filter filter, detail::AddressMode u, detail::AddressMode v) override {
        auto state = std::make_shared<detail::SamplerState>();
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->filter = filter;
        state->address_u = u;
        state->address_v = v;
        return state;
    }
    std::expected<std::shared_ptr<detail::StreamImpl>, Error> create_stream() override {
        return internal::create_stream(device_id());
    }
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error> compile(
        std::shared_ptr<const ir::Function> function, CompileOptions options) override {
        (void)options;
        if (auto result = ir::validate(*function); !result) { return std::unexpected(result.error()); }
        for (const auto &node : function->nodes) {
            if (node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded) {
                return std::unexpected(node_error(ErrorCode::unsupported,
                    "hardware ray tracing is not supported by the interpreter", node));
            }
        }
        for (const auto &parameter : function->parameters) {
            if (parameter.kind == ir::ParameterKind::acceleration_structure) {
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "acceleration structures are not supported by the interpreter"});
            }
        }
        auto pipeline = std::make_shared<InterpreterPipeline>();
        pipeline->owner = shared_from_this();
        pipeline->device_id = device_id();
        pipeline->backend = kind();
        pipeline->function = std::move(function);
        pipeline->generated_source = ir::dump(*pipeline->function);
        return pipeline;
    }
};

} // namespace runes::interpreter::internal

namespace runes::interpreter {
Device create_device() { return Device{std::make_shared<internal::InterpreterDevice>()}; }
} // namespace runes::interpreter
