#include <runes/compiler.hpp>
#include <runes/backends/interpreter.hpp>
#include "pipeline.hpp"
#include "resource.hpp"
#include "stream.hpp"
#include "value.hpp"
#include "ir/uniformity.hpp"
#include "core/compile_cache.hpp"
#include <limits>

namespace runes::interpreter::detail {

namespace {
class InterpreterDevice final : public rhi::DeviceImpl {
    std::shared_ptr<DebugTrace> _trace;
    using Program = std::shared_ptr<const InterpreterProgram>;
    // With optimization disabled, successive preparations can refer to the
    // same caller-owned IR while requiring different layouts and segments.
    runes::detail::CompileCache<std::shared_ptr<const compiler::PreparedEntry>, Program> _programs;
  public:
    explicit InterpreterDevice(std::shared_ptr<DebugTrace> trace) : _trace{std::move(trace)} {}
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::interpreter; }
    std::string name() const override { return "Runes CPU interpreter"; }
    DeviceCapabilities capabilities() const noexcept override {
        // The interpreter materializes only active lanes in partial groups.
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        return {.max_threadgroup_size_x = limit, .max_threadgroup_size_y = limit,
                .max_threadgroup_size_z = limit, .max_threads_per_threadgroup = limit,
                .texture_tables = {true, true, limit}};
    }

    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc desc) override {
        auto state = std::make_shared<CpuBuffer>(desc.element_size * desc.count);
        rhi::initialize_resource(*state, desc, shared_from_this());
        return state;
    }
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc desc) override {
        const auto size = desc.storage_bytes();
        auto state = std::make_shared<CpuTexture>(size);
        rhi::initialize_resource(*state, desc, shared_from_this());
        return state;
    }
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                      rhi::AddressMode v) override {
        auto state = std::make_shared<rhi::SamplerState>();
        rhi::initialize_resource(*state, filter, u, v, shared_from_this());
        return state;
    }
    std::shared_ptr<rhi::SamplerState> create_mip_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                         rhi::AddressMode v, rhi::Filter mip) override {
        auto state = create_sampler(filter, u, v);
        state->mip_filter = mip;
        return state;
    }
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override {
        return detail::create_stream(device_id());
    }

protected:
  std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(const rhi::ComputeCompileRequest &request) override {
      const auto &function = request.prepared->function;
      for (const auto &node : function->nodes) {
          if (node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded) {
              return std::unexpected(
                  node_error(ErrorCode::unsupported, "hardware ray tracing is not supported by the interpreter", node));
          }
      }
      for (const auto &parameter : function->parameters) {
          if (parameter.kind == runes::ParameterKind::acceleration_structure) {
              return std::unexpected(Error{.code = ErrorCode::unsupported,
                                           .message = "acceleration structures are not supported by the interpreter"});
          }
      }
      auto pipeline = std::make_shared<InterpreterPipeline>(request);
      pipeline->trace = _trace;
      pipeline->owner = shared_from_this();
      pipeline->device_id = device_id();
      pipeline->backend = kind();
      bool hit{};
      auto program = _programs.get(request.prepared, hit, [&]() -> std::expected<Program, Error> {
          return std::make_shared<const InterpreterProgram>(LaneStateLayout{*function},
              execution_segments(*function), ir::detail::has_nested_barriers(*function), ir::dump(*function));
      });
      if (!program) return std::unexpected(program.error());
      pipeline->program = std::move(*program);
      pipeline->generated_source = pipeline->program->source;
      return pipeline;
  }
};
} // namespace

} // namespace runes::interpreter::detail

namespace runes::interpreter {
Device create_device() { return create_debug_device(nullptr); }
Device create_debug_device(std::shared_ptr<DebugTrace> trace) {
    return Device{std::make_shared<detail::InterpreterDevice>(std::move(trace))};
}
} // namespace runes::interpreter
