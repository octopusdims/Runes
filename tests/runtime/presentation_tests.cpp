#include <runes/backends/interpreter.hpp>
#include <iostream>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) {
        throw std::runtime_error{message};
    }
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
}
struct Probe {
    bool available{true};
    unsigned encoded{0}, acquired{0};
    std::vector<detail::ResourceDependency> dependencies;
};
class MockPresent final : public detail::ExtensionCommand {
    std::shared_ptr<detail::SwapchainImpl> _chain;
    std::shared_ptr<detail::TextureState> _image;
    std::shared_ptr<Probe> _probe;

  public:
    MockPresent(std::shared_ptr<detail::SwapchainImpl> chain, std::shared_ptr<detail::TextureState> image,
                std::shared_ptr<Probe> probe)
        : _chain{chain}, _image{image}, _probe{probe} {}
    std::vector<detail::ResourceUsage> resource_usages() const override {
        return {{_image, runes::ResourceAccess::read, detail::PipelineStage::graphics},
                {_chain, runes::ResourceAccess::write, detail::PipelineStage::graphics}};
    }
    std::expected<void, Error> validate(DeviceId id) const override {
        if (id != _chain->device_id || id != _image->device_id) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding});
        }
        return {};
    }
    std::expected<void, Error> encode(const detail::NativeCommandContext &) const override {
        ++_probe->encoded;
        return {};
    }
};
class MockSwapchain final : public detail::SwapchainImpl, public std::enable_shared_from_this<MockSwapchain> {
    std::shared_ptr<Probe> _probe;

  public:
    explicit MockSwapchain(std::shared_ptr<Probe> probe) : _probe{probe} {}
    std::expected<void, Error> configure(SwapchainOptions next) override {
        options = next;
        return {};
    }
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    prepare_present(std::shared_ptr<detail::TextureState> image) override {
        if (!_probe->available) {
            return std::shared_ptr<detail::ExtensionCommand>{};
        }
        ++_probe->acquired;
        return std::make_shared<MockPresent>(shared_from_this(), std::move(image), _probe);
    }
};
class MockStream final : public detail::StreamImpl {
    DeviceId _device;
    std::shared_ptr<Probe> _probe;

  public:
    MockStream(DeviceId id, std::shared_ptr<Probe> probe) : _device{id}, _probe{probe} {}
    std::expected<std::shared_ptr<detail::Completion>, Error> enqueue_prepared(detail::CommandList list) override {
        _probe->dependencies = list.dependencies;
        for (const auto &command : list.commands) {
            if (auto extension = std::get_if<std::shared_ptr<detail::ExtensionCommand>>(&command)) {
                require((*extension)->encode({.device_id = _device}));
            }
        }
        auto completion = std::make_shared<detail::Completion>();
        completion->device_id = _device;
        completion->dependencies = list.waits;
        completion->finish();
        return completion;
    }
};
class MockDevice final : public detail::DeviceImpl {
    std::shared_ptr<Probe> _probe;

  public:
    explicit MockDevice(std::shared_ptr<Probe> probe) : _probe{probe} {}
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::custom; }
    std::string name() const override { return "mock presentation"; }
    DeviceCapabilities capabilities() const noexcept override { return {.presentation = true}; }
    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc) override { return {}; }
    std::shared_ptr<detail::SamplerState> create_sampler(detail::Filter, detail::AddressMode,
                                                         detail::AddressMode) override {
        return {};
    }
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc desc) override {
        auto image = std::make_shared<detail::TextureState>();
        image->owner = shared_from_this();
        image->device_id = device_id();
        image->width = desc.width;
        image->height = desc.height;
        image->type = runes::type_of<float4>();
        return image;
    }
    std::expected<std::shared_ptr<detail::StreamImpl>, Error> create_stream() override {
        return std::make_shared<MockStream>(device_id(), _probe);
    }
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
    compile_impl(std::shared_ptr<const ir::Function> function, CompileOptions) override {
        auto pipeline = std::make_shared<detail::PipelineImpl>();
        pipeline->owner = shared_from_this();
        pipeline->device_id = device_id();
        pipeline->function = std::move(function);
        pipeline->backend = kind();
        return pipeline;
    }
    std::expected<std::shared_ptr<detail::SwapchainImpl>, Error>
    create_swapchain(NativeSurface, SwapchainOptions options) override {
        auto chain = std::make_shared<MockSwapchain>(_probe);
        chain->owner = shared_from_this();
        chain->device_id = device_id();
        chain->options = options;
        return chain;
    }
};

void contracts() {
    auto probe = std::make_shared<Probe>();
    Device device{std::make_shared<MockDevice>(probe)};
    Device other{std::make_shared<MockDevice>(std::make_shared<Probe>())};
    // Opaque token only; a mock backend never dereferences native platform handles.
    NativeSurface surface{SurfaceKind::cocoa_view, probe.get()};
    check(!Device{}.create_swapchain(surface), "invalid device created a swapchain");
    check(!device.create_swapchain({}), "empty surface accepted");
    check(!device.create_swapchain(surface, {.width = 0}), "zero extent accepted");
    check(!device.create_swapchain(surface, {.buffer_count = 1}), "invalid buffer count accepted");
    auto cpu = interpreter::create_device();
    const auto unsupported = cpu.create_swapchain(surface);
    check(!cpu.capabilities().presentation && !unsupported &&
              unsupported.error().code == ErrorCode::unsupported,
          "headless backend did not reject presentation explicitly");
    auto chain = require(device.create_swapchain(surface, {65, 37, false, 3}));
    check(chain.valid() && chain.device_id() == device.id(), "swapchain lost device ownership");
    require(chain.resize(127, 73));
    require(chain.set_vsync(true));
    check(chain.options().width == 127 && chain.options().height == 73 && chain.options().vsync,
          "resize/vsync did not reach the backend");
    check(!chain.resize(0, 1) && chain.options().width == 127, "bad resize mutated state");
    check(!Swapchain{}.set_vsync(false) && !Swapchain{}.resize(1, 1),
          "empty swapchain accepted configuration");
    auto image = device.create_texture2d(65, 37);
    auto foreign = other.create_texture2d(65, 37);
    CommandEncoder invalid;
    check(!invalid.present(chain, foreign) && !invalid.present({}, image) && !invalid.present(chain, {}),
          "present accepted invalid or foreign resources");
    check(probe->acquired == 0, "invalid present acquired a drawable");
    probe->available = false;
    check(!require(invalid.present(chain, image)) && invalid.empty(),
          "unavailable drawable changed encoder state");
    probe->available = true;

    Kernel2D fill = [](TextureWrite<float4> out) {
        out.write(dsl::make_uint2(dispatch_id().x, dispatch_id().y), def(float4{1, 0, 0, 1}));
    };
    auto pipeline = require(device.compile(fill));
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(image), DispatchSize::two(65, 37), ThreadgroupSize::two(8, 8)));
    check(require(encoder.present(chain, image)), "present was not recorded");
    require(encoder.dispatch(pipeline(image), DispatchSize::two(65, 37), ThreadgroupSize::two(8, 8)));
    check(require(encoder.present(chain, image)), "second present was not recorded");
    // Commands, not caller handles, keep the acquired frame and resources alive.
    chain = {};
    require(require(device.submit(std::move(encoder))).wait());
    check(probe->encoded == 2, "present was not routed through the same command stream");
    bool raw = false, war = false;
    for (const auto &dependency : probe->dependencies) {
        raw |= dependency.before == 0 && dependency.after == 1 &&
               dependency.source_stage == detail::PipelineStage::compute &&
               dependency.target_stage == detail::PipelineStage::graphics;
        war |= dependency.before == 1 && dependency.after == 2;
    }
    check(raw && war, "compute/present resource hazards were lost");
    auto another = require(device.create_swapchain(surface));
    check(!encoder.present(another, image), "submitted encoder recorded a presentation");
    CommandEncoder wrong_stream;
    check(require(wrong_stream.present(another, image)), "valid present rejected");
    check(!other.submit(std::move(wrong_stream)) && probe->encoded == 2,
          "foreign stream encoded a presentation");
    // Break the test probe's intentional observation references to resources/device.
    probe->dependencies.clear();
}
} // namespace

int main() {
    try {
        contracts();
        std::cout << "presentation contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
