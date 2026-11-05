#include <runes/compute.hpp>
#include <runes/runtime.hpp>
#ifdef RUNES_CONSUMER_VULKAN
#include <runes/interop/vulkan.hpp>
#include <runes/backends/vulkan.hpp>
namespace native = runes::vulkan::interop;
static_assert(std::is_pointer_v<decltype(&vkCreateBuffer)>);
#else
#include <runes/interop/metal.hpp>
#include <runes/backends/metal.hpp>
namespace native = runes::metal::interop;
#endif
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

template<class T> T take(std::expected<T, runes::Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void take(std::expected<void, runes::Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
int main() {
    try {
#ifdef RUNES_CONSUMER_VULKAN
        auto created = runes::vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr});
#else
        auto created = runes::metal::create_device();
#endif
        if (!created) {
            std::cerr << created.error().describe() << '\n';
            return created.error().code == runes::ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*created);
        const std::array<std::uint32_t, 5> initial{0, 1, 0x80000001u, 0xffffffffu, 1234567};
        auto buffer = take(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{initial}));
        auto context = take(native::open(device));
        auto native_device = take(native::native_device(context));
        if (!native_device.valid() || !native_device.device()) throw std::runtime_error("missing native device lease");
        auto lease = take(native::export_buffer(context, buffer));
        auto retained = take(native::reimport_buffer(context, lease));
        if (retained.state() != buffer.state() || lease.count() != initial.size())
            throw std::runtime_error("lease lost canonical storage");
        buffer = {};
        auto pipeline = take(device.compile(runes::Kernel1D{[](runes::BufferReadWrite<std::uint32_t> values) {
            const auto i = runes::dispatch_id().x;
            values.write(i, values.read(i) * 3u + 1u);
        }}));
        runes::CommandEncoder first;
        take(first.dispatch(pipeline(retained), static_cast<std::uint32_t>(initial.size())));
        auto producer = take(device.submit(std::move(first)));
        auto signal = take(native::export_signal(context, producer));
        const std::array uses{take(runes::interop::use(retained, runes::ResourceAccess::read_write))};
        const std::array signals{signal};
        runes::CommandEncoder second;
        take(native::acquire(context, second, uses, signals));
        take(second.dispatch(pipeline(retained), static_cast<std::uint32_t>(initial.size())));
        auto readback = take(second.download(retained));
        auto completed = take(device.submit(std::move(second)));
        take(completed.wait());
        auto values = take(readback.wait());
        for (std::size_t i = 0; i < initial.size(); ++i)
            if (values[i] != initial[i] * 9u + 4u) throw std::runtime_error("installed interop ordering failed");
        bool callback = false;
        take(signal.on_complete([&](auto result) { callback = bool(result); }));
        if (!callback) throw std::runtime_error("completed signal status missing");
        std::cout << "installed native interop passed on " << device.name() << '\n';
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
