#include "presenter.hpp"
#include <wayland-client.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
namespace runes::window_detail {
namespace {
class WaylandPresenter final : public NativePresenter {
    NativeSurface surface;
    wl_shm *shm{};
    std::uint32_t capacity;
    struct Slot {
        wl_buffer *buffer{};
        void *data{MAP_FAILED};
        std::size_t bytes{};
        WindowSize size{};
        bool busy{};
        ~Slot() {
            if (buffer) wl_buffer_destroy(buffer);
            // Unmapping our view never truncates the compositor's backing file.
            if (data != MAP_FAILED) munmap(data, bytes);
        }
    };
    std::vector<std::unique_ptr<Slot>> slots;

  public:
    WaylandPresenter(NativeSurface native, std::uint32_t count) : surface(std::move(native)), capacity(count) {
        auto *display = static_cast<wl_display *>(surface.display);
        auto *registry = wl_display_get_registry(display);
        if (!registry) throw std::runtime_error("create software Wayland registry failed");
        static const wl_registry_listener listener{
            [](void *data, wl_registry *registry, std::uint32_t name, const char *interface, std::uint32_t) {
                auto &self = *static_cast<WaylandPresenter *>(data);
                if (!self.shm && std::strcmp(interface, "wl_shm") == 0)
                    self.shm = static_cast<wl_shm *>(wl_registry_bind(registry, name, &wl_shm_interface, 1));
            },
            [](void *, wl_registry *, std::uint32_t) {}};
        wl_registry_add_listener(registry, &listener, this);
        const auto result = wl_display_roundtrip(display);
        wl_registry_destroy(registry);
        if (result < 0 || !shm) {
            if (shm) wl_shm_destroy(shm);
            shm = nullptr;
            throw std::runtime_error("Wayland compositor does not provide software shared memory");
        }
    }
    ~WaylandPresenter() override {
        slots.clear();
        if (shm) wl_shm_destroy(shm);
    }
    bool available() const noexcept override {
        return slots.size() < capacity ||
               std::any_of(slots.begin(), slots.end(), [](const auto &slot) { return !slot->busy; });
    }
    std::expected<bool, Error> present(std::span<const std::uint8_t> input, WindowSize size) override {
        const auto bytes = std::uint64_t(size.width) * size.height * 4;
        if (bytes > INT32_MAX) return failure("software Wayland frame exceeds shared-memory limits");
        Slot *slot{};
        for (auto &candidate : slots)
            if (!candidate->busy) {
                if (candidate->size == size) {
                    slot = candidate.get();
                    break;
                }
                if (!slot) slot = candidate.get();
            }
        if (!slot) {
            if (slots.size() == capacity) return false;
            slots.push_back(std::make_unique<Slot>());
            slot = slots.back().get();
        }
        if (slot->size != size) {
            // Replacing a released slot leaves every compositor-owned buffer
            // untouched, including during rapid resize and fractional scaling.
            for (auto &candidate : slots)
                if (candidate.get() == slot) {
                    candidate = std::make_unique<Slot>();
                    slot = candidate.get();
                    break;
                }
            char name[] = "/tmp/runes-shm-XXXXXX";
            const auto fd = mkstemp(name);
            if (fd < 0) return failure("create software Wayland backing file failed");
            unlink(name);
            fcntl(fd, F_SETFD, FD_CLOEXEC);
            if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
                close(fd);
                return failure("size software Wayland backing file failed");
            }
            slot->bytes = bytes;
            slot->data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (slot->data == MAP_FAILED) {
                close(fd);
                return failure("map software Wayland frame failed");
            }
            auto *pool = wl_shm_create_pool(shm, fd, static_cast<int>(bytes));
            close(fd);
            if (!pool) return failure("create software Wayland pool failed");
            slot->buffer =
                wl_shm_pool_create_buffer(pool, 0, size.width, size.height, size.width * 4, WL_SHM_FORMAT_XRGB8888);
            wl_shm_pool_destroy(pool);
            if (!slot->buffer) return failure("create software Wayland buffer failed");
            static const wl_buffer_listener release{
                [](void *data, wl_buffer *) { static_cast<Slot *>(data)->busy = false; }};
            wl_buffer_add_listener(slot->buffer, &release, slot);
            slot->size = size;
        }
        auto *pixels = static_cast<std::uint32_t *>(slot->data);
        for (std::size_t i = 0; i < bytes / 4; ++i)
            pixels[i] = 0xff000000u | (std::uint32_t(input[i * 4]) << 16) | (std::uint32_t(input[i * 4 + 1]) << 8) |
                        input[i * 4 + 2];
        auto *surface = static_cast<wl_surface *>(this->surface.handle);
        // GLFW owns configure, buffer scale and its fractional-scale viewport.
        // Damage in surface coordinates remains valid on old wl_surface versions.
        wl_surface_attach(surface, slot->buffer, 0, 0);
        wl_surface_damage(surface, 0, 0, INT32_MAX, INT32_MAX);
        wl_surface_commit(surface);
        slot->busy = true;
        if (wl_display_flush(static_cast<wl_display *>(this->surface.display)) < 0 && errno != EAGAIN)
            return failure("flush software Wayland presentation failed");
        return true;
    }
};
} // namespace
std::unique_ptr<NativePresenter> make_wayland_presenter(NativeSurface native, std::uint32_t count) {
    return std::make_unique<WaylandPresenter>(std::move(native), count);
}
} // namespace runes::window_detail
