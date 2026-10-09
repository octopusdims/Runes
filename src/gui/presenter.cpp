#include "presenter.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#elif !defined(__APPLE__)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <wayland-client.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace runes::window_detail {
void resize_rgba8(std::span<const std::uint8_t> input, WindowSize source, std::size_t stride, WindowSize destination,
                  std::vector<std::uint8_t> &output) {
    const auto count = std::uint64_t(destination.width) * destination.height;
    if (count > std::numeric_limits<std::size_t>::max() / 4) throw std::invalid_argument("software frame too large");
    output.resize(static_cast<std::size_t>(count) * 4);
    if (source == destination) {
        for (unsigned y = 0; y < source.height; ++y)
            std::memcpy(output.data() + std::size_t(y) * source.width * 4, input.data() + std::size_t(y) * stride,
                        std::size_t(source.width) * 4);
        for (std::size_t i = 3; i < output.size(); i += 4) output[i] = 255;
        return;
    }
    struct Horizontal {
        unsigned a, b;
        float weight;
    };
    std::vector<Horizontal> horizontal(destination.width);
    for (unsigned x = 0; x < destination.width; ++x) {
        const auto u =
            std::clamp((double(x) + .5) * source.width / destination.width - .5, 0., double(source.width - 1));
        const auto a = static_cast<unsigned>(u);
        horizontal[x] = {a, std::min(a + 1, source.width - 1), static_cast<float>(u - a)};
    }
    for (unsigned y = 0; y < destination.height; ++y) {
        const auto v =
            std::clamp((double(y) + .5) * source.height / destination.height - .5, 0., double(source.height - 1));
        const auto a = static_cast<unsigned>(v), b = std::min(a + 1, source.height - 1);
        const auto weight = static_cast<float>(v - a);
        const auto *top = input.data() + std::size_t(a) * stride, *bottom = input.data() + std::size_t(b) * stride;
        for (unsigned x = 0; x < destination.width; ++x) {
            const auto h = horizontal[x];
            auto *pixel = output.data() + (std::size_t(y) * destination.width + x) * 4;
            for (unsigned c = 0; c < 3; ++c)
                pixel[c] = static_cast<std::uint8_t>(
                    std::lerp(std::lerp(float(top[h.a * 4 + c]), float(top[h.b * 4 + c]), h.weight),
                              std::lerp(float(bottom[h.a * 4 + c]), float(bottom[h.b * 4 + c]), h.weight), weight) +
                    .5f);
            pixel[3] = 255;
        }
    }
}

struct SoftwareSurface::Impl {
    NativeSurface surface;
#ifdef _WIN32
    std::vector<std::uint32_t> pixels;
#elif !defined(__APPLE__)
    XImage *image{};
    GC gc{};
    wl_shm *shm{};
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
#endif
    explicit Impl(NativeSurface native) : surface(native) {
#if !defined(_WIN32) && !defined(__APPLE__)
        if (surface.kind == SurfaceKind::xlib_window) {
            gc = XCreateGC(static_cast<::Display *>(surface.display), surface.window_id, 0, nullptr);
            if (!gc) throw std::runtime_error("create software X11 graphics context failed");
        } else if (surface.kind == SurfaceKind::wayland_surface) {
            auto *display = static_cast<wl_display *>(surface.display);
            auto *registry = wl_display_get_registry(display);
            if (!registry) throw std::runtime_error("create software Wayland registry failed");
            static const wl_registry_listener listener{
                [](void *data, wl_registry *registry, std::uint32_t name, const char *interface, std::uint32_t) {
                    auto &self = *static_cast<Impl *>(data);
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
#endif
    }
    ~Impl() {
#if !defined(_WIN32) && !defined(__APPLE__)
        slots.clear();
        if (shm) wl_shm_destroy(shm);
        if (image) XDestroyImage(image);
        if (gc) XFreeGC(static_cast<::Display *>(surface.display), gc);
#endif
    }
    std::expected<bool, Error> present(std::span<const std::uint8_t> input, WindowSize size) {
#ifdef _WIN32
        if (surface.kind != SurfaceKind::win32_window) return unsupported();
        pixels.resize(std::size_t(size.width) * size.height);
        for (std::size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = (std::uint32_t(input[i * 4]) << 16) | (std::uint32_t(input[i * 4 + 1]) << 8) | input[i * 4 + 2];
        const auto window = static_cast<HWND>(surface.handle);
        const auto dc = GetDC(window);
        if (!dc) return failure("get software window DC failed");
        BITMAPINFO bitmap{};
        bitmap.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bitmap.bmiHeader.biWidth = static_cast<LONG>(size.width);
        bitmap.bmiHeader.biHeight = -static_cast<LONG>(size.height);
        bitmap.bmiHeader.biPlanes = 1;
        bitmap.bmiHeader.biBitCount = 32;
        bitmap.bmiHeader.biCompression = BI_RGB;
        const auto result = StretchDIBits(dc, 0, 0, size.width, size.height, 0, 0, size.width, size.height,
                                          pixels.data(), &bitmap, DIB_RGB_COLORS, SRCCOPY);
        ReleaseDC(window, dc);
        if (result == GDI_ERROR) return failure("software DIB presentation failed");
        return result != 0;
#elif !defined(__APPLE__)
        if (surface.kind == SurfaceKind::xlib_window) return present_x11(input, size);
        if (surface.kind == SurfaceKind::wayland_surface) return present_wayland(input, size);
        return unsupported();
#else
        return unsupported();
#endif
    }
    static std::unexpected<Error> failure(std::string message) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = std::move(message)});
    }
    static std::unexpected<Error> unsupported() {
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "software presentation requires Win32, X11 or Wayland"});
    }
#if !defined(_WIN32) && !defined(__APPLE__)
    std::expected<bool, Error> present_x11(std::span<const std::uint8_t> input, WindowSize size) {
        auto *display = static_cast<::Display *>(surface.display);
        if (!image || image->width != int(size.width) || image->height != int(size.height)) {
            if (image) XDestroyImage(image);
            image = nullptr;
            XWindowAttributes attributes;
            if (!XGetWindowAttributes(display, surface.window_id, &attributes))
                return failure("query software X11 window failed");
            image = XCreateImage(display, attributes.visual, attributes.depth, ZPixmap, 0, nullptr, size.width,
                                 size.height, 32, 0);
            if (!image) return failure("create software X11 image failed");
            image->data = static_cast<char *>(std::calloc(size.height, image->bytes_per_line));
            if (!image->data) {
                XDestroyImage(image);
                image = nullptr;
                return failure("allocate software X11 image failed");
            }
        }
        const auto channel = [](std::uint8_t value, unsigned long mask) {
            if (!mask) return 0ul;
            unsigned shift = 0;
            while (!(mask & (1ul << shift))) ++shift;
            return ((static_cast<unsigned long>(value) * (mask >> shift) + 127) / 255 << shift) & mask;
        };
        for (unsigned y = 0; y < size.height; ++y)
            for (unsigned x = 0; x < size.width; ++x) {
                const auto *p = input.data() + (std::size_t(y) * size.width + x) * 4;
                const auto pixel =
                    channel(p[0], image->red_mask) | channel(p[1], image->green_mask) | channel(p[2], image->blue_mask);
                XPutPixel(image, x, y, pixel);
            }
        XPutImage(display, surface.window_id, gc, image, 0, 0, 0, 0, size.width, size.height);
        XFlush(display);
        return true;
    }
    std::expected<bool, Error> present_wayland(std::span<const std::uint8_t> input, WindowSize size) {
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
            if (slots.size() == 3) return false;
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
#endif
};
SoftwareSurface::SoftwareSurface(NativeSurface surface) : _impl(std::make_unique<Impl>(surface)) {}
SoftwareSurface::~SoftwareSurface() = default;
std::expected<bool, Error> SoftwareSurface::present(std::span<const std::uint8_t> input, WindowSize size) {
    return _impl->present(input, size);
}
} // namespace runes::window_detail
