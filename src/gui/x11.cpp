#include "presenter.hpp"
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <cstdlib>
#include <stdexcept>
namespace runes::window_detail {
namespace {
class X11Presenter final : public NativePresenter {
    NativeSurface surface;
    XImage *image{};
    GC gc{};

  public:
    explicit X11Presenter(NativeSurface native) : surface(std::move(native)) {
        gc = XCreateGC(static_cast<::Display *>(surface.display), surface.window_id, 0, nullptr);
        if (!gc) throw std::runtime_error("create software X11 graphics context failed");
    }
    ~X11Presenter() override {
        if (image) XDestroyImage(image);
        if (gc) XFreeGC(static_cast<::Display *>(surface.display), gc);
    }
    std::expected<bool, Error> present(std::span<const std::uint8_t> input, WindowSize size) override {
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
};
} // namespace
std::unique_ptr<NativePresenter> make_x11_presenter(NativeSurface native) {
    return std::make_unique<X11Presenter>(std::move(native));
}
} // namespace runes::window_detail
