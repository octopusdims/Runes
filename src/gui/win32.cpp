#include "presenter.hpp"
#define NOMINMAX
#include <windows.h>
namespace runes::window_detail {
namespace {
class Win32Presenter final : public NativePresenter {
    NativeSurface surface;
    std::vector<std::uint32_t> pixels;

  public:
    explicit Win32Presenter(NativeSurface native) : surface(std::move(native)) {}
    std::expected<bool, Error> present(std::span<const std::uint8_t> input, WindowSize size) override {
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
    }
};
} // namespace
std::unique_ptr<NativePresenter> make_win32_presenter(NativeSurface native) {
    return std::make_unique<Win32Presenter>(std::move(native));
}
} // namespace runes::window_detail
