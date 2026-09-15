#import <AppKit/AppKit.h>

namespace runes::window_detail {
// GLFW owns the NSWindow and view. Only the opaque view crosses into Runtime;
// its Metal backend owns the CAMetalLayer and native presentation resources.
void *cocoa_view(void *window) {
    return (__bridge void *)[(__bridge NSWindow *)window contentView];
}
} // namespace runes::window_detail
