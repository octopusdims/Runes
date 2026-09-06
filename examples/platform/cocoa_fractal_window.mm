#import <AppKit/AppKit.h>
#include "../fractal/fractal.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

using namespace runes;
using namespace runes::examples::fractal;

@interface FractalView : NSView <NSWindowDelegate> {
    std::unique_ptr<Renderer> _renderer;
    Options _options;
    Swapchain _swapchain;
    NSTimer *_timer;
    NSTextField *_hud;
    Clock::time_point _lastTick, _lastStats;
    std::uint64_t _lastCompleted, _submitted;
    NSPoint _lastMouse;
    BOOL _stopped;
    int _exitStatus;
}
- (instancetype)initWithFrame:(NSRect)frame
                     renderer:(std::unique_ptr<Renderer>)renderer
                      options:(Options)options;
- (void)tick:(NSTimer *)timer;
- (void)stop;
- (int)exitStatus;
@end

@implementation FractalView
- (BOOL)acceptsFirstResponder {
    return YES;
}
- (BOOL)isFlipped {
    return YES;
}
- (instancetype)initWithFrame:(NSRect)frame
                     renderer:(std::unique_ptr<Renderer>)renderer
                      options:(Options)options {
    if ((self = [super initWithFrame:frame])) {
        _renderer = std::move(renderer);
        _options = options;
        _swapchain = require(_renderer->device.create_swapchain(
            NativeSurface{SurfaceKind::cocoa_view, (__bridge void *)self},
            SwapchainOptions{options.width, options.height, options.vsync, 3}));
        _hud = [NSTextField labelWithString:@"RUNES / MANDELBROT\nWarming up Metal…"];
        _hud.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightMedium];
        _hud.textColor = [NSColor colorWithWhite:.94 alpha:1];
        _hud.backgroundColor = [NSColor colorWithWhite:.035 alpha:.88];
        _hud.drawsBackground = YES;
        _hud.frame = NSMakeRect(16, 16, frame.size.width - 32, 88);
        _hud.autoresizingMask = NSViewWidthSizable;
        [self addSubview:_hud];
        _lastTick = _lastStats = Clock::now();
        __weak FractalView *weakSelf = self;
        _renderer->metrics->wake = [weakSelf] {
            // Keep AppKit work on the main run loop, also while dragging/resizing.
            // A GPU completion, not a fixed-rate timer, drives the next active frame.
            CFRunLoopPerformBlock(CFRunLoopGetMain(), kCFRunLoopCommonModes, ^{
              [weakSelf tick:nil];
            });
            CFRunLoopWakeUp(CFRunLoopGetMain());
        };
        // Recovery only: visibility changes or nextDrawable returning nil can leave no
        // submissions in flight. This does not pace the active completion-driven loop.
        _timer = [NSTimer timerWithTimeInterval:0.25
                                         target:self
                                       selector:@selector(tick:)
                                       userInfo:nil
                                        repeats:YES];
        [[NSRunLoop mainRunLoop] addTimer:_timer forMode:NSRunLoopCommonModes];
    }
    return self;
}
- (void)stop {
    if (_stopped) {
        return;
    }
    _stopped = YES;
    [_timer invalidate];
    _timer = nil;
    try {
        require(_renderer->stream.synchronize());
        _renderer->metrics->wait_idle();
        report(*_renderer);
    } catch (const std::exception &error) {
        _exitStatus = 1;
        std::cerr << error.what() << '\n';
    }
}
- (int)exitStatus {
    return _exitStatus;
}
- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    [self stop];
    [NSApp stop:nil];
}
- (void)tick:(NSTimer *)timer {
    (void)timer;
    if (_stopped) {
        return;
    }
    @autoreleasepool {
        try {
            {
                std::scoped_lock lock{_renderer->metrics->mutex};
                if (!_renderer->metrics->error.empty()) {
                    throw std::runtime_error{_renderer->metrics->error};
                }
            }
            if (_options.frames && _submitted >= _options.frames + _options.warmup) {
                [self stop];
                [NSApp stop:nil];
                return;
            }
            if (!self.window.visible || self.window.miniaturized ||
                !(self.window.occlusionState & NSWindowOcclusionStateVisible)) {
                _lastTick = Clock::now();
                return;
            }
            if (_renderer->metrics->in_flight.load() >= 2) {
                return;
            }
            const auto now = Clock::now();
            const auto seconds = std::min(0.1, milliseconds(now - _lastTick) / 1000.0);
            _lastTick = now;
            _renderer->advance(seconds);
            const auto bounds = self.bounds;
            const auto backing = [self convertRectToBacking:bounds];
            if (backing.size.width < 1 || backing.size.height < 1) {
                return;
            }
            require(_swapchain.resize(static_cast<std::uint32_t>(backing.size.width),
                                      static_cast<std::uint32_t>(backing.size.height)));
            const auto width = static_cast<std::uint32_t>(
                std::clamp(backing.size.width * _renderer->resolution_scale, 16.0, 4096.0));
            const auto height = static_cast<std::uint32_t>(
                std::clamp(backing.size.height * _renderer->resolution_scale, 16.0, 4096.0));
            _renderer->resize(width, height);
            if (!_renderer->draw(&_swapchain, _options.frames && _submitted >= _options.warmup)) {
                return;
            }
            ++_submitted;
            if (milliseconds(now - _lastStats) >= 500) {
                double gpu = 0, wall = 0;
                std::uint64_t completed;
                {
                    std::scoped_lock lock{_renderer->metrics->mutex};
                    completed = _renderer->metrics->completed;
                    for (const auto &value : _renderer->metrics->recent) {
                        gpu += value.gpu_ms;
                        wall += value.wall_ms;
                    }
                    if (!_renderer->metrics->recent.empty()) {
                        gpu /= _renderer->metrics->recent.size();
                        wall /= _renderer->metrics->recent.size();
                    }
                }
                const auto fps = (completed - _lastCompleted) * 1000.0 / milliseconds(now - _lastStats);
                _lastCompleted = completed;
                _lastStats = now;
                NSString *mode = _swapchain.options().vsync ? @"VSync ON" : @"UNCAPPED";
                self.window.title = [NSString
                    stringWithFormat:@"Runes Mandelbrot — %.1f FPS | %@ | GPU %.2f ms", fps, mode, gpu];
                _hud.stringValue = [NSString
                    stringWithFormat:
                        @"  RUNES / MANDELBROT     %.1f completed FPS     GPU %.2f ms     wall %.2f ms\n"
                         "  %u × %u px    %u iterations    %.0f%% resolution    %.1f× zoom    %@\n"
                         "  Drag: pan   Scroll: zoom   + / −: iterations   [ / ]: resolution   V: VSync\n"
                         "  Space: pause / resume tour   R: restart   Esc: close     FP32 · %@ · no CPU "
                         "readback",
                        fps, gpu, wall, width, height, _renderer->iterations,
                        _renderer->resolution_scale * 100, 3.5 / _renderer->span,
                        _renderer->animate ? @"ANIMATING" : @"PAUSED / EXPLORE", mode];
            }
        } catch (const std::exception &error) {
            _exitStatus = 1;
            std::cerr << "Fractal window: " << error.what() << '\n';
            [self stop];
            _hud.stringValue = [NSString stringWithUTF8String:error.what()];
            self.window.title = @"Runes fractal — rendering error";
            if (_options.frames) {
                [NSApp stop:nil];
            }
        }
    }
}
- (void)mouseDown:(NSEvent *)event {
    _lastMouse = [self convertPoint:event.locationInWindow fromView:nil];
    _renderer->animate = false;
}
- (void)mouseDragged:(NSEvent *)event {
    const auto point = [self convertPoint:event.locationInWindow fromView:nil];
    const auto scale = _renderer->span / std::max(1.0, self.bounds.size.width);
    _renderer->center_x -= (point.x - _lastMouse.x) * scale;
    _renderer->center_y -= (point.y - _lastMouse.y) * scale;
    _lastMouse = point;
}
- (void)scrollWheel:(NSEvent *)event {
    const auto point = [self convertPoint:event.locationInWindow fromView:nil];
    const auto bounds = self.bounds;
    const auto oldSpan = _renderer->span;
    const auto delta = std::clamp(event.scrollingDeltaY, -80.0, 80.0);
    const auto newSpan = std::clamp(oldSpan * std::exp(-delta * .035), .001, 8.0);
    _renderer->center_x += (point.x - bounds.size.width * .5) / bounds.size.width * (oldSpan - newSpan);
    _renderer->center_y += (point.y - bounds.size.height * .5) / bounds.size.width * (oldSpan - newSpan);
    _renderer->span = newSpan;
    _renderer->animate = false;
}
- (void)keyDown:(NSEvent *)event {
    const auto key = event.charactersIgnoringModifiers.lowercaseString;
    if ([key isEqualToString:@"r"]) {
        _renderer->reset();
    } else if ([key isEqualToString:@"v"]) {
        auto changed = _swapchain.set_vsync(!_swapchain.options().vsync);
        if (!changed) {
            std::cerr << changed.error().describe() << '\n';
            return;
        }
        std::scoped_lock lock{_renderer->metrics->mutex};
        _renderer->metrics->recent.clear();
        _lastCompleted = _renderer->metrics->completed;
        _lastStats = Clock::now();
    } else if ([key isEqualToString:@" "]) {
        _renderer->animate = !_renderer->animate;
    } else if ([key isEqualToString:@"+"] || [key isEqualToString:@"="]) {
        _renderer->iterations = std::min(4096u, _renderer->iterations * 2);
    } else if ([key isEqualToString:@"-"]) {
        _renderer->iterations = std::max(1u, _renderer->iterations / 2);
    } else if ([key isEqualToString:@"["]) {
        _renderer->resolution_scale = std::max(.25f, _renderer->resolution_scale - .25f);
    } else if ([key isEqualToString:@"]"]) {
        _renderer->resolution_scale = std::min(1.0f, _renderer->resolution_scale + .25f);
    } else if (event.keyCode == 53) {
        [self.window performClose:nil];
    } else {
        [super keyDown:event];
    }
}
@end

int runes::examples::fractal::run_window(std::unique_ptr<Renderer> renderer, Options options) {
    @autoreleasepool {
        std::cout << renderer->device.name() << "; fractal compiled in " << renderer->compile_ms
                  << " ms. Window: " << (options.vsync ? "VSync ON" : "UNCAPPED (VSync OFF)")
                  << "; GPU timestamps include compute + presentation pass.\n"
                  << std::flush;
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        auto menu = [[NSMenu alloc] init];
        auto appItem = [[NSMenuItem alloc] init];
        [menu addItem:appItem];
        auto appMenu = [[NSMenu alloc] init];
        [appMenu addItemWithTitle:@"Quit Runes Fractal" action:@selector(terminate:) keyEquivalent:@"q"];
        appItem.submenu = appMenu;
        NSApp.mainMenu = menu;
        const NSRect frame = NSMakeRect(0, 0, options.width, options.height);
        // NSApplication's window list does not own this local window. Keep it alive
        // across -run even when ARC sees no more uses before entering the event loop.
        __attribute__((objc_precise_lifetime)) NSWindow *window =
            [[NSWindow alloc] initWithContentRect:frame
                                        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                  NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                          backing:NSBackingStoreBuffered
                                            defer:NO];
        window.releasedWhenClosed = NO;
        window.title = @"Runes Mandelbrot — warming up";
        window.minSize = NSMakeSize(640, 400);
        auto view = [[FractalView alloc] initWithFrame:frame renderer:std::move(renderer) options:options];
        window.contentView = view;
        window.delegate = view;
        [window makeFirstResponder:view];
        [window center];
        [window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];
        [view stop];
        return [view exitStatus];
    }
}
