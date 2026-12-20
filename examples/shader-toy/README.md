# shader-toy

Real-time animated domain-warped compute shader presented via `Runes::GUI` (`runes::Window` + `Swapchain`) with zero platform-specific window code.

**Backends:** `metal` (macOS Cocoa), `vulkan` (Win32 / X11 / Wayland), `cpu` (Windows / Linux software presentation)

```sh
./runes-shader-toy --frames 120
./runes-shader-toy --backend metal --frames 120
./runes-shader-toy --backend vulkan --frames 120
./runes-shader-toy --backend cpu --frames 120
```
