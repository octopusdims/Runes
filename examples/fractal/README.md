# fractal

Mandelbrot examples:

- `main.cpp` (`runes-fractal`): headless benchmark across all compute backends, or interactive Cocoa (Metal) / GLFW (Vulkan) window when `RUNES_BUILD_WINDOW_EXAMPLE=ON`.
- `seahorse.cpp` (`runes-seahorse`): smooth escape-time deep zoom loop using device `while_`.

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan` (interactive window: `metal`, `vulkan`)

```sh
./runes-fractal --benchmark --backend metal
./runes-fractal --benchmark --backend vulkan
./runes-fractal --benchmark --backend cpu
./runes-fractal --benchmark --backend interpreter --width 64 --height 48 --frames 2

./runes-seahorse --view spiral --out spiral.ppm
./runes-seahorse --backend metal --view spiral --out spiral.ppm
./runes-seahorse --backend vulkan --view spiral --out spiral.ppm
./runes-seahorse --backend cpu --view spiral --out spiral.ppm
```
