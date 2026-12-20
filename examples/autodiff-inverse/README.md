# autodiff-inverse

Reverse-mode `ad::grad` through a 3-bounce Monte Carlo Cornell box path tracer (`scene.hpp`), recovering wall albedos, sphere color, and ceiling emission.

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan`

```sh
./runes-autodiff-inverse --steps 96 --out inverse.ppm
./runes-autodiff-inverse --backend metal --steps 96 --out inverse.ppm
./runes-autodiff-inverse --backend vulkan --steps 96 --out inverse.ppm
./runes-autodiff-inverse --backend cpu --steps 48 --out inverse.ppm
./runes-autodiff-inverse --backend interpreter --grid 8 --steps 12
```
