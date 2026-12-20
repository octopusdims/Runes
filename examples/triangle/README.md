# triangle

Smooth-shaded RGB triangle using `Runes::Graphics` structured vertex/fragment shaders and `DepthTarget`.

**Backends:** `metal`, `vulkan` (`Runes::Graphics` requires a native GPU backend)

```sh
./runes-triangle --out triangle.ppm
./runes-triangle --backend metal --out triangle.ppm
./runes-triangle --backend vulkan --out triangle.ppm
```
