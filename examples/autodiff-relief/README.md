# autodiff-relief

Analytic surface normals computed by differentiating a procedural height field with reverse-mode `ad::grad`.

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan`

```sh
./runes-autodiff-relief --view relief --out relief.ppm
./runes-autodiff-relief --backend metal --view relief --out relief.ppm
./runes-autodiff-relief --backend vulkan --view relief --out relief.ppm
./runes-autodiff-relief --backend cpu --view relief --out relief.ppm
./runes-autodiff-relief --backend interpreter --width 64 --height 40 --out relief.ppm
```
