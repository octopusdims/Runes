# nebula

96-line volumetric renderer with procedural gas emission and RGB residual ratio tracking.

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan`

```sh
./runes-nebula --width 1280 --height 720 --spp 2048 --out nebula.ppm
./runes-nebula --backend metal --width 640 --height 360 --spp 256 --out nebula.ppm
./runes-nebula --backend vulkan --width 640 --height 360 --spp 256 --out nebula.ppm
./runes-nebula --backend cpu --width 320 --height 180 --spp 64 --out nebula.ppm
./runes-nebula --backend interpreter --width 32 --height 18 --spp 8 --out nebula.ppm
```
