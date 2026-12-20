# smallpt

99-line Runes port of Kevin Beason's smallpt path tracer with mirror/glass caustics, Russian roulette, and progressive film.

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan`

```sh
./runes-smallpt --width 1920 --height 1440 --spp 98304 --out smallpt.ppm
./runes-smallpt --backend metal --width 640 --height 480 --spp 256 --out smallpt.ppm
./runes-smallpt --backend vulkan --width 640 --height 480 --spp 256 --out smallpt.ppm
./runes-smallpt --backend cpu --width 320 --height 240 --spp 64 --out smallpt.ppm
./runes-smallpt --backend interpreter --width 32 --height 24 --spp 8 --out smallpt.ppm
```
