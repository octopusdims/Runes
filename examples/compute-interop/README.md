# compute-interop

Single-submission compute → raster → compute pipeline sharing GPU textures and a `Callable` with no host round-trips.

**Backends:** `metal`, `vulkan` (`Runes::Graphics` requires a native GPU backend)

```sh
./runes-compute-interop --out interop.ppm
./runes-compute-interop --backend metal --out interop.ppm
./runes-compute-interop --backend vulkan --out interop.ppm
```
