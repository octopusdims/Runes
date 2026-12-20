# ray-tracing

Shared fluted bronze trefoil, studio camera, and slate floor (`scene.hpp`) rendered by two pipelines:

- `ray_queries.cpp` (`runes-ray-queries`): `trace_closest` and `occluded` ray queries for glossy floor/self reflections, soft shadows, and AO.
- `raster.cpp` (`runes-raster-knot`): depth-tested vertex/fragment rasterization of the exact same mesh and lighting.

**Backends:**
- `runes-ray-queries`: `metal` (macOS 12+), `vulkan` (Vulkan RT query), `cpu` (LLVM CPU + Embree 4.4+)
- `runes-raster-knot`: `metal`, `vulkan` (`Runes::Graphics`)

```sh
# Uses the default GPU backend for this platform, or pick one explicitly:
./runes-ray-queries --out query.ppm
./runes-ray-queries --backend metal --out query.ppm
./runes-ray-queries --backend vulkan --out query.ppm
./runes-ray-queries --backend cpu --out query.ppm

./runes-raster-knot --out raster-knot.ppm
./runes-raster-knot --backend metal --out raster-knot.ppm
./runes-raster-knot --backend vulkan --out raster-knot.ppm
```
