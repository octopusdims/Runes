# shader-dispatch

Polymorphic GPU shading via `RUNES_STRUCT`, `RUNES_BINDING_GROUP`, and tag-based `DispatchTable` (`Matte`, `Metal`, and `Ceramic` spheres over a lit floor).

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan`

```sh
./runes-shader-dispatch --out materials.ppm
./runes-shader-dispatch --backend metal --out materials.ppm
./runes-shader-dispatch --backend vulkan --out materials.ppm
./runes-shader-dispatch --backend cpu --out materials.ppm
./runes-shader-dispatch --backend interpreter --width 64 --height 40
```
