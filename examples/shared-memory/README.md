# shared-memory

64-lane `ThreadgroupArray` parallel tree reduction with `threadgroup_barrier()` and a workgroup-staged atomic histogram.

**Backends:** `interpreter`, `cpu`, `metal`, `vulkan`

```sh
./runes-shared-memory
./runes-shared-memory --backend interpreter
./runes-shared-memory --backend cpu
./runes-shared-memory --backend metal
./runes-shared-memory --backend vulkan
```
