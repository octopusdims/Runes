# hello-world

Minimal single-source 1D compute kernel adding two buffers across **Interpreter**, **LLVM CPU**, **Metal**, and **Vulkan**.

```sh
# Uses the default compiled backend for this platform, or pick one explicitly:
./runes-hello-world --dump
./runes-hello-world --backend interpreter --dump
./runes-hello-world --backend cpu
./runes-hello-world --backend metal --dump
./runes-hello-world --backend vulkan --dump
```
