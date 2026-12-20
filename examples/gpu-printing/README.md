# gpu-printing

Self-contained `Runes::Debug` example demonstrating `debug_print`, single-lane interpreter trace, `record_region`, and compilation artifact export (AST, IR, plus offline MSL and SPIR-V whenever `Runes::CodegenMSL` / `Runes::CodegenSPIRV` are enabled).

**Backends:** runs on `interpreter` for deterministic single-lane tracing; `DebugPrintBuffer` (`debug_print`) itself works across Interpreter, LLVM CPU, Metal, and Vulkan.

```sh
./runes-gpu-printing debug-output
```
