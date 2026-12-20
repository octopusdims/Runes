# Architecture and IR

[Manual index](README.md) · [Backends](backends.md)

Runes splits kernel recording, target-independent IR preparation, and backend execution into small, layered CMake components. Core, AST, IR, and offline code generators never depend on a GPU SDK or window system.

## Module layers

```mermaid
graph TD
    IR --> Core
    AST --> Core
    DSL --> AST
    ASTToIR --> AST
    ASTToIR --> IR
    Compiler --> ASTToIR
    Compiler --> IR
    Runtime --> Compiler
    Runtime --> DSL
    Runtime --> Threads
    CodegenMSL --> IR
    CodegenSPIRV --> IR
    CodegenSPIRV --> SPIRVTools[SPIRV-Tools]
    Graphics --> Runtime
    CodegenMSLGraphics --> Compiler
    CodegenMSLGraphics --> CodegenMSL
    Interpreter --> Runtime
    CPU --> Runtime
    Metal --> Runtime
    Metal --> CodegenMSL
    Metal -. Graphics .-> CodegenMSLGraphics
    Vulkan --> Runtime
    Vulkan --> CodegenSPIRV
    Vulkan -. Graphics .-> Graphics
```

| Layer | Owns | Location |
| --- | --- | --- |
| `Core` | Host types, canonical layouts, host math, error types, opaque resource lease | `include/runes/core.hpp`, `src/core` |
| `AST` | Independent source functions, calls, returns, Tile graphs, source validation | `include/runes/ast`, `src/ast` |
| `DSL` | Thread-local `Recorder`, `Value`/`Var`, control flow, resource lease sidecars | `include/runes/dsl`, `src/dsl` |
| `IR` | Executable `ir::Function`, validation, optimization passes, `stable_hash`, dump | `include/runes/ir.hpp`, `src/ir` |
| `ASTToIR` | Entry description, symbolic layout, call lowering/inlining | `include/runes/ir/translators`, `src/ir/translators` |
| `Compiler` | Resource-free `PreparedEntry` and raster stage linking | `include/runes/compiler.hpp`, `src/compiler` |
| `Runtime` | Devices, handles, compilation, `CommandEncoder`, streams, events, swapchains | `include/runes/runtime`, `src/runtime` |
| `Codegen*` | Offline MSL (compute/graphics) and SPIR-V generation + reflection | `include/runes/codegen`, `src/codegen` |
| `Backends` | Interpreter, LLVM CPU, Metal, Vulkan implementations + optional extensions | `src/backends/<backend>` |
| Optional | `Graphics`, `RayTracing`, `GUI`, `Debug`, `Autodiff`, `Algorithms`, `Interop` | Matching `src/<module>` |

Namespaces follow ownership (`runes`, `runes::ast`, `runes::dsl`, `runes::ir`, `runes::codegen`, `runes::rhi`, `runes::graphics`, `runes::raytracing`, `runes::ad`, `runes::algorithms`), with internal helpers under each namespace's `detail`.

## Recording and compilation pipeline

```text
Host C++ lambda
  └─> DSL Recorder ──> const ast::Function + resource lease sidecar
        └─> Runtime capture collection (deduplicated handles + merged access)
              └─> Device::compile (immutable facts + CallPolicy)
                    └─> ir::lower_entry ──> executable ir::Function (+ retained module)
                          └─> ir::prepare_function (shared validation & optimization)
                                ├─> Interpreter  (direct IR evaluation)
                                ├─> LLVM CPU     (LLVM IR -> O3 -> ORC JIT)
                                ├─> Metal        (MSL -> runtime MTLLibrary)
                                └─> Vulkan       (SPIR-V -> VkPipeline)
```

1. **Recording (`DSL` → `AST`):** constructing a `Kernel*D`, `Callable`, or raster shader pushes a thread-local `RecorderScope`, runs the C++ lambda once, validates the AST, and freezes it as an immutable `ast::Function` paired with an independent resource lease sidecar. Resource addresses never enter the AST or program hash.
2. **Lowering (`ASTToIR`):** `ir::lower_entry` expands Tile operations, lowers `RUNES_STRUCT` aggregates, resolves `Callable` calls according to `CallPolicy` (either inlining into the caller or emitting `ir::StatementKind::call` into `module.functions` for retained helpers), and produces a validated `ir::Function`.
3. **Preparation (`IR`):** `ir::prepare_function` runs shared optimization passes (unless `CompileOptions::optimize_ir = false`) and re-validates the IR.
4. **Backend compilation (`Runtime` → `Backends`):** each backend lowers prepared IR into native code, caches it by structural hash + options (never by concrete resource pointers), and returns a typed pipeline that holds captured bindings separately from cached code.

## AST and IR structure

- **Source AST (`include/runes/ast/function.hpp`):** indexed expression nodes, structured blocks, formal value/reference/resource parameters, direct `Call`/`Return` statements, symbolic `CaptureSlot`s, and symbolic Tile operations (`tile::Builder`). AST has no executable IR or Runtime dependency.
- **Executable IR (`include/runes/ir.hpp`):** compute, vertex, and fragment entries share `ir::Function` (`EntryKind`, dimensions, logical `Parameter`s, `Node`s, structured `Block`s/`Statement`s, private and shared `SharedAllocation`s, and optional retained helper `module.functions`). Mutable locals are explicit (not SSA); immutable local definitions carry an explicit immutable marker validated by `ir::validate`.
- **Retained compute functions:** when `CallPolicy::Preserve` keeps a helper, each distinct `(callee, resource slot mapping, reference-alias pattern)` emits one definition in `module.functions` with explicit value inputs, unique `inout` locals, and result locals.

## Validation

Both `ast::validate` and `ir::validate` run automatically at recording and compilation boundaries:

- **Structural & type checks:** rejects out-of-range node/block IDs, operand type mismatches, expression/block cycles, recursive call graphs, matrix division, out-of-scope local/loop-induction uses, duplicate declarations, and missing return paths in non-void Callables.
- **Uniformity checks:** for `threadgroup_barrier()` and `subgroup_sum()`, proves that enclosing branches, loops, and loop exits are workgroup-uniform (tracking mutable locals across assignments, branch joins, and loop backedges) and rejects kernels that combine barriers/collectives with early kernel `return_()`.
- **Runtime checks:** device ownership, 32-bit address limits, group/shared-memory limits, full-group dispatch requirements for nested barriers/subgroups, and transfer bounds are checked at encode/submit time.

## Shared IR preparation

`ir::prepare_function` (`include/runes/ir/passes/pipeline.hpp`) runs across all four backends when `optimize_ir = true`:

1. Initial `constant-cfg-dce` pass removes obvious dead code and constant branches.
2. Up to **4 fixed-point iterations** of:
   - `structured-dataflow`: value/snapshot propagation, bounded integer-domain narrowing (up to 64 alternatives/lane), finite float-range tracking, immutable table column refinement, dominated read reuse within a conservative memory epoch, small static loop expansion (≤8 iterations), scalar replacement of statically indexed private arrays, and guarded specialization.
   - `constant-cfg-dce`: exact constant folding, unreachable-branch pruning, dead-value elimination, and node/block compaction.
3. Optional opt-in passes (default `false` in `CompileOptions`): `eliminate_dead_private_writes` (`private-store-dce`) and `reuse_region_expressions` (`region-expression-reuse`).

### Strict floating-point and budget rules

- **No silent fast-math:** the optimizer never reassociates float math or evaluates transcendentals on the host. Constant arithmetic folds only when the finite FP32 result is exact; `exp(±0)` can fold to `1.f` only when the input is proven zero (not `0 * possibly_inf`).
- **Subnormal safety:** subnormal constants or intervals that could underflow into subnormals stay runtime expressions so native compilers cannot fold past device denormal behavior.
- **Anchored effects:** reads, atomics, ray queries, barriers, and subgroup collectives keep their recorded execution point and bounds behavior.
- **Bounded growth:** default budgets cap immutable facts at **64 KiB**, specializations at **4 bodies/region**, and code growth at **+50% / 32,768 nodes / 32,768 statements** (plus a 1M-unit analysis ledger). Exceeding any budget cleanly keeps the generic path.
- **Diagnostics:** pass `CompileOptions::diagnostics` to inspect per-pass timings, elimination/reuse counts, fallback reasons, `record_region` timings, and Vulkan/CPU backend compilation substages.

## Data layout

Host types live in `include/runes/math/types.hpp`:

| Type | Size | Alignment | Notes |
| --- | ---: | ---: | --- |
| `int32_t`, `uint32_t`, `float` | 4 B | 4 B | — |
| `float2`, `int2`, `uint2` | 8 B | 8 B | — |
| `float3`, `int3`, `uint3` | 16 B | 16 B | Padded to 4 lanes—not interchangeable with a packed `float[3]` |
| `float4`, `int4`, `uint4` | 16 B | 16 B | — |
| `float2x2` / `float3x3` / `float4x4` | 16 / 48 / 64 B | 16 B | Column-major (`float3x3` columns padded to 16 B) |
| `RUNES_STRUCT` `bool` fields | 4 B | 4 B | Packed as 32-bit `0` or `1` in canonical device storage |

Uploads and downloads for `RUNES_STRUCT` buffers/uniforms convert registered fields between host objects and canonical `data_layout<T>()` automatically, zeroing all padding bytes.

## Structural hashing

`ir::stable_hash(function)` computes a 64-bit FNV-1a hash over explicit semantic fields (entry kind, dimensions, block size, parameter descriptors, allocations, nodes, blocks, statements, and constant bit patterns). It ignores source locations, parameter/allocation names, object padding, and concrete captured handle pointers.

### Compute program lifetime

The runtime keeps up to eight recent preparations per device. A match requires the same live DSL recording, the same binding table and equal compile options. The diagnostic sink is per call. Lookup keys hold weak references to the recording and table. Raw IR still goes through preparation on every request.

A dispatch always binds the current resources. The device may keep a native program after its last pipeline is released. Storing a pipeline itself here would create an ownership cycle through its device.

- Vulkan hashes the program independently of threadgroup size and specializes the module for each workgroup shape. The eight most recent native variants retain their modules and layouts. A new shape can share a live module.
- Metal keeps eight recent compiled artifacts, including their binding layouts. Forced argument buffers have a separate key. Resource alias variants stay on the individual pipeline.
- LLVM CPU keeps up to four JIT programs when disk caching is disabled. Reuse requires the same preparation and equal frozen buffer snapshots. With a cache directory configured, compilation uses the existing object cache keyed by semantic IR, target features, LLVM version, options and specialization data.
- The interpreter retains the layout, barrier segments and diagnostic text for eight recent functions. Expression results live only for one evaluation in one lane. Only shared subexpressions need memoization.

## MSL lowering

`codegen::compile_msl(function)` (`Runes::CodegenMSL`) and `codegen::compile_graphics_msl(...)` (`Runes::CodegenMSLGraphics`) lower prepared IR to MSL source plus explicit `BindingLayout` reflection without needing a Metal device:

- **Direct vs argument-buffer bindings:** compute kernels with ≤29 buffers, ≤31 textures, and ≤16 samplers use direct `[[buffer/texture/sampler(N)]]` slots (plus one metadata slot). Larger signatures, texture tables, or aliased writable buffer bindings switch to a `RunesArguments` Tier 2 argument buffer (`[[buffer(0)]]`, metadata at `[[buffer(1)]]`).
- **DAG expression sharing:** shared subexpressions within one statement emit typed temporaries so cost stays linear in the IR graph.
- **Compiler workarounds:** ordinary numeric locals are declared at function entry (avoiding Metal loop-exit miscompilations), private-array zero-fill loops disable auto-unrolling, dynamic scalar float private-array loads use a `volatile` temporary to preserve exact bits, and eligible top-level loops in private-array buffer kernels can be outlined as `noinline` device functions.
