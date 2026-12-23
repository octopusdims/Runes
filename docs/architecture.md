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

`ir::prepare_function` (`include/runes/ir/passes/pipeline.hpp`) first reports `aggregate-lowering` on all four backends. This mandatory step measures the flat-input check even when no rewriting is needed. It also runs when `optimize_ir = false`, with the optional pipeline disabled. A prepared IR cache hit skips both stages and has an empty pass list.

With `optimize_ir = true`, optimization time includes aggregate lowering and the following passes.

1. `initial-constant-cfg-dce` removes obvious dead code and constant branches.
2. Up to **4 fixed-point iterations** of:
   - `forward-call-fields` on modules with retained helpers. When a record update passes a field through unchanged, caller-side copies can replace both the input and output parameter. The pass requires fresh result slots, no references, a single unconditional copy, and a constant or immutable input at every call site. A field used by another computation stays in the signature.
   - `structured-dataflow`: value/snapshot propagation, bounded integer-domain narrowing (up to 64 alternatives/lane), finite float-range tracking, immutable table column refinement, dominated read reuse within a conservative memory epoch, small static loop expansion (≤8 iterations), scalar replacement of statically indexed private arrays, and guarded specialization.
   - `constant-cfg-dce`: exact constant folding, unreachable-branch pruning, dead-value elimination, and node/block compaction.
3. Optional opt-in passes (default `false` in `CompileOptions`): `eliminate_dead_private_writes` (`private-store-dce`) and `reuse_region_expressions` (`region-expression-reuse`).

### Strict floating-point and budget rules

- **No silent fast-math:** the optimizer never reassociates float math or evaluates transcendentals on the host. Constant arithmetic folds only when the finite FP32 result is exact; `exp(±0)` can fold to `1.f` only when the input is proven zero (not `0 * possibly_inf`).
- **Subnormal safety:** subnormal constants or intervals that could underflow into subnormals stay runtime expressions so native compilers cannot fold past device denormal behavior.
- **Anchored effects:** reads, atomics, ray queries, barriers, and subgroup collectives keep their recorded execution point and bounds behavior.
- **Bounded growth:** default budgets cap immutable facts at **64 KiB**, specializations at **4 bodies/region**, and code growth at **+50% / 32,768 nodes / 32,768 statements** (plus a 1M-unit analysis ledger). Exceeding any budget cleanly keeps the generic path.
- **Diagnostics**. Each entry in `CompilationDiagnostics::preparation.optimization_passes` reports elapsed milliseconds, signed `node_delta` and `statement_delta`, and the work done in that pass. Growth counters measure added work before cleanup. Negative deltas show net shrinkage. `forwarded_call_fields` counts removed input/output pairs per definition. An exit reason of `reused` means the last cleanup already converged on unchanged IR, so this iteration skipped its scan.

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

Typed kernels and dynamic kernels share a preparation cache. Typed calls resolve their captures directly. Constructing an inspectable kernel is optional.

Only a graph published by the recorder can use identity-based reuse. Copying an AST into mutable storage loses the certificate. A published root with an externally owned callee also goes through validation and lowering again. Raw IR is prepared on each request.

The device keeps eight recent preparations. The key includes the published AST, compile options, live resources and the mapping from source slots to deduplicated parameters. For example, the capture lists **A B A** and **A B B** have identical resources but read different buffers in the third slot. The cache holds weak references to the AST and resources. Each caller supplies its own diagnostic sink.

Concurrent requests for the same key share one build. Different keys can build in parallel. Failed builds wake the waiters and leave the key available for retry. Only completed entries count against the LRU capacity.

A dispatch always binds the current resources. Live GPU pipeline wrappers hold their device and are tracked weakly. A device can therefore retain a detached native program after the wrapper is released without creating an ownership cycle.

- Vulkan keeps separate caches for eight shader modules and eight workgroup variants. A new workgroup shape can specialize a retained module after the old wrapper is released.
- Metal keeps eight recent native programs with their argument layouts. Forced argument buffers have a separate key. Resource alias variants stay on the individual pipeline. On a memory miss Metal can load the matching compute pipeline from a binary archive after building the MSL library.
- LLVM CPU keeps four JIT programs even when disk caching is enabled. Reuse requires the same preparation and byte-for-byte equal frozen buffer snapshots. A memory miss can consult the disk object cache keyed by semantic IR, target features, LLVM version, options and specialization data.
- The interpreter retains lane layouts, execution segments and diagnostic text for eight recent preparations. The same raw IR object may describe different programs across calls. Each fresh preparation gets its own execution plan.

## MSL lowering

`codegen::compile_msl(function)` (`Runes::CodegenMSL`) and `codegen::compile_graphics_msl(...)` (`Runes::CodegenMSLGraphics`) lower prepared IR to MSL source plus explicit `BindingLayout` reflection without needing a Metal device:

- **Direct vs argument-buffer bindings:** compute kernels with ≤29 buffers, ≤31 textures, and ≤16 samplers use direct `[[buffer/texture/sampler(N)]]` slots (plus one metadata slot). Larger signatures, texture tables, or aliased writable buffer bindings switch to a `RunesArguments` Tier 2 argument buffer (`[[buffer(0)]]`, metadata at `[[buffer(1)]]`).
- **DAG expression sharing:** shared subexpressions within one statement emit typed temporaries so cost stays linear in the IR graph.
- **Compiler workarounds:** ordinary numeric locals are declared at function entry (avoiding Metal loop-exit miscompilations), private-array zero-fill loops disable auto-unrolling, dynamic scalar float private-array loads use a `volatile` temporary to preserve exact bits, and eligible top-level loops in private-array buffer kernels can be outlined as `noinline` device functions.
