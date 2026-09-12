# Architecture and IR

[Manual index](README.md) · [Backend contracts](backends.md)

## Module boundaries

Runes separates semantic recording from resource execution and target lowering.
Each layer corresponds to a [CMake component](build.md#components).

| Layer | Responsibility | Source locations |
| --- | --- | --- |
| Core / DSL | Types, recording, structured IR, diagnostics, validation, hash | `include/runes/dsl`, `include/runes/ir.hpp`, `src/dsl/builder.cpp`, `src/ir.cpp`, `src/ir/validation.cpp` |
| Runtime | Device identity, resource ownership, command validation, dependencies, streams, completion, presentation | `include/runes/runtime`, `src/runtime` |
| CodegenMSL | Shared MSL expressions, compute lowering and physical binding reflection | `include/runes/codegen`, `src/codegen/msl.cpp`, `src/codegen/msl_expression.*` |
| CodegenSPIRV | Native compute/vertex/fragment SPIR-V, validation and reflection | `src/codegen/spirv.cpp` |
| Interpreter | Host storage and deterministic compute execution | `src/backends/interpreter.cpp` |
| Metal | Native allocation, compile, encoding, queue/synchronization, swapchains | `src/backends/metal` |
| Vulkan | Native allocation, specialization, Synchronization2, timelines and swapchains | `src/backends/vulkan` |
| GraphicsCore | Raster contracts, stage code generation, draw recording and extension discovery | `include/runes/graphics`, `src/graphics/raster.cpp` |
| Graphics | Default native device selection and compatibility facade | `src/graphics/device.cpp` |

Core has no dependency on Runtime, Metal or Graphics. Runtime depends on Core
and Threads and expresses backend interfaces without native graphics types.
Metal depends on Runtime and MSL lowering, independently of Interpreter.
Vulkan depends on Runtime and SPIR-V lowering, independently of Interpreter.
GraphicsCore depends on Runtime and MSL lowering, with no native backend dependency.
When graphics is enabled, each native backend implements its raster extension in
its own source directory and links GraphicsCore. Graphics adds default-device
selection and links the enabled native backends. Existing Graphics consumers keep
the same API; custom backends and offline tools can link GraphicsCore directly.
Presentation is implemented under Runtime/backend contracts and can operate
with Graphics disabled.

```mermaid
graph TD
    Graphics --> GraphicsCore
    Graphics --> Metal
    Graphics --> Vulkan
    Metal --> GraphicsCore
    Vulkan --> GraphicsCore
    GraphicsCore --> Runtime
    GraphicsCore --> CodegenMSL
    Metal --> Runtime
    Metal --> CodegenMSL
    Vulkan --> Runtime
    Vulkan --> CodegenSPIRV
    Interpreter --> Runtime
    Runtime --> Core
    CodegenMSL --> Core
    CodegenSPIRV --> Core
```

The native-backend edges to GraphicsCore exist only with graphics enabled.
Named device extensions expose optional capabilities through the runtime interfaces.
Runes uses explicit CMake linking and a shared structured IR.

## Recording and execution flow

```text
Host C++ definition
        |
        v
FunctionBuilder -> typed nodes + structured statements -> ir::Function
                                            +-----------+------------+
                                            |           |            |
                                       Interpreter     MSL         SPIR-V
                                            |           |            |
                                       CPU pipeline   Metal        Vulkan
                                            +-----------+------------+
Resources + typed pipeline bindings -> CommandEncoder -> CommandList
                                                        |
                                ownership/capability validation + dependencies
                                                        |
                                              backend Stream::enqueue
                                                        |
                                         work + transfers + extensions
                                                        |
                                      readback publication -> Completion
```

The active `FunctionBuilder` is thread-local. `BuilderScope` establishes and
restores it while synchronous kernel/shader construction runs. Resource
parameters are recorded in deterministic left-to-right order. An `Expr` records
a typed node reference; a `Var` has explicit declaration/assignment statements.
C++ callable invocation expands into that same function. There is no separate
device call ABI for `Callable` or storage ABI for DSL `Struct`.

A typed pipeline owns its compiled representation and shared const function.
Binding gathers resource handles in logical parameter order. The encoder owns
recorded commands and transfer snapshots. The common submission path derives
resource usage, checks ownership/capabilities, builds dependencies and delegates
the resulting list to a stream implementation.

## IR structure

The IR is defined in `include/runes/ir.hpp`:

| Type | Representation |
| --- | --- |
| `Type` | Scalar kind (`void`, `bool`, `i32`, `u32`, `f32`), lanes and columns |
| `Parameter` | Name, logical resource kind, element type and access; vector position is the logical index |
| `Node` | Stable node ID, kind, type, up to four operands/immediate words, operation/index metadata and source location |
| `Statement` | Effect/control kind, operands, body/else block IDs, index and source location |
| `Block` | Stable block ID and ordered statements |
| `SharedAllocation` | Element type, fixed count and name; used for both private/shared allocation lists |
| `Function` | Name, entry kind, dimensions, parameters, nodes, blocks, allocations and entry block ID |

`NodeId` and `BlockId` are 32-bit indices with explicit invalid sentinels.
Nodes represent constants, locals, arithmetic/conversion/construction,
builtins, stage inputs, resource accesses and atomic results. Statements
represent mutable writes, stage outputs, structured branches/loops, loop exits,
returns, barriers and effect expressions. Mutable locals are explicit; this is
not a general-purpose SSA optimization pipeline.

Compute, vertex and fragment share this representation through `EntryKind`.
Stage-specific nodes/statements are constrained by validation and the target
emitter. The IR contains logical resource meaning; it does not contain Metal
buffer/texture/sampler slot numbers or native resource handles.

## Validation and diagnostics

`ir::validate(function)` returns `expected<void, Error>`. Kernel/shader
construction invokes it, and compilation/lowering also validates its input.
Validation checks IDs and references, node/statement operand types, resource
kind/access, allocation references, structured block validity and stage rules.
The implementation lives in `src/ir/validation.cpp`, separate from dump/hash/type
utilities. It rejects cycles in both block traversal and expression operands,
illegal loop exits, duplicate local/effect declarations, and use before declaration
or outside lexical scope. Loop induction values belong to their loop; branch-local
variables and atomic results cannot escape. Unsupported operations such as matrix
division or nonzero/dynamic sample LOD are rejected before target lowering.

Barriers require compute entry and top-level placement. A function containing
a barrier cannot also contain an explicit return statement. This restricts
programs before native execution; it is not general divergence analysis.

Shared runtime validation separately checks device ownership, buffer address
limits, group capabilities, transfer shapes and extension contracts. Native
backends validate their concrete pipeline/device limits. Static IR validation
cannot prove every runtime array index safe. Interpreter execution adds
source-located bounds and numeric checks; native GPU execution has its own
failure model.

`SourceLocation` carries file, line, column and function. `Error` can also carry
an IR node ID and generated source. `ir::dump` and kernel `dump_ir` provide a
human-readable diagnostic representation. Source locations do not enter the
structural cache hash.

## Data layout

Host types are declared in `include/runes/types.hpp`. `Vec<T, N>` stores N
components and has vector alignment; 3- and 4-vectors align to four scalar
widths. For numeric 32-bit vectors, sizes/alignments are 8 bytes for two lanes
and 16 bytes for three or four. A packed three-float host struct is therefore
not interchangeable with `float3`.

`FloatMatrix<N>` stores N column vectors and is aligned to 16 bytes.
`float2x2`, `float3x3`, and `float4x4` occupy 16, 48, and 64 bytes respectively.
`extract<I>(matrix)` addresses a column. Scalar component indexing and column
stride are separate concepts: `Type::column_stride()` pads three lanes to four,
and `storage_scalar_count()` includes that padding.

Bool uniforms use the host bool/vector representation; interpreter evaluation
uses 32-bit component values internally and converts at the storage boundary.
Bool buffers are unavailable. Backends must preserve the declared host buffer
stride and uniform representation rather than copying an internal evaluation
value into host memory. Buffer allocation uses `sizeof(T)` for element stride;
backend authors must check both semantic `Type` and storage descriptors.

Compute metadata begins with a `uint3` dispatch extent followed by logical
parameter buffer lengths. On Metal the dispatch vector consumes a padded
16-byte region, and the entire parameter block is padded to a 16-byte boundary.
The encoder and generated MSL must agree on offsets, tail padding and the
metadata binding slot.

## Structural hashing

`ir::stable_hash(function)` computes a 64-bit FNV-1a hash over explicit fields,
using fixed-width little-endian encoding and length-delimited sequences. It
includes function name, entry kind/dimensions, entry block, parameter
kind/type/access, allocation types/counts, node IDs/kinds/operands/immediates and
operation metadata, and all block IDs and ordered statement fields.

It excludes source locations, object padding, formatted IR text, parameter
names and allocation names. Bit patterns of constants matter. Renaming the
function changes its hash. The hash is an implementation cache key, not a
serialized-program format, a cryptographic identity or a cross-version cache
compatibility promise.

The Metal and Vulkan compute compilers combine this hash with
`CompileOptions::fast_math` and keep weak pipeline references within each device.
Vulkan additionally caches native pipelines specialized for each workgroup size.
Graphics caches use both
stage hashes, the vertex layout and pipeline state. Expired pipelines can be
compiled again. There is no process-independent disk cache or cache sharing
between device instances. The interpreter creates a pipeline containing the
validated IR and its dump without a native code cache.

## MSL lowering

`codegen::compile_msl(function)` returns `expected<MslArtifact, Error>`.
`MslArtifact` contains `source` and `bindings`. `generate_msl(function)` is a
source-only convenience wrapper. Both require `Runes::CodegenMSL` and work
without executing a Metal device.

`BindingLayout::parameters` parallels logical IR parameters; each
`ParameterBinding` contains its resource kind and physical slot.
`metadata_buffer_slot` identifies the extra runtime parameter block.
`msl_binding_layout` assigns separate buffer, texture and sampler namespaces;
uniforms occupy buffer slots. The backend consumes the layout returned with
that exact source instead of reconstructing slot assignments independently.

Compute lowering emits typed operations, structured statements, explicit
resource parameters and metadata use. Sampled textures use an MSL sampling
access declaration. A sampled parameter cannot simultaneously be directly read
or use write/read-write access in the same entry. Constant LOD zero and the
emitter's resource-count limits are checked before native compilation.

Graphics lowering in `src/graphics/raster.cpp` emits one source with vertex and
fragment entry points and independent binding layouts for each stage. Its
internal `GraphicsMslArtifact` contains both layouts. Vertex geometry and
metadata reserve slots; the generator validates resource counts and stage
interfaces. Compute and graphics retain separate statement generators for their
stage structure, while both use
`src/codegen/msl_expression.*` for expression semantics.

Shared expression nodes are evaluated once per expression use. MSL emits typed
temporaries and sequenced comma expressions; assignments remain at the use site,
so loop conditions still run after `continue`. SPIR-V and Interpreter use the
private `src/ir/evaluation_cache.hpp` helper for the same DAG traversal contract.
Separate uses reset the cache: a deferred buffer read observes intervening writes,
and each loop iteration recomputes mutable expressions. Atomic effects retain their
explicit statement/result model. The cost of one expression use is proportional to
the reachable graph, rather than the size of its recursively expanded tree.

`runes.ir_contracts` exercises scope/cycle rejection, deferred reads, loop conditions
and graph growth. For its 12-doubling, 15-node kernel, the new emitters produce
1,462 MSL bytes and 452 SPIR-V words; the previous recursive emitters produced
53,819 bytes and 131,396 words on the same checkout. These are code-size checks,
not GPU timing measurements.

## Extending the implementation

For a new language operation, update the public recording interface, builder,
IR representation and validation, textual dump/hash coverage where fields
change, interpreter evaluation and applicable MSL/SPIR-V emitters. Preserve explicit
resource access information so runtime synchronization sees new side effects.
Add behavioral and invalid-program cases to the existing suites as appropriate.

For a new native command, define its ownership and resource usages, shared
validation, backend encoding and completion behavior. Graphics and presentation
use `ExtensionCommand` rather than inserting native types into portable public
headers. A complete backend's obligations and verification entry points are in
[backend implementation](backends.md).
