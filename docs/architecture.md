# Architecture and IR

Runtime owns host resource handles, compiled pipelines, command submission and
swapchain contracts. DSL buffer and texture parameters live with the frontend.
The optional GUI component owns native windows and platform presentation; its
sources and the Runtime and CPU sources each have a local CMake definition.
Use `Runes::GUI` and `RUNES_ENABLE_GUI` for window support. The previous Window
component and moved header paths have no compatibility forwarding entries.

[Manual index](README.md) · [Backend contracts](backends.md)

## Module boundaries

Runes separates semantic recording from resource execution and target lowering.
The main layers below correspond to CMake components. The complete exported
component list, including optional extensions, is in [the build manual](build.md#components).

| Layer | Responsibility | Source locations |
| --- | --- | --- |
| Core | Host types, layouts, math, error formatting and version | `include/runes/core.hpp`, `src/core` |
| AST | Independent source functions, calls, returns, validation and Tile graphs | `include/runes/ast`, `src/ast` |
| ASTToIR | Entry description, symbolic layout and call expansion | `include/runes/ir/translators`, `src/ir/translators` |
| IR | Executable representation, validation, optimization and hashing | `include/runes/ir.hpp`, `include/runes/ir`, `src/ir` |
| Compiler | Resource-free entry description, shared preparation and stage linking | `include/runes/compiler.hpp`, `src/compiler` |
| DSL | C++ recording, scopes and resource lease sidecars | `include/runes/dsl`, `src/dsl` |
| Runtime | Resources, compilation, diagnostics, commands, streams and completion | `include/runes/runtime`, `src/runtime` |
| CodegenMSL / CodegenSPIRV | Offline generation, validation and reflection | `include/runes/codegen`, `src/codegen` |
| Graphics | Portable raster recording, validation and extension interfaces | `include/runes/graphics`, `src/graphics` |
| CodegenMSLGraphics | Graphics MSL generation and binding reflection | `src/codegen/msl_graphics.cpp` |
| Interpreter / CPU / Metal / Vulkan | Backend resources, compilation and execution | `src/backends/<backend>` |
| RayTracing / Interop / GUI / Autodiff | Optional extension contracts and implementations | Corresponding source modules |

Each main source module owns its CMake targets and dependencies. IR keeps its
representation and validation files at the module root, with flat `translators/`
and `passes/` directories at those responsibility boundaries. Codegen and each
backend remain flat; prefixes identify specialized implementations.
Runtime RHI is a distinct interface boundary. Public template implementation
headers are flat within their owning module. Private cross-module headers
use the build-only source include root and are never installed. Interop registry
helpers live in `src/interop/registry.hpp`; only the access seam required by
public resource templates remains in `include/runes/interop/access.hpp`.

### Namespace ownership

Namespaces follow API ownership, not individual source directories. Public
interfaces and backend extension contracts live in their owning namespace;
private cross-file implementation and template helpers use that namespace's
`detail` namespace. Free functions and types used only by one translation unit
live in an anonymous namespace. Definitions of types declared in headers keep
the declaration's namespace.

| Interface | Private implementation |
| --- | --- |
| Core types, host math, typed Runtime and Window APIs in `runes` | `runes::detail` |
| AST in `runes::ast` | `runes::ast::detail` |
| DSL in `runes::dsl` | `runes::dsl::detail` |
| IR, translation and pass entry points in `runes::ir` | `runes::ir::detail` |
| Offline generators in `runes::codegen` | `runes::codegen::detail` |
| Runtime backend contracts in `runes::rhi` | Backend implementation namespaces below |
| Factories in `runes::interpreter`, `runes::cpu`, `runes::metal`, `runes::vulkan` | Each backend's `detail` namespace, including native ray-tracing and raster helpers |
| Graphics, RayTracing, Interop and AD APIs | Their owning namespace's `detail` namespace |

Tile, algorithms and precision APIs retain `runes::tile`, `runes::algorithms`
and `runes::precision`; their helpers follow the same ownership rule.

An installed header may need private template helpers; installation alone does
not make those helpers API. Conversely, an extension contract is not private
merely because applications usually use a typed wrapper. Native Interop APIs
remain in `runes::metal::interop` and `runes::vulkan::interop`, with their own
`detail` helpers. Cross-module references name their owner explicitly to avoid
confusing sibling `detail` namespaces. No old namespace aliases are provided.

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
    Metal -. Graphics enabled .-> CodegenMSLGraphics
    Vulkan --> Runtime
    Vulkan --> CodegenSPIRV
    Vulkan -. Graphics enabled .-> Graphics
```

Graphics and RayTracing extensions are attached to enabled backend targets.
Graphics has no native backend or generator dependency; callers supply an existing
compute device to `graphics::create_device(compute_device)`. Context keeps explicit
backend registration. Presentation also works with Graphics disabled.

### Private implementation boundaries

Large implementation files share private declarations within their existing
source directories and CMake components. These declarations are not installed
under `include/runes` and do not introduce additional components.

- Core owns shared type/layout/operation descriptions and the opaque resource
  lease. AST owns independent indexed nodes, statements and blocks; its builder
  records direct call and return statements without executable-IR anchors.
- `src/ir/ir.cpp` implements executable dumps and structural hashing.
  `validation_*.cpp` retain the executable checks. AST validation checks source
  scopes, signatures, recursion and uniformity independently.
- `src/ir/translators` describes entry signatures and lowers source calls.
  AST and IR share private primitive validation and aggregate utilities through
  Core; neither representation depends on the other.
- `src/ir/passes` owns aggregate lowering, constant/control-flow cleanup and
  structured dataflow. A preparation context owns the growth/work budgets and
  analysis cache across the ordered, bounded fixed-point group. Dataflow remains
  one Pass across its implementation files. Changed passes explicitly invalidate
  analyses unless they declare preservation. Codegen owns target legalization.
- IR's `OptimizationDiagnostics` reports executable validation and optimization.
  The translator's `TranslationDiagnostics` reports source validation, expansion
  and call contributions. Runtime's `PreparationDiagnostics` combines these with
  recording times; offline generators and IR need no AST or Runtime dependency.
- Runtime's `device.cpp`, `stream.cpp`, `command_encoder.cpp` and `submission.cpp`
  implement their typed interfaces. `rhi/` owns device identity, command checks,
  dependency construction, submission ordering, resource transfers and completion.
  Vulkan's private headers follow the existing device, resource, compiler,
  command encoder, submission and stream class boundaries.
- `src/codegen/spirv.cpp` keeps `compile_spirv` and the SPIRV-Tools handoff.
  `spirv_generator.hpp` declares one generator whose methods are implemented in
  `spirv_types.cpp`, `spirv_expression.cpp`, `spirv_control_flow.cpp`,
  `spirv_resources.cpp` and `spirv_module.cpp`. That instance owns all IDs,
  caches, loop state, reflection and output streams throughout compilation.
- `src/backends/cpu/compiler.cpp` owns LLVM initialization, the context/module,
  verification, optimization, object cache and JIT executable lifetime.
  `lowering.cpp` receives the IR, context, module and fast-math setting, and
  returns segment, persistent-storage and continuation metadata through the
  private `lowering.hpp` interface.
- `src/graphics/raster.cpp` owns encoder recording, resource validation and usage
  tracking. `validation.cpp` validates stage contracts; `src/codegen/msl_graphics.cpp`
  owns offline graphics MSL generation.

Test registration lives in the topic directories, and installed consumers
retain separate CMake projects under `tests/consumer`. Registrations explicitly
assign the `host`, `gpu`, or `extended` label. `cmake/RunesTests.cmake` also
applies Vulkan validation failure detection to tests, examples and benchmarks.
Host execution and IR validation run with either offline generator disabled.
Generator-specific assertions require the corresponding codegen target.

### Interpreter implementation

The interpreter remains one `Runes::Interpreter` component. Its private sources
are organized by responsibility, with no additional installed API:

| Source | Responsibility |
| --- | --- |
| `src/backends/interpreter/value.*` | Typed evaluation values, numeric operations and source-located errors |
| `src/backends/interpreter/evaluation.*`, `memory.hpp` | Expression traversal, storage access, sampling and bounds checks |
| `src/backends/interpreter/control_flow.*` | Statement effects, branches, loops and exits |
| `src/backends/interpreter/dispatch.*`, `program.hpp` | Deterministic group/lane traversal and immutable statement ranges |
| `src/backends/interpreter/context.hpp`, `workspace.hpp`, `bindings.hpp` | Per-dispatch storage, per-lane state and borrowed CPU binding views |
| `src/backends/interpreter/resource.*` | CPU allocations, concrete resource checks and binding-view construction |
| `src/backends/interpreter/command.*` | Runtime command translation and transfers |
| `src/backends/interpreter/stream.*` | Worker queue, dependencies, completion and retained command ownership |
| `src/backends/interpreter/device.cpp`, `pipeline.hpp` | Backend factory, capabilities, allocations and compiled pipeline state |

Shared private implementation types use `runes::interpreter::detail`;
file-local concrete devices and streams use anonymous namespaces.
Runtime/RHI contracts use `runes::rhi`, separate from private Runtime helpers in
`runes::detail`. `src/runtime` contains the common Runtime implementation; CPU backend
adaptation remains in `src/backends/interpreter` beside the native backends.

The command layer resolves resource storage once into borrowed views, then
passes an execution request to the core. The queued command owns the resources
for the entire call, and the views carry references to their resource mutexes.
The compiled program stores prepared IR, its diagnostic dump and immutable
barrier ranges and the local/atomic node classification used to size and reset
lane storage. Dispatches borrow this immutable classification instead of
rescanning the expression graph. All mutable scratch
storage belongs to a dispatch, so sharing a pipeline across streams cannot
share lane state. The expression cache remains in `src/ir/evaluation_cache.hpp`
and clears values for each top-level expression use.

## Recording and execution flow

```text
Host C++ definition
        |
        v
DSL Recorder -> ast::Function + independent resource lease sidecar
        |
        v
Runtime capture collection -> describe_entry + symbolic parameter layout
        |
        v
Device::compile -> immutable facts + call-site argument propagation
        |
        v
ir::lower_entry -> ir::Function + module -> shared IR preparation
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

The active DSL `Recorder` is thread-local; it uses AST `FunctionBuilder`. `RecorderScope` establishes and
restores it while synchronous kernel/shader/callable construction runs. Resource
parameters are recorded in deterministic left-to-right order. An immutable
`Value<T>` identifies a snapshot; copies and moves record no IR. A noncopyable
`Var<T>` owns a mutable position, read with `load()` or in expressions, and
changed with assignment or `store()`. Value assignment and Var copy construction
are rejected. Var move construction transfers the handle without a device
instruction; assignment, including move assignment, copies device values.
Supported compound assignments use ordinary arithmetic followed by a store.
Whole-record assignment snapshots every source field before any destination
write. Mutable vector lanes carry the recording identity, position and index.
Copying a lane reads a snapshot. Writing a lane evaluates the right side,
reads the current vector, reconstructs it with one replacement and assigns
the result. Only immutable projections are eligible for component caching.
Scalar broadcasts use vector construction. Boolean reductions and `select`
reuse logical operations and structured control flow. Ordinary operations and
resource reads materialize immutable snapshot anchors using existing local IR;
these anchors are never exposed as mutable Vars. C++ object destruction does not
end device-storage lifetime; declaration scope remains an IR/backend contract.

Ordinary C++ helpers called synchronously in that scope use the same active
builder, including helpers implemented in other translation units. Placing an
algorithm in a header does not determine how many times it is recorded; kernel
or callable construction and the host call sequence determine that count.

A `Callable` records once in its own builder and owns an immutable source
function graph. Calls reference that graph with value, reference, or resource
arguments, and each function has its own return domain. Kernel construction
validates AST without creating executable IR. Its independent binding sidecar
retains opaque Core leases; the AST stores only capture slots and descriptors.
Runtime collects bindings by function instance and local slot, deduplicates
resource identity, merges access and validates device ownership. Resource
addresses never enter a program hash.

`Device::compile` supplies immutable resource facts and propagates known actual
arguments before lowering reachable calls. `ir::lower_entry` remaps locals and
resources, lowers callable returns, and validates the resulting `ir::Function`.
`RecordedEntry::create(recording)` exposes the Runtime capture layout and a
concurrent-safe lazy `ir_function()`/`ir_ptr()` inspection path. It also accepts
an independently constructed `ir::Function`. `signature()` returns a typed
`compiler::EntrySignature`, never a partially constructed executable function.
`Kernel` restricts this shared entry wrapper to compute. Raster construction
retains the source entry; compute and raster lower through `compiler::prepare_entry`
only during compilation or explicit IR inspection.

### Retained compute functions

The [call policy](dsl.md#call-policy) controls whether lowering expands a call
or emits `ir::StatementKind::call`. In the latter case the statement indexes
`module.calls`, and the site identifies a definition in `module.functions`.
A definition owns an entry block and disjoint locals in the same node and
block arenas as the entry. Nested callees precede callers. Each resource slot
maps to the entry signature. The same body can serve calls with different
input values. Different resource slot mappings or different alias patterns
among reference arguments produce distinct variants.

Arguments start with value inputs, then unique inout locals, then result
locals. Lowering maps repeated references to one formal. The call reads all
inputs before effects and exposes the inout and result values to its caller
on completion. Backend representations differ as described in the
[capability matrix](backends.md#compute-callables). Registered records use the
canonical storage layout described in [structure contracts](structs.md).

A typed pipeline owns its compiled representation, shared const function, and
captured resource bindings. Explicit parameters precede deduplicated captures;
nested callables contribute their captures at each recorded call site. Binding gathers
explicit handles and retained captures in logical parameter order. The encoder owns
recorded commands and transfer snapshots. The common submission path derives
resource usage, checks ownership/capabilities, builds dependencies and delegates
the resulting list to a stream implementation.

Named local records use one host member registration and the same recursive
leaf layout as anonymous `Struct`. Value fields remain snapshots; mutable fields
remain positions, and whole-record stores snapshot position inputs first.
The IR marks immutable local definitions explicitly. Validation rejects writes,
reference aliases and mutable induction through them; cloning and compaction
retain the marker, and canonical semantic/cache encoding includes it. Callable
return slots stay mutable during return lowering, with explicit definitions
anchored immediately after each call. This marker describes a declaration's
execution, including repeated execution in a loop, rather than loop invariance.

## Preparation and optimization

Runes separates host recording, resource execution and backend compilation.
Its immutable Value aliases and explicit mutable Var storage make host handle
copies independent of device writes. Ordinary C++ helpers still execute while
recording; reusing a helper does not retain a device function. The
[DSL reference](dsl.md#types-and-expressions) defines the public semantics.

DSL recording owns its construction storage and exposes only const borrows.
Finishing a recording validates the complete graph and consumes that storage
into a const AST. A graph composed entirely of such published functions can
reuse its validation result during description and lazy lowering. Mutable AST
inputs, graphs containing externally constructed callees, and mutable copies
of published functions are validated at each public preparation boundary.
Runtime always checks resource binding instances independently of AST validation.

Preparation validates before and after optimization. Structured dataflow tracks
local definitions at each statement, immutable snapshots, branch joins and
loop writes. Component constants, finite floating-point ranges and immutable
table columns expose pure common expressions and unreachable branches without
requiring an SSA rewrite. Constraints on a table row can refine other columns
read at the same index; different indices do not share those constraints.

Runtime provides normalized semantic words for explicit `ImmutableBuffer`
captures. IR receives plain typed facts and never reads device memory.
Ordinary buffers and uniforms remain dynamic. A captured mutable buffer's CPU
snapshot validation and fallback remain separate from immutable facts.

Default fact analysis is limited to 64 KiB per entry. Value-class guards retain
a generic branch; specialization is bounded to four bodies per region, at most 50%
additional nodes and statements, and at most 32K of each. Exceeding a budget
keeps the generic path. These limits govern analysis and generated code, not
the size of an immutable allocation.

Floating-point operations keep their evaluation order. `exp(+0)` and `exp(-0)`
can become one; multiplying zero by another value requires a finite-value and
signed-zero proof. An overflowing intermediate cannot justify that rewrite.
This pipeline does not enable fast math or approximate transcendental functions.
Anchored reads retain bounds diagnostics, and atomic, trace and collective
results keep their original execution points and snapshot identities.

Domain algorithms, importance distributions and conservative geometric or
majorant bounds remain the renderer's responsibility.

## IR structure

The backend entry IR is defined in `include/runes/ir.hpp`:

| Type | Representation |
| --- | --- |
| `Type` | Scalar kind (`void`, `bool`, `i32`, `u32`, `f32`), lanes/columns, or recursive structure/array layout |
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

The independent source AST is defined in `include/runes/ast/function.hpp`:

| Type | Representation |
| --- | --- |
| `ast::Function` | Indexed nodes, structured blocks, formal parameters, returns and symbolic captures |
| `ast::FormalParameter`, `ast::CallArgument` | Typed value/reference/resource passing contracts |
| `ast::Call`, `ast::Return` | Direct statement payloads containing callee, arguments and values |
| `ast::CaptureSlot` | A resource descriptor and its local logical parameter index |
| `dsl::Function` | Immutable source function plus an independent resource lease sidecar |
| `ir::ASTToIRResult` | Executable IR, symbolic layout and translation diagnostics |

AST has no executable IR member or base class and retains no Runtime resources.
`ir::describe_entry` validates source and returns only its signature/layout;
`ir::lower_entry` creates executable IR. Runtime retains bindings separately,
so an offline translator never dereferences device state.

Tile operations are part of the AST. `tile::Builder` records shapes, element
types, scalar inputs, symbolic buffer parameters and structured operation sites.
AST validation checks those contracts and collective uniformity without allocating
scalar scratch storage. The translator expands operation statements in source
order before aggregate lowering and call expansion, retaining the barriers around
shared scratch transfers. Scalar base expressions are recorded when supplied to
the Tile operation. Backends inspect only the resulting
IR and its native dot descriptors. Buffer loads and stores take a parameter index
and an optional scalar base; recording never retains host callbacks for later
translation. Callable AD continues to reject Tile storage and collectives.

## Validation and diagnostics

`ast::validate` checks independent callable signatures, argument/result
contracts, reachable return paths and graph dependencies, rejecting recursion.
Entry finalization lowers each callable return into local result/control state,
so it cannot return from the caller. Returns through nested loops leave those
loops before the caller resumes. Value arguments receive independent locals;
reference arguments alias the caller's mutable local. Graph expansion has
implementation limits and reports an error rather than expanding indefinitely.

`ir::validate(function)` returns `expected<void, Error>`. Entry finalization
invokes it after inlining, and compilation/lowering also validates its input.
Validation checks IDs and references, node/statement operand types, resource
kind/access, allocation references, structured block validity and stage rules.
The entry point in `src/ir/validation.cpp` invokes private checks in the
`validation_*.cpp` files in a fixed order. Index and operand checks precede
dereferencing and graph traversal, preserving the first reported error. It
rejects cycles in both block traversal and expression operands,
illegal loop exits, duplicate local/effect declarations, and use before declaration
or outside lexical scope. Loop induction values belong to their loop; branch-local
variables and atomic results cannot escape. Matrix division is rejected before target lowering.

Barriers require compute entry. Nested barriers are accepted when uniformity
analysis proves converged control flow, including after Callable expansion;
unproven or divergent barrier paths are rejected. A function containing a
barrier or subgroup collective cannot also contain an explicit entry return
statement. Callable returns are removed, but their lowered guards and loop
exits must still satisfy the uniformity checks. This conservative analysis
does not prove arbitrary programs free of divergence.

Shared runtime validation separately checks device ownership, buffer address
limits, group capabilities, transfer shapes and extension contracts. Native
backends validate their concrete pipeline/device limits. Static IR validation
cannot prove every runtime array index safe. Interpreter execution adds
source-located bounds and numeric checks; native GPU execution has its own
failure model.

`SourceLocation` carries file, line, column and function. `Error` can also carry
an IR node ID and generated source. `ir::dump` and kernel `dump_ir` provide a
human-readable executable representation. `ast::dump` and the DSL
`dump_ast()` API retain independent source functions and direct call statements.
Source locations do not enter the structural cache hash.

## Preparation diagnostics

`Kernel1D/2D/3D::recording().diagnostics` exposes construction and AST validation
timings. `Kernel::preparation_diagnostics()` initially describes the
source graph and, after lazy IR inspection, also reports expansion metrics and
Callable contributions. `CompileOptions::diagnostics`
reports the actual compilation's expansion, shared optimization, and inclusive
backend wall time/cache information; that time also
includes driver compilation and specialization, so it is not shader-only time.
Vulkan compute additionally reports optional `spirv_codegen_and_validation_ms`
(the entire `compile_spirv` call, including IR validation, binary assembly,
SPIR-V validation and disassembly) and `native_pipeline_creation_ms` (the
synchronous `vkCreateComputePipelines` call, including driver compilation and
pipeline creation). `specialization_cache_hit` describes Runes's threadgroup
variant lookup, not the driver's internal cache. Other backends leave these
fields unreported. A same-group cache hit has no codegen/native duration;
an unseen group can have a native duration without codegen. Timings belong to
the current request, not the cached pipeline's original creation. Module/layout
work and mutex waiting remain in the inclusive parent; these substages must
not be summed into a second total. They report completed calls: killing a
process inside a call produces no completed-stage timing. Later dispatch-only
specializations are not measurements of this initial compile request.
Diagnostics do not change shader IR, compilation options or cache identity.
Ordinary Callable invocations record the caller's location. Use `call_at(where, ...)`
to forward a location through a wrapper.

Each Callable contribution lists individual policy decisions and their
reasons. To measure an ordinary C++ recording helper, wrap its invocation
in [`record_region`](dsl.md#call-policy). Counts of locals and
allocations describe IR, not physical memory or measured device throughput.

## Data layout

Host types are declared in `include/runes/math/types.hpp`. `Vec<T, N>` stores N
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
Primitive bool buffers are unavailable. Registered records may contain bool
fields, stored as 32-bit words. Primitive layouts remain unchanged; record and
fixed-array offsets, alignment and strides come from Runes data descriptions,
not `sizeof(T)` or host member offsets. Upload/download conversion visits
semantic fields, and cache identity excludes host padding. Backends must check
the complete semantic `Type` and storage descriptor. Shared aggregate lowering
retains the canonical resource layout while lowering local values and state;
see [structure contracts](structs.md) for field access and storage APIs.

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

Hashing and backend metadata operate on the finalized entry, including all
inlined and retained callees, call sites and captured parameter descriptors. Callee code and captured
access modes therefore affect the cache key. Concrete captured handle identities,
device pointers and resource contents do not enter the structural code hash.
The preparation cache identity additionally includes the analyzed immutable
contents, semantic types and optimization budgets. Changed facts or policies
therefore cannot reuse a compiled specialization from an earlier request.
The runtime's typed pipeline keeps those bindings outside the shared compiled representation,
so different captures cannot inherit a previous caller's resources on a cache hit.

The Metal and Vulkan compute compilers combine this hash with
`CompileOptions::fast_math` and keep weak pipeline references within each device.
The resolved kernel block size participates in AST and IR identity. Vulkan
shares compatible shader modules across block sizes and compiles an independent
native pipeline for each shape. Dispatch uses that pipeline directly.
Graphics caches use both
stage hashes, the vertex layout and pipeline state. Expired pipelines can be
compiled again. These GPU caches are device-local and are not persisted to disk.
The [LLVM CPU backend](backends.md#llvm-cpu-backend) has a separate optional
object cache. The interpreter creates a pipeline containing the
validated IR and its dump without a native code cache.

## MSL lowering

`codegen::compile_msl(function)` returns `expected<MslArtifact, Error>`.
`MslArtifact` contains `source` and `bindings`. `generate_msl(function)` is a
source-only convenience wrapper. Both require `Runes::CodegenMSL` and work
without executing a Metal device.

These entry points consume prepared `ir::Function` values, including those
returned by a kernel's `ir_function()`. Standalone SPIR-V and graphics MSL
generation use the same finalized-entry contract. Offline tools that construct
source function graphs must first use `ir::lower_entry`; direct generation
does not replay host definitions or implicitly bind captured resources.

`BindingLayout::parameters` parallels logical IR parameters; each
`ParameterBinding` contains its resource kind and physical slot.
`metadata_buffer_slot` identifies the extra runtime parameter block.
`msl_binding_layout` normally assigns separate buffer, texture and sampler
namespaces; uniforms and acceleration structures occupy buffer slots. Compute
entries exceeding 29 buffer slots, 31 textures or 16 samplers, and calls using
`compile_msl(function, {.force_argument_buffer = true})`, instead set
`uses_argument_buffer`: each parameter's slot becomes its `[[id(N)]]` within
`RunesArguments`, bound at `[[buffer(0)]]`, with metadata at `[[buffer(1)]]`.
The backend consumes the layout returned with that exact source instead of
reconstructing slot assignments independently.

Runes uses `MTLArgumentEncoder` to obtain the native layout instead of assuming
the raw GPU-address ABI. Uniform fields point to their existing constant buffers,
preserving host layouts and updates. Each dispatch creates its own argument
encoder and storage, and declares indirectly accessed resources with
`useResource`, including root and child acceleration structures. Metadata larger
than `setBytes`' 4 KiB limit uses a buffer allocation. Native execution of the
argument-buffer path requires Tier 2 support. Smaller compute kernels retain
direct bindings when their buffer arguments do not overlap. At encoding time,
Metal specializes overlapping buffer bindings into the argument-buffer ABI,
because separate device-pointer kernel arguments cannot overlap in MSL.
Texture aliases combine their access modes, and read/write texture stores emit
`fence()` for subsequent reads by the same thread. Variants are cached by the
binding equality pattern, with no resource addresses in the key; normal,
independent bindings continue to use the original pipeline. Sampling through
a writable texture alias is rejected by the existing sampled-access contract.
Graphics binding limits remain stage-specific.

Compute lowering emits typed operations, structured statements, explicit
resource parameters and metadata use. Sampled textures use an MSL sampling
access declaration. A sampled parameter cannot simultaneously be directly read
or use write/read-write access in the same entry. Sampling takes a scalar floating-point LOD. Indexed sampling has
a third operand carrying the unsigned table index. The table length is part of
the parameter ABI and semantic program identity. Images and mip extents are
retained separately in runtime bindings.

Graphics lowering in `src/codegen/msl_graphics.cpp` emits one source with vertex and
fragment entry points and independent binding layouts for each stage. Its
public `codegen::GraphicsMslArtifact` contains both layouts. Vertex geometry and
metadata reserve slots; the generator validates resource counts and stage
interfaces. Compute and graphics retain separate statement generators for their
stage structure, while both use
`src/codegen/msl_expression.*` for expression semantics.

Ordinary DSL operations emit local declarations, so a saved resource read or
arithmetic result is evaluated at its declaration and keeps that value after
later writes. `while_` records its predicate inside an unconditional loop,
followed by a false-condition break and the body. Predicate statements therefore
run before every iteration, including after `continue`, and once on normal exit.
`for_` snapshots its begin/end values before entering the loop.

Within a single low-level expression use, shared expression nodes are evaluated
once. MSL emits typed temporaries and sequenced comma expressions; SPIR-V and
Interpreter use the private `src/ir/evaluation_cache.hpp` helper for the same
DAG traversal contract. Separate uses reset that cache, but do not reevaluate
already materialized DSL snapshots. Atomic effects retain their explicit
statement/result model. The cost of an expression use is proportional to the
reachable graph rather than its recursively expanded tree.

`runes.ir_contracts` exercises scope/cycle rejection, saved reads, loop predicates
and graph growth. `runes.dsl_value`, `runes.dsl_control_flow`, `runes.callable`,
and `runes.capture` cover the higher-level value, return and ownership contracts;
enabled backend variants run the same behavior through native lowering.

### Numeric local declarations

MSL declares ordinary numeric locals at function entry to work around a
suspected Metal compiler miscompilation of loop exits across declarations.
Only declarations move: initialization, zero resets on loop reentry, loop
indices and atomic effects stay at their recorded execution points. Compute,
vertex and fragment emission share this policy. The native compiler cause
is not established; the control-flow and local-lifetime regression tests
preserve the required behavior independently of that diagnosis.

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

### Metal private loop entry boundaries

For buffer/uniform compute programs with private arrays, the MSL generator can
emit top-level structured loops as device functions with `noinline`. The kernel
retains the incoming state initialization and the private allocations. Each
function receives only the resources, arrays, builtins and outer locals that
the loop uses; outer locals are references so updates remain visible afterward.
IR snapshots, physical operation order, array extents, initialization and the
targets of break/continue do not change.

This bounds a demonstrated GPU-validation compiler failure on the tested Apple
compiler. Merely moving the complete kernel body or its array allocations did
not resolve that failure. The initial implementation retains ordinary emission
for shared/tile storage, texture/acceleration resources, anchored or subgroup
operations, and loops containing a kernel return or barrier. These are backend
eligibility limits; they do not change the supported DSL or add renderer flags.

Compiler owns stage signatures and vertex-layout metadata. It imports no DSL,
Runtime, Graphics or backend code; the boundary test enforces this directly.
Compute and raster cache keys include preparation policy and immutable semantic
facts. Runtime validates source contracts and device requirements before native
cache lookup, and each invocation reports its own preparation diagnostics.
Cached specialization constraints retain semantic words rather than captured
resource objects.

## Design references for the 0.2 entry architecture

[LuisaCompute](https://github.com/LuisaGroup/LuisaCompute) demonstrates C++
Kernel/Callable recording and typed resource wrappers. Runes keeps that useful
separation between host resource ownership and device expressions, and applies
one named resource contract to compute, vertex and fragment entries.

[Dr.Jit evaluation](https://drjit.readthedocs.io/en/latest/eval.html) separates
tracing from evaluation and describes reuse of compiled kernels for different
data. Runes makes preparation an explicit API boundary, with per-invocation
resource bindings and semantic cache keys; this change adds no global or disk cache.

[Slang compilation](https://shader-slang.org/slang/user-guide/compiling) models
modules and entry points as composable code with queryable parameter layouts.
Runes uses resource-free EntrySignature and PreparedEntry artifacts for stage
linking and backend preparation. It keeps Callable expansion and the existing
strict floating-point defaults instead of introducing a device function ABI.
