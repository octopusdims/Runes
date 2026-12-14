# Runes developer manual

This manual describes the interfaces and implementation contracts of Runes
0.3.0. It is organized by subject for application developers, library
maintainers, and backend implementers. The [project README](../README.md)
contains a complete executable example.

## Contents

| Reference | Coverage |
| --- | --- |
| [Build and integration](build.md) | Requirements, CMake options, exported components, installation, verification |
| [API index](api.md) | Header entry points and major types and functions |
| [Writing shaders](shader-writing.md) | Local state, snapshots, vector expressions, control flow and common diagnostics |
| [Debugging](debugging.md) | Lint control flow, export compute diagnostics, trace a lane and print device values |
| [DSL](dsl.md) | Recording, types, expressions, resources, control flow, callables, SIMT |
| [Typed dispatch](dispatch.md) | Reusing implementation tables and filtering generic visitors |
| [Mipmaps and texture tables](textures.md) | Explicit LOD, mip transfers, table indexing and capabilities |
| [Registered structures](structs.md) | Named fields, value snapshots, mutable state, calls, canonical storage and immutable publication |
| [Callable automatic differentiation](autodiff.md) | Optional first-order JVP/VJP, activity, value versions, structured control and limits |
| [Explicit batch algorithms](algorithms.md) | AoS/SoA views, host spans, prepare/encode, aliasing, gather diagnostics and fixed-tree reductions |
| [Native buffer interoperability](native-interop.md) | Optional exact-device buffer leases, native compute, ownership and two-way synchronization |
| [Runtime](runtime.md) | Devices, resource lifetime, commands, streams, completion, presentation, errors |
| [Graphics](graphics.md) | Shader contracts, vertex layouts, pipeline state, drawing, shared compute resources |
| [Architecture and IR](architecture.md) | Module boundaries, structured IR, validation, data layout, hashing, MSL lowering |
| [Shared IR preparation](optimization.md) | Immutable facts, propagation, specialization budgets, floating-point proofs and pass diagnostics |
| [Backends](backends.md) | Backend capabilities, implementation contracts and extension requirements |
| [Precision](precision.md) | Strict FP16/BF16 storage conversion and unchanged scalar ABI |
| [Subgroups](subgroups.md) | Native subgroup queries/reduction, uniformity and participation |
| [Native compute](compute.md) | Optional capabilities, FP32 buffer atomics and retained cooperative matrix commands |
| [Examples and benchmarks](examples.md) | Runnable examples, benchmark commands, timing definitions and interpretation |

The optional [LLVM CPU backend](backends.md#llvm-cpu-backend) provides native
host execution; see [its build requirements](build.md#llvm-cpu-dependencies).

## Finding a contract

| Task | Reference |
| --- | --- |
| Choose headers and link targets | [API entry points](api.md#header-entry-points), [components](build.md#components) |
| Distinguish host execution from device recording | [Recording model](dsl.md#recording-model) |
| Use math without recording or Runtime | [Standalone host math](dsl.md#standalone-host-math) |
| Share data between commands or streams | [Resource ownership](runtime.md#resource-ownership), [ordering](runtime.md#streams-and-events) |
| Diagnose invalid programs or execution failures | [Errors and diagnostics](runtime.md#errors-and-diagnostics) |
| Use raster and compute together | [Shared command submission](graphics.md#shared-command-submission) |
| Present a compute texture | [Presentation](runtime.md#presentation) |
| Understand generated code and cache keys | [MSL lowering](architecture.md#msl-lowering), [structural hashing](architecture.md#structural-hashing) |
| Understand shared optimization and its limits | [Shared IR preparation](optimization.md) |
| Implement an additional backend | [Backend contracts](backends.md#backend-contracts), [integration requirements](backends.md#integration-and-validation) |
| Interpret a performance measurement | [Timing definitions](examples.md#timing-definitions) |

## Conventions and boundaries

Names in `runes` describe application-facing types; recording APIs also live in
`runes::dsl` and are re-exported through the DSL umbrella. Raster APIs use
`runes::graphics`. Unless a listing includes `main`, code fragments describe a
local operation and assume the surrounding resources and error handling exist.
The complete README program can be compiled as written.

File paths shown in code spans identify locations in a source checkout. Only
manual pages and the project README/License are linked relatively, so the same
navigation works after installation under `share/doc/Runes`.

Backend contracts in `detail` and `runtime/rhi` are implementation interfaces;
they do not provide a stable binary plugin ABI. Public header availability does
not imply that every backend supports every operation. Check
[backend capabilities](backends.md#capability-matrix) and the specific API's
constraints. Unsupported language features are listed in
[DSL limits](dsl.md#current-limits).

## Maintaining this manual

Keep this manual organized by subject: build and integration, API, DSL,
runtime, graphics, architecture, backends, and runnable examples. Each contract
has one owning page; other pages link to it. Update that page with the feature
or behavior it describes. The root README introduces the project and links here.

Commit public contracts, build requirements, lasting design rationale,
reproducible example and benchmark instructions, licenses, and third-party
notices. Keep regression tests and reusable benchmark programs in their source
directories.

Keep implementation roadmaps, local investigation notes, review reports,
acceptance tables, machine snapshots, timing samples, logs, generated IR/assembly,
and one-off diagnostic
scripts under the ignored `out/` directory. They are working artifacts, not
manual pages or commit attachments. Extract an enduring contract or regression
test before discarding a diagnostic experiment. Do not add dated reports to
the manual; record measurements separately with their source and build context.

The installed manual contains this index and its topic pages above.
Adding a manual page requires updating this index and the explicit CMake
install list.
