# Backend implementation

[Manual index](README.md) · [Architecture](architecture.md) · [Runtime](runtime.md)

## Capability matrix

| Capability | Interpreter | Metal | Vulkan | LLVM CPU |
| --- | --- | --- | --- | --- |
| Compute DSL execution | Deterministic host evaluation | Generated MSL | Native SPIR-V, specialized workgroups | LLVM ORC JIT for the host CPU |
| Retained compute [Callables](#compute-callables) | IR calls | MSL helper functions | `OpFunctionCall` | Internal LLVM functions |
| Device-owned resources | Host bytes | Native buffers, images, samplers | VMA buffers/images, native samplers | Host allocations |
| Ordered streams / events | Worker queue | Shared-event timeline | Per-stream timeline semaphores | Ordered commands and shared worker pool |
| Partial threadgroups without nested barriers | Active lanes | Device dependent | Barrier-separated active-lane segments | Barrier-separated active-lane segments |
| Uniform nested barriers | Per-lane continuation | Native MSL control flow | Native SPIR-V control flow | Resumable native entry |
| Raster execution | Unsupported | Optional Graphics module | Optional Graphics module, dynamic rendering | Unsupported |
| Native presentation | Unsupported | Cocoa through Runtime | Win32, Xlib, Wayland through Runtime | Windows/Linux software frames through Runtime and GUI |
| GPU timestamps | Absent | Optional command-buffer timing | Optional command-buffer timing | Absent |

`DeviceCapabilities` is authoritative for group/shared-memory limits and
backend capabilities. Metal's `native_graphics` capability describes backend
support; the application must also have built and linked the Graphics module.
Capability flags do not guarantee that each operation succeeds or each
submission supplies a valid GPU timestamp. Unsupported functionality must
remain distinguishable from a successful empty result. Uniform nested barriers
require full threadgroups on all four backends; the partial-group capability
does not override this per-kernel requirement.

## Compute Callables

The [call policy](dsl.md#call-policy) applies at each recorded call. A
retained body has one definition per resource and reference-alias variant.
Automatic retention requires qualification on the target backend. The current
runtime keeps `Auto` on the inline baseline on all backends. On Interpreter,
Vulkan and LLVM CPU the repeated-call benchmark reduced compiler preparation
time but could increase execution time, especially with aggregate arguments.
Metal still needs native comparisons. Use `Preserve` for an eligible call or
whole entry to evaluate the tradeoff on a specific workload. Offline preparation
can exercise the Auto heuristic independently with `auto_preserve = true`.

| Target | How retained calls execute |
| --- | --- |
| Interpreter | Evaluates the helper block with its own lane locals and returns updated references and results. |
| Metal | Generates `noinline` MSL helpers with explicit resource arguments and `thread` references for inouts and outputs. |
| Vulkan | Emits `OpFunction` with `DontInline` and `OpFunctionCall`. Inputs pass by value. Multiple outputs return in a composite and are stored in the caller. |
| LLVM CPU | Emits internal `noinline` functions with flattened inputs and a result tuple. A failed check propagates through the caller. |

The policy constrains Runes code generation. Native compiler and driver
decisions determine the final machine code. Measure the target workload
before assuming an improvement in register use, execution time or code size.

## Interpreter execution

`src/backends/interpreter` implements `InterpreterDevice`, resource
subclasses, `InterpreterPipeline`, and `InterpreterStream`. A compiled pipeline
retains validated semantic IR and a textual dump. It does not generate native
CPU code and ignores `CompileOptions::fast_math`.

`CpuBuffer` and `CpuTexture` own private byte vectors. Commands validate concrete
CPU resource types and resolve borrowed storage views before evaluation; RHI
resource states do not expose CPU storage methods.
Evaluation uses typed internal values, separate local/effect state, per-lane
private arrays and per-group shared arrays. Storage reads/writes adapt host
vector, matrix and bool-uniform layout to internal components.

A dispatch visits groups and their active lanes in a fixed z/y/x traversal,
including partial final groups. Without barriers, each lane runs to completion
before the next starts, reusing one lane workspace. Private arrays, locals,
effect results and loop budgets start fresh for each lane; shared arrays persist
until the next group. Scratch storage belongs to the dispatch, never a shared
pipeline. Kernels with barriers retain a workspace per active lane, sized to the
largest active group. Top-level barriers partition execution into immutable
statement segments; all active lanes finish a segment before the next begins.

For nested barriers, each lane retains a structured continuation stack. Branch
positions, loop positions and captured `for_` bounds survive a yield; local,
private and effect snapshots remain in the lane workspace. The scheduler resumes
every lane to its next barrier before continuing the group. Debug builds check
that all lanes reached the same barrier or completed together. This path requires
full groups and uses the common post-Callable uniformity validation. Explicit entry
returns combined with barriers remain rejected. Atomics have a deterministic
group/lane order, useful for reproducible diagnostics but not representative of
concurrent GPU ordering.

The evaluator checks resource/array bounds in every configuration. Debug builds
also diagnose integer division by zero, signed division/remainder overflow,
invalid float-to-integer conversion and non-finite sample coordinates. Release
builds assume those numeric domains are valid. A per-lane accumulated loop counter
rejects more than 1,000,000 iterations. Shared memory usage is still subject to
capabilities; large advertised group dimensions do not remove practical host
memory costs.

Each stream has a long-lived worker and a mutex-protected FIFO queue. Enqueue
sets completion dependencies before publishing work, retains the command list,
and wakes the worker without a host wait. The worker waits for dependency
completion, executes commands serially and publishes success or failure.
Serial order satisfies the list's resource dependencies. Native extension
commands are unsupported. Resource copies/transfers use their state mutexes;
applications still need explicit ordering for conflicting cross-stream access.
The queue drains during stream destruction, with special handling when its
last reference is released on its own worker thread.

## LLVM CPU backend

Link `Runes::CPU` and include `<runes/backends/cpu.hpp>`.
See [LLVM build requirements](build.md#llvm-cpu-dependencies).

```cpp
auto device = runes::cpu::create_device({
    .worker_threads = 8,
    .cache_directory = "out/runes-cache"
});
```

Device creation returns `std::expected<Device, Error>`. Zero worker threads
selects the hardware concurrency. An empty cache path disables disk caching.
`CpuOptions::statistics` optionally records native compilation and cache-hit
counts for benchmark reporting. CPU execution width is selected automatically
from the host ISA, with scalar fallbacks for cooperative or array kernels.
When requested through `CompileOptions::diagnostics`,
`CompilationDiagnostics::cpu_selected_vector_width` records the ISA-selected packet
width; `cpu_effective_vector_width` records the width after those fallbacks.
Both are reported on native object-cache hits as well as fresh compilations.
The object cache is queried before LLVM lowering. Its SHA-256 key encodes the
complete semantic IR, normalized captured data, target layout/features, LLVM
version, lowering ABI and compiler policy. Checksummed entries retain execution
layout metadata and generated LLVM text alongside the native object; a verified
hit skips both lowering and optimization. Older or corrupt entries are rebuilt.

Validated Runes IR is lowered to LLVM IR, optimized at O3, and compiled with
ORC for the host CPU. Fast math is off unless explicitly requested in
`CompileOptions`. Buffers, uniforms, vectors, matrices, integer and FP32 buffer atomics,
private and shared arrays, structured control flow, base-level texture reads/writes and
dynamic explicit-LOD sampling are supported. Graphics remains unsupported.
SIMD kernels retain the detected host ISA features. Scalar
kernels retain the scalar policy of disabling AVX-512 foundation/vector-length
extensions to avoid mask-register traffic. Features are part of the cache key.
Native code generation uses the aggressive optimization level. Square root,
floor and fused multiply-add use LLVM's IEEE operations; bounds and loop-budget
failure exits are cold branches and retain their checks.
With `RUNES_ENABLE_RAYTRACING=ON`, the CPU device also provides immutable
triangle BLAS and affine-instance TLAS resources. Embree owns their construction,
traversal and triangle intersection. Closest-hit and occlusion use the same
ray-query snapshot contract as the native GPU backends. Link `Runes::RayTracing`
when using its public resource API.

CPU ray tracing requires Embree 4.4 or newer 4.x. Meshes
own copied geometry inputs in independent BLAS scenes; TLAS instances share
those scenes and retain the public instance indices and eight-bit masks.
All ray-tracing extensions of one CPU device share its lazily initialized Embree
device. Embree scenes use robust traversal. Resource ownership, LLVM JIT compilation
and ordered submission remain in Runes. Scalar queries call `rtcIntersect1` and
`rtcOccluded1`. SIMD queries keep their structure-of-arrays layout and sparse
active mask through the matching Embree 4/8/16 entry points. When Embree lacks
native support for the computation width, queries split into the largest supported
native width no larger than it (16, 8 or 4). Blocks retain the original SoA
component stride and lane order; empty blocks issue no query. Only when no
applicable native packet width is available do active lanes use scalar calls.
As specified by Embree, intersections exactly at or very close to `t_min` or
`t_max` have no guaranteed hit/miss outcome; subnormal handling also follows
Embree. Callers must use robust ray offsets instead of relying on on-surface
`t=0` hits. Public hit snapshots, IDs and masks retain their existing contract.
Ray inputs follow the public preconditions; there is no per-query input sanitization.
Compute-only CPU builds with RayTracing disabled require no Embree, and GPU,
Interpreter, Runtime and GUI components do not acquire this dependency.

A device owns a persistent worker pool. Workgroups run concurrently; lanes
within a group execute in barrier-separated segments for kernels with only
top-level barriers. Nested-barrier kernels instead use one native entry with
an explicit continuation word and resume switch. Locals, atomic snapshots,
private arrays, captured loop bounds/counters and each lane's loop budget
survive barriers. Debug builds check that each resume round reaches the same
barrier or finishes together. The accumulated loop limit is 1,000,000 iterations
per lane, including nested loops and all resume rounds. Scratch allocations are reused by
pool workers. Independent kernels without private arrays use masked SIMD lowering with the host ISA's
FP32 width: AVX-512 16, AVX2 8, SSE2/NEON 4, otherwise 1. Kernels requiring shared
memory, private arrays, barriers or full-threadgroup operations retain the scalar scheduler.
Private-array SIMD is excluded because its compilation and execution costs
regress the volume renderer workloads; no application switch is needed.
The public device API selects execution width automatically. Internal backend
tests also exercise scalar and fixed-width lowering. Strict math remains independent:
SIMD does not enable fast math or approximate trigonometry. Outlined vector-ABI
helpers retain scalar libm results without expanding every lane at every call
site in the megakernel. The cache fingerprints
include vector IR and target features; incompatible native objects cannot collide.
Barrier-free scalar kernels reuse private scratch per worker;
private arrays totaling up to 4 KiB per invocation use bounded native stack storage.
Larger arrays and all state that survives barriers use worker scratch.
Streams retain command resources until completion and honor
explicit dependencies. Dispatches from concurrent streams share the pool and
are scheduled one dispatch at a time.

`device`, `resource`, `pipeline`, `stream` and `command_queue` own device creation,
host storage, captured compilation/dispatch, submission and ordered execution.
`swapchain` consumes display textures into owned frames using Runtime's
`PresentationTarget`. GUI owns scaling and native drawing on the window thread;
the CPU backend has no GLFW, GDI, X11 or Wayland library dependency. See the
[software presentation contract](runtime.md#portable-windows).

Debug builds also diagnose integer division by zero, signed division/remainder
overflow, float-to-integer conversions outside the target range, and non-finite
sample coordinates. Release builds emit direct arithmetic and assume those
numeric domains are valid.
Buffer/array bounds checks and the loop limit remain enabled in both builds.
The Interpreter follows the same build policy for numeric diagnostics.

Loop storage is assigned in stable IR order rather than host-address order.
Resource addresses are runtime bindings. Only use a cache directory
you control, since its contents are native executable code.
Compilation diagnostics report LLVM lowering, object-cache
lookup, optimization, native code generation/linking and whether the current
request reused an object. An unexecuted optimization stage is absent.

## Metal implementation

Native code is Objective-C++ under `src/backends/metal`; internal native headers
stay in that source directory rather than the installed include tree.

| Component | Responsibility |
| --- | --- |
| `metal_device` | Device creation, identity, capabilities, stream creation and coordination |
| `metal_resource` | Native allocations, resource descriptors and retained native handles |
| `metal_compiler` | Compute MSL compilation, compile options, reflection and weak device-local pipeline cache |
| `metal_command_encoder` | Dispatch/copy/upload/download encoding, physical resource slots, metadata and readback staging |
| `metal_stream` | Serialized queue commit, fence/shared-event synchronization, resource retention, readback publication and completion |
| `metal_swapchain` | Native view/layer integration, drawable acquisition, display conversion, resizing and VSync |

The compiler uses the [MSL artifact](architecture.md#msl-lowering) for both source
and binding reflection, compiles a library at runtime and creates a native
pipeline. Compilation failures include generated source when available.
On macOS 15 and later, strict compilation selects `MTLMathModeSafe` and retains
the SDK's default `MTLMathFloatingPointFunctionsFast` library. It does not select
Precise globally, which would change the ordinary finite-function policy.
Strict MSL handles exceptional `exp`/`exp2` inputs
with bit-based selection (NaN, positive infinity and negative infinity), and
constructs all four `atan2(±0, ±0)` results as signed zero or signed pi. Ordinary
finite calls keep their native accuracy. Compute `fast_math=true` selects Fast
algebra and omits these guards. Cooperative matrix, graphics and presentation
libraries use the same algebra/function policy. Older SDKs or operating systems
use the legacy `fastMathEnabled` switch. Neither policy disables hardware
subnormal flushing; native execution must be validated on the selected platform.
Strict floating-point comparisons and conversion to `bool` use integer bit
ordering, because native Metal predicates can flush subnormal operands even
with Safe algebra (including with Precise functions) selected. Positive and negative zero compare equal;
NaNs make ordered predicates false and inequality true. Fast-math compute
retains native predicates. Ordered minimum and maximum preserve the selected
operand's bits, including their first-operand NaN and zero-tie behavior.
Private arrays retain their exact extent and zero-initialized contents. Their
MSL zero-fill loops disable automatic unrolling as a backend compiler workaround.
This applies to compute and raster stages and leaves user loops eligible for
optimization.
Dynamic scalar `float` reads from private arrays also use a volatile expression
temporary in compute and raster. This backend workaround preserves the load
location and exact bits through complex control flow. Constant indices,
integer and aggregate reads, array extents, and arithmetic remain unchanged.
The regression includes signed zero, subnormals, infinities, NaN payloads and a
read snapshot followed by an overwrite. Offline MSL checks inspect these
boundaries; they do not substitute for native renderer validation.
Compute metadata must retain its uint3 alignment and tail padding. Native
encoding checks the actual pipeline's maximum threads per group in addition
to common device-capability validation.

The Metal encoder checks actual compute bindings for aliases. Overlapping
buffers use a lazily compiled argument-buffer variant; independent bindings
retain their direct ABI. Aliased textures combine access modes, and stores to
read/write textures emit `fence()` so the same thread can observe its writes.
The pipeline retains variants across submissions, and a per-pipeline mutex
protects first compilation. See [MSL sections 5.2 and 6.13.17](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).

Metal exposes texture tables on devices with Tier 2 argument buffers. Each
table occupies a consecutive range of argument IDs, one per image. Compute
places all resources in its argument buffer when a table is present. Each
raster stage with tables reserves an additional buffer slot for them and
keeps ordinary resources in their direct slots. The encoder declares sampled
resource usage for every image and creates independent argument storage for
each dispatch or draw. The [Metal feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
give a per-stage limit of one million textures accessed through argument
buffers. This limit includes ordinary compute textures in the same buffer.

A stream has its own command queue, shared-event timeline and submit mutex.
Enqueue records event waits, builds fence waits/updates from command
resource dependencies, encodes each command and signals a new timeline value.
It commits while holding the submit lock, establishing queue order before
returning. Extension commands encode into that same command buffer and must
honor its synchronization context.

Uploads and downloads use staging where needed. A retained command list keeps
user resources and pipelines alive through completion. The native completion
handler copies readback staging into tightly packed result storage, including
texture row-pitch conversion, before publishing completion. GPU time is
reported only for a finite, positive timestamp interval. Native errors finish
the completion with an error; timeline handling prevents failed work from
stranding later event waiters. Host dependency completion is joined separately
because GPU event signaling can precede its host callback.

The swapchain owns its CAMetalLayer/display pipeline and weakly references the
application's view. Creation, configuration and drawable acquisition require
the main thread. The Metal implementation accepts 1..16384 pixels per axis and
two or three buffers. Present records an RGBA32F texture read and converts it
into a BGRA8Unorm drawable. It owns the acquired drawable until completion.
A missing drawable is a successful null internal command, mapped to public
`present == false`. The layer enables drawable-acquisition timeout; the API
must not spin indefinitely while recording. Window/input logic remains in the
application; the shared fractal renderer contains no native Metal objects.

## Vulkan implementation

The Vulkan backend generates native SPIR-V and separates device/resources,
compilation, encoding, submission, and presentation. See
[build dependencies](build.md#vulkan-dependencies) and
[validation setup](build.md#vulkan-validation).

### Vulkan device creation

```cpp
#include <runes/backends/vulkan.hpp>

runes::Context context;
auto registered = context.register_backend("vulkan", [] {
    return runes::vulkan::create_device({.validation = true});
});
auto device = context.create_device("vulkan");
// Check both expected results before using the device.
```

Link `Runes::Vulkan`. Registration is explicit; merely linking does not modify a
global backend registry. `DeviceOptions::device_index` is an optional index into
Vulkan physical-device enumeration order. Without an index, suitable discrete GPUs
are preferred, followed by integrated and other devices, including software Vulkan.
Requesting validation requires the installed `VK_LAYER_KHRONOS_validation` layer.

The loader and physical device must support Vulkan 1.3. Device selection queries
and requires `timelineSemaphore`, `synchronization2`, `dynamicRendering`, and
`maintenance4` (for `LocalSizeId`), plus a graphics/compute queue family. Raster
storage-write features are queried and enabled when available; shaders needing an
unavailable feature receive an error. Resource formats and descriptor, dispatch,
shared-memory and workgroup limits are checked against the selected device,
including the [combined descriptor limits](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html)
across both graphics stages.
RGBA32F linear filtering is checked before a linear sampler is created.

### SPIR-V and host layout

`Runes::CodegenSPIRV` links independently of Runtime and the Vulkan device backend.
Its public entry point is `codegen::compile_spirv` in `<runes/codegen/spirv.hpp>`.
It produces binary words, disassembly, descriptor set/binding reflection, access
and host layout information, and the three workgroup specialization IDs. Modules
are assembled and validated by SPIRV-Tools for the Vulkan 1.3 environment.

Buffers, uniforms, metadata and vertex data use word-addressed storage buffers.
The generator adapts padded float3 values, matrix column strides and byte-sized
bool uniforms to the C++ host representation. Packed vertex fields can cross word
boundaries. Empty buffers have a minimal native allocation while retaining a logical
length of zero; 16-bit index uploads retain their exact logical byte length.
Compute and vertex resources use set 0; fragment resources use set 1. The graphics
linker assigns matrix-aware physical varying locations to both stages.

Scalar/vector/matrix operations, structured control flow, private/shared arrays,
integer atomic addition, direct image access and explicit-level sampling follow
the existing DSL. Optional FP32 buffer atomic addition requires its enabled
[compute feature](compute.md#fp32-buffer-atomic-addition). A single texture
parameter cannot mix sampling with direct access.
Workgroup sizes specialize and cache compute pipelines. Partial groups execute
each top-level code segment only on valid lanes, while every physical lane executes
the separating barriers. Nested-barrier kernels require full groups and emit
the original structured control flow without that lane-dependent wrapper.
Standalone `compile_spirv` callers must enforce the same complete-group dispatch
contract themselves; Runtime enforces it for compiled Runes pipelines.
Requested threadgroup dimensions remain visible to builtins.
As with Metal, shader out-of-bounds access and invalid arithmetic are not Interpreter
diagnostics; callers must keep shader accesses within resource bounds.

Small branches that only assign one local lower to `OpSelect`.
Each arm has a budget of 16 snapshot declarations and value operations. Both
arms must assign the same scalar or vector local; a missing arm selects its
incoming value. Only immutable snapshots and total value operations can move
out of the branch. Resource accesses, effects, division/remainder, floating
arithmetic, float-to-integer conversions and larger bodies retain control flow.
Floating values can be selected without changing their bits. This happens
during SPIR-V emission and does not add a SPIRV-Tools optimizer dependency.

`ComputePipeline::generated_source()` and raster generated source contain SPIR-V
disassembly. Validation errors retain the emitted instructions in
`Error::generated_source`. `fast_math=false` preserves floating constant bits and
disables contraction on emitted arithmetic; enabling it permits contraction.
Bounded local-assignment selection also accepts scalar/vector negation in strict
mode. It retains native negation and the device's existing subnormal behavior;
it does not replace floating negation with integer sign-bit arithmetic.
Resource accesses, effects, other floating arithmetic, matrix negation and
fast-math negation retain their conditional control flow.

Typed-constant lookup checks at most the two operand IDs through a reverse
index. The ordered interner still controls declaration IDs and literal priority;
comparison and ordered min/max selection rules remain unchanged.
Strict modules containing FP32 values also declare signed-zero/Inf/NaN
preservation. Shader creation returns `unsupported` when the selected device
cannot satisfy that mode, rather than silently relaxing the shader. This core
Vulkan property needs no optional feature opt-in. No explicit rounding mode is
requested: imposing one can change finite arithmetic and driver instruction
selection in existing kernels. Strict `exp` and `exp2` explicitly handle NaN and
infinite inputs because the core preservation mode alone does not constrain
every GLSL extended instruction. Finite division and transcendental results still follow
[Vulkan's operation accuracy requirements](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-precision-operation);
strict mode does not promise identical last bits when constant propagation
changes a driver's instruction selection.
Strict comparisons and conversion from floating point to `bool` use integer
bit ordering, independently of native denormal modes. Positive and negative
zero compare equal, subnormals remain nonzero, ordered comparisons with NaNs
are false, and inequality with NaNs is true. Explicit fast math keeps native
predicates. This predicate contract does not impose a global subnormal mode
on ordinary floating-point arithmetic.
Static triangle and instance acceleration structures support compute ray queries
when the device exposes the required features; see
[ray-tracing contracts](runtime.md#native-ray-tracing).
Read-only [texture tables](textures.md) use fixed-size arrays of sampled image descriptors.
Device creation enables non-uniform sampled-image array indexing when available.
The Vulkan backend has no on-disk shader cache.

Buffer and texture parameters may bind the same resource through different
arguments. Their SPIR-V declarations carry `Aliased`; a read-only parameter
receives `NonWritable` only when the module has no writable parameter of that
resource kind. Uniforms and internal metadata remain read-only allocations.
This preserves snapshot order around stores and atomic operations without
forcing every ordinary access to be coherent. The tests cover both aliasing
and independent bindings, pipeline reuse, and local/IR optimization switches.
See [SPIR-V's aliasing rules](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#_aliasing).

Runes uses range reduction for strict `acos`, with Taylor
coefficients through degree 15. It evaluates `asin` only on
[0, 1/2] and uses `2*asin(sqrt((1-abs(x))/2))` near the endpoints. The default
path is checked against a host double reference on a dense grid and adjacent
FP32 endpoint/branch values; fast math retains native `Acos`.

### Immutable local bindings

Vulkan can bind a proven write-once initialized local directly to a SPIR-V
result ID. The initializer still executes at its declaration point; a later
read returns that ID rather than reevaluating its expression. This is storage
lowering, not expression substitution or a general SSA optimizer. Any local
targeted by an assignment or a `for_` induction update remains stored. Atomic
and trace nodes retain their result storage; immutable snapshots of those
results bind at their declarations. Private/shared allocation layouts do not
change. A retained call marks its result and reference arguments as written.
Each emitted function allocates its own storage, including for atomic and
ray-query results.

Compute entries with a top-level barrier conservatively retain all local
storage. The legacy partial-group path wraps each barrier-separated region in
a distinct active-thread selection, so lexical IR scope alone does not prove
cross-region SSA dominance. Entries mixing top-level and nested barriers retain
this storage fallback even though full groups allow unwrapped control flow. Use
`CompileOptions::spirv_immutable_locals = false` (or
`SpirvOptions::immutable_locals = false` for direct code generation) to compare
the original lowering. Vulkan graphics has the corresponding
`CompileOptions::spirv_immutable_locals` switch supplied separately from raster state. Both modes have distinct backend
cache identities. `CompileOptions::diagnostics.local_storage` reports eligible,
selected bindings, retained/mutable locals and emitted `OpVariable Function`
counts; these counts describe generated declarations, not physical GPU memory.
Other backends retain their existing local lowering. Native parity and measured
compilation benefit must be verified independently of the logical IR counts.

### Vulkan submission and graphics

Volk supplies per-device function tables; VMA owns allocations. Each Stream has an
independent timeline and a long-lived completion worker. Compute, transfer and
raster share one native queue. `vulkan_resource_state.*` tracks each allocation's
last writer, reader scopes and image layout across command lists and streams.
Shader reflection supplies access modes and stages. Aliases within a dispatch/draw
are merged before emitting Synchronization2 barriers. Repeated reads in an already
visible scope need no additional barrier; writes and layout changes wait for prior
writers/readers. Tracking currently covers whole allocations and image subresources.
Histories and layouts commit only after successful queue submission, so failed
encoding or submission leaves persistent state unchanged. Commands retain resources, pipelines,
descriptors and staging until their native work completes.

Completion publishes readbacks before callbacks, joins host-side event dependencies,
and propagates failures. Callbacks may reenter a stream to enqueue work, but must
remain nonblocking as specified by `Submission::on_complete`. Normal submissions do
not call `vkDeviceWaitIdle`; device teardown and retiring swapchain generations may
wait for native work. Failed queue submissions do not advance the stream timeline,
and device loss rejects subsequent work rather than creating unsignaled wait points.

Link `Runes::Graphics` and call `graphics::create_device(compute_device)` to obtain a
view sharing the Vulkan device through its named raster extension. The native
implementation lives in `src/backends/vulkan/vulkan_graphics.cpp`. Applications
link Graphics and Vulkan explicitly. Indexed/instanced triangles support depth, alpha blending,
culling, viewport and scissor. Vertex pulling and a negative-height viewport retain
the existing host layouts, clip-space winding and top-left framebuffer convention.

## Backend contracts

RHI declarations live in `include/runes/runtime/rhi`. They use the
`runes::rhi` namespace and provide a source-level implementation boundary,
not a dynamically loaded plugin ABI. Backend factories construct
`Device{shared_ptr<DeviceImpl>}` and register with `Context` explicitly.

Graphics and ray-tracing extension contracts use `runes::graphics` and
`runes::raytracing`, respectively. Private helpers remain in their owning
namespace's `detail` namespace; for example, Interop's typed access bridge is
`runes::interop::detail::InteropAccess`. Compute feature discovery's RHI extension
is declared in `runes/runtime/rhi/compute_features.hpp`; applications only need
`runes/runtime/compute_features.hpp` for the capability snapshot and query.

### Devices, resources and pipelines

Implement `DeviceImpl` with these obligations:

| Interface | Required contract |
| --- | --- |
| `kind`, `name`, `capabilities` | Identify the implementation and report actual supported limits; additional backends can use `BackendKind::custom` |
| `create_buffer(BufferDesc)` | Return owned storage matching semantic type, element stride and count |
| `create_texture(TextureDesc)` | Honor extent and format, including formats needed by any supported raster extension |
| `create_sampler(filter, u, v)` | Preserve filter/addressing semantics |
| `create_stream()` | Return `expected<shared_ptr<StreamImpl>, Error>` with independent ordered execution |
| `compile_impl(const ComputeCompileRequest &)` | Construct an owned `PipelineImpl` from the prepared request and retain all native executable state |
| `extension(name)` | Return an optional `DeviceExtension`; the base implementation returns `unsupported` |
| `create_swapchain(surface, options)` | Implement supported presentation; the base implementation returns `unsupported` |

`DeviceImpl` supplies unique device identity and lazy default-stream creation.
Its non-virtual `compile` entry rejects null functions, non-compute entries and
invalid IR before calling `compile_impl`, including before backend cache lookup.
After preparation it supplies an immutable `compiler::PreparedEntry`, options,
captures and immutable-content constraints in a `ComputeCompileRequest`.
Backend implementation files include `runes/compiler.hpp` to access
`request.prepared->function`, requirements and preparation identity; RHI headers
only forward-declare the prepared entry. The protected request-based
`compile_impl` replaces both former compile hooks. Pass the request to the
`PipelineImpl` base constructor so full-threadgroup and immutable binding
requirements are available before publishing a cache entry. Borrow captures
and the diagnostics sink only during the request. Include
`runes/runtime/diagnostics.hpp` when accessing or creating a diagnostics sink.

Backend authors preserve the validated control flow, including repeated
group-wide barrier rendezvous inside uniform loops. Capability limits, cache
policy and native compilation remain backend responsibilities. Standalone
Codegen APIs continue to validate their own inputs.
Standalone Codegen users must also honor the full-group dispatch contract for
nested-barrier kernels when integrating the emitted MSL or SPIR-V themselves.
Every allocated `ResourceState` must set `owner` and `device_id` consistently.
The `initialize_resource` overloads apply buffer/texture/sampler descriptors and
device ownership before publication; use them in backend allocation paths.
Internal native staging allocations may omit the owner until attached to a device.
`BufferState` additionally needs type/element size/count; textures need extent,
format and semantic type. Host-only implementations keep byte storage private;
GPU implementations keep native storage in subclasses. `PipelineImpl` must
retain its owner, device ID, backend kind, function and generated representation;
backends using physical reflection must store their compile result's layout in
their own pipeline subclass (for example, `MetalPipeline::binding_layout`).
RHI header dependencies are checked transitively against the recording,
translation and codegen boundaries. Host-access recording guards belong to
the Runtime–DSL capture bridge.

### Recorded entries and storage layout

Compute construction retains validated independent callable graphs. The common
Runtime compile entry prepares them before the backend's `compile_impl`
hook. Standalone IR callers supply their own lowered function. A compute
`ir::Function` may carry a module of retained definitions. Raster uses inlined
calls. Captures appear as ordinary logical resource parameters in this function.
The typed runtime pipeline holds their concrete bindings separately and appends
them when commands are bound. A cached `PipelineImpl` must not retain the first
caller's captured resources as bindings for later users of the same code.

Preserve the [data layout](architecture.md#data-layout), including padded
vectors, matrix columns and bool uniform conversion. Keep native types and
platform includes out of portable Runtime headers. Resource/stream allocation
failures and native compile errors must use the interface's documented
exception or expected-result channel.

### Commands and extensions

Initialize the `StreamImpl(DeviceId)` base with the owning device's ID. Submit
raw RHI lists through `rhi::submit_commands(device, stream, list)`, which
returns `expected<shared_ptr<Completion>, Error>`. This replaces the old
`StreamImpl::enqueue(list)` call. Submission checks stream ownership, rebuilds
resource usages, validates bindings, capabilities and waits, and builds
dependencies before calling the backend's `enqueue_prepared` override. A
rejection attaches a failed completion to associated readbacks.

`CommandList` carries commands, per-command usages, dependencies and event waits.
Retain its resources until work and transfers finish. Honor enqueue order,
explicit waits and every resource dependency. Dependency records contain before/
after command indices, the resource, access modes and pipeline stages. Multiple
readers and aliases are significant. A serial backend can satisfy intra-list
dependencies by executing in order; a GPU backend must lower them into its
native synchronization model. Range-level independence is not encoded.

For each transfer, preserve the copied upload snapshot and write downloaded
bytes into owned `ReadbackState` storage before completion becomes visible.
Do not retain borrowed application spans. An unsupported command must produce
an error instead of silently disappearing.

`ExtensionCommand` provides three operations:

- `resource_usages()` declares every accessed resource, access mode and stage.
- `validate(device_id)` checks command-specific requirements and ownership.
- `encode(NativeCommandContext)` uses the supplied backend/device, native command
  buffer and wait/signal fences within the current synchronization scope.
  `backend_context` optionally exposes the backend's private encoder for resource
  transitions and submission retention; extensions do not own this pointer.

A Graphics extension implements `GraphicsDeviceImpl` and returns extension
commands sharing the same compute device. Override `DeviceImpl::extension` for
`GraphicsDeviceImpl::extension_name` (`runes.graphics.raster`). The public factory
queries this interface and verifies its type and device identity, without switching
on `BackendKind`. Link the backend to Graphics and keep native raster sources
under `src/backends/<backend>/`. Extensions may own their device; the device must
not keep an owning reference back to such an extension. `runes.extensions` provides
a minimal custom backend and verifies this lifetime contract.

A presentation extension implements
`SwapchainImpl::configure` and `prepare_present`: the latter returns an expected
owned command, or successful null when no drawable is available. Presentation
must declare a read of the source texture and retain native display state.

### Completion and threading

Create a shared `Completion` for every enqueued completion point and set its
`device_id` and `dependencies` **before work can execute**. Dependencies are
immutable once the work becomes executable. Streams must establish native
submission order without waiting on the calling host thread.

After backend work and readback copies complete, call
`finish(expected<void, Error>, optional_gpu_ms)`. `finish` accepts only the first
completion and joins dependency notifications asynchronously. It publishes a
combined result only after dependency host completion, propagating errors
without blocking a native callback thread waiting for another callback.

Publication stores the profile/error and resolves the future before invoking
user callbacks. Registration is protected against completion races; late
registrations can run immediately. Keep the completion object and callback
state alive while delivering notifications. Callback exceptions are isolated.
Do not add a blocking wait for user callbacks to `wait()`; that method's
contract covers work/readback completion. Host elapsed time and optional GPU
time must retain the [runtime definitions](runtime.md#completion-and-profiling).

## Integration and validation

An additional backend needs its own CMake target and explicit device factory.
Keep the core/runtime dependency direction intact. If it becomes an installed
component, update exported targets, component discovery in
`cmake/RunesConfig.cmake.in` and consumer coverage. Graphics and presentation
remain separate optional capabilities; dynamic library discovery is not part
of the current registry.

Validate an implementation against these scenarios using the existing test
families as the reference:

| Test family | Backend obligations |
| --- | --- |
| Core / regressions | Scalars/vectors/matrices, control flow, numeric conversion, sampling, buffers, private/shared arrays and atomics |
| Runtime | Ownership rejection, FIFO order, explicit cross-stream events, upload snapshots, readbacks, uniforms, released handles, alias/multi-reader dependencies |
| Submission | Early/late/reentrant callbacks, registration races, dependency failures, callback exceptions, visible readback and optional timing |
| Presentation | Surface ownership, no drawable, resize/VSync, retained commands and compute/present/compute hazards |
| Graphics | Stage/resource contracts, indexed drawing, raster state, compute/render sharing and foreign-target rejection |
| Fractal | Shared renderer against a scalar reference and backend outputs on bounded workloads |
| Packaging / boundaries | Standalone headers, independent installed consumers and absence of native APIs in portable files |

Use the new backend's actual execution path in these scenarios; a mock
presentation test or skipped GPU case does not establish native correctness.
Compiler/frontend limits apply across backends. The current implementation has
no CUDA backend, dynamic plugins, inter-device copy, public memory-pool API,
asynchronous compiler service or persistent GPU pipeline cache.

Metal stores threadgroup boolean scalars and vectors as unsigned integer words,
with explicit boolean conversions on reads and writes. This avoids lost mask
writes observed with native threadgroup boolean storage while retaining the IR
boolean type, barrier ordering, and snapshot behavior.
