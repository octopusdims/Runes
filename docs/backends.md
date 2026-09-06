# Backend implementation

[Manual index](README.md) · [Architecture](architecture.md) · [Runtime](runtime.md)

## Capability matrix

| Capability | Interpreter | Metal |
| --- | --- | --- |
| Compute DSL execution | Deterministic host evaluation | Generated MSL and native compute pipeline |
| Device-owned resources | Host byte storage | Persistent native buffers, textures and samplers |
| Ordered streams / events | Worker queue and completion points | Command queue, shared-event timeline and completion callbacks |
| Partial threadgroups | Supported; only active lanes are materialized | Queried from the native device family |
| Raster execution | Unsupported | Available through the optional Graphics module |
| Native presentation | Unsupported | Cocoa view / CAMetalLayer through Runtime |
| GPU timestamps | Absent | Optional whole-command-buffer measurement |

`DeviceCapabilities` is authoritative for group/shared-memory limits and
backend capabilities. Metal's `native_graphics` capability describes backend
support; the application must also have built and linked the Graphics module.
Capability flags do not guarantee that each operation succeeds or each
submission supplies a valid GPU timestamp. Unsupported functionality must
remain distinguishable from a successful empty result.

## Interpreter execution

`src/backends/interpreter.cpp` implements `InterpreterDevice`, resource
subclasses, `InterpreterPipeline`, and `InterpreterStream`. A compiled pipeline
retains validated semantic IR and a textual dump. It does not generate native
CPU code and ignores `CompileOptions::fast_math`.

`CpuBuffer` and `CpuTexture` own byte vectors exposed through `host_bytes()`.
Evaluation uses typed internal values, separate local/effect state, per-lane
private arrays and per-group shared arrays. Storage reads/writes adapt host
vector, matrix and bool-uniform layout to internal components.

A dispatch visits groups in a fixed z/y/x traversal. Each group materializes
only the active x/y/z lanes, including partial final groups. Its top-level
statement list is partitioned at barriers, and all lanes execute each segment
before the next segment begins. Validation excludes nested barriers and kernels
combining early return with barriers. Atomics consequently have a deterministic
group/lane order, useful for reproducible diagnostics but not representative of
concurrent GPU ordering.

The evaluator checks resource/array bounds and selected numeric errors,
including signed division overflow, invalid float-to-integer conversion and
non-finite sample coordinates. A per-lane accumulated loop counter rejects more
than 1,000,000 iterations. Shared memory usage is still subject to capabilities;
large advertised group dimensions do not remove practical host memory costs.

Each stream has a long-lived worker and a mutex-protected FIFO queue. Enqueue
sets completion dependencies before publishing work, retains the command list,
and wakes the worker without a host wait. The worker waits for dependency
completion, executes commands serially and publishes success or failure.
Serial order satisfies the list's resource dependencies. Native extension
commands are unsupported. Resource copies/transfers use their state mutexes;
applications still need explicit ordering for conflicting cross-stream access.
The queue drains during stream destruction, with special handling when its
last reference is released on its own worker thread.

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
Compute metadata must retain its uint3 alignment and tail padding. Native
encoding checks the actual pipeline's maximum threads per group in addition
to common device-capability validation.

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

## Backend contracts

RHI declarations live in `include/runes/runtime/rhi`. They use the
`runes::detail` namespace and provide a source-level implementation boundary,
not a dynamically loaded plugin ABI. Backend factories construct
`Device{shared_ptr<DeviceImpl>}` and register with `Context` explicitly.

### Devices, resources and pipelines

Implement `DeviceImpl` with these obligations:

| Interface | Required contract |
| --- | --- |
| `kind`, `name`, `capabilities` | Identify the implementation and report actual supported limits; additional backends can use `BackendKind::custom` |
| `create_buffer(BufferDesc)` | Return owned storage matching semantic type, element stride and count |
| `create_texture(TextureDesc)` | Honor extent and format, including formats needed by any supported raster extension |
| `create_sampler(filter, u, v)` | Preserve filter/addressing semantics |
| `create_stream()` | Return `expected<shared_ptr<StreamImpl>, Error>` with independent ordered execution |
| `compile(function, options)` | Return an owned `PipelineImpl` retaining the function and all executable state |
| `create_swapchain(surface, options)` | Implement supported presentation; the base implementation returns `unsupported` |

`DeviceImpl` supplies unique device identity and lazy default-stream creation.
Every allocated `ResourceState` must set `owner` and `device_id` consistently.
`BufferState` additionally needs type/element size/count; textures need extent,
format and semantic type. Host-only implementations may expose `host_bytes()`;
GPU implementations keep native storage in subclasses. `PipelineImpl` must
retain its owner, device ID, backend kind, function and generated representation;
backends using physical reflection must store their compile result's layout.

Preserve the [data layout](architecture.md#data-layout), including padded
vectors, matrix columns and bool uniform conversion. Keep native types and
platform includes out of portable Runtime headers. Resource/stream allocation
failures and native compile errors must use the interface's documented
exception or expected-result channel.

### Commands and extensions

`StreamImpl::enqueue(CommandList)` returns
`expected<shared_ptr<Completion>, Error>`. The common `submit_commands` path
rebuilds resource usages, validates ownership/capabilities, builds dependencies,
and attaches returned completion points to readbacks. A rejection attaches a
failed completion to associated readbacks.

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

A Graphics extension implements `GraphicsDeviceImpl` and returns extension
commands sharing the same compute device. A presentation extension implements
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
no CUDA/Vulkan backend, dynamic plugins, inter-device copy, memory pool,
asynchronous compiler service or persistent pipeline cache.
