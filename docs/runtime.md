# Runtime reference

[Manual index](README.md) · [API index](api.md#runtime)

The runtime coordinates device-owned resources, compiled kernels, ordered
submission and completion. Include `runes/runtime.hpp` for the common API and a
backend header to create an executable device.

## Devices and backends

`interpreter::create_device()` returns `Device` directly.
`metal::create_device()` returns `std::expected<Device, Error>` and can fail when
a Metal device is unavailable. `Device::valid()`, `id()`, `name()`, and
`capabilities()` expose identity and execution limits. Capabilities include
threadgroup dimensions, total threads, shared memory, partial groups, native
graphics, presentation, GPU timing and native ray tracing.

`cpu::create_device()` returns `std::expected<Device, Error>`; its
[options and execution model](backends.md#llvm-cpu-backend) are backend-specific.

`vulkan::create_device()` returns `std::expected<Device, Error>`; see
[device selection](backends.md#vulkan-device-creation) for feature requirements.

`Context` is an explicit registry of already-linked factories. Its
`DeviceFactory` type is `std::function<std::expected<Device, Error>()>`.
`register_backend(name, factory)` rejects empty names, missing factories and
duplicate names. `create_device(name)` rejects unknown names or an invalid
returned device. `registered_backends()` returns sorted names. Registry access
is mutex-protected; a factory is called outside the registry lock.

```cpp
runes::Context context;
auto registered = context.register_backend("cpu", runes::interpreter::create_device);
if (!registered) { throw std::runtime_error(registered.error().describe()); }
auto created = context.create_device("cpu");
if (!created) { throw std::runtime_error(created.error().describe()); }
auto device = std::move(*created);
```

The registry does not discover or load dynamic plugins. A default-constructed
`Device` is invalid. Operations requiring an allocation or capabilities throw
`std::logic_error` on such a handle; compile/stream/submission operations report
errors through their expected results.

## Resource ownership

Buffers, textures, uniforms and samplers are shared-ownership handles. Each
resource and compiled pipeline belongs to one device instance. Even two devices
of the same backend cannot directly exchange resources, pipelines or events.
Shared validation rejects foreign-device commands on submission. Typed binding
checks additionally reject incompatible resource types during C++ compilation.
The DSL proxy's access mode controls device reads and writes. Constness of a
shared host handle does not make its allocation read-only on the device.

Resources remain resident in their backend across submissions. Recorded commands
retain their resources and pipelines; releasing an application handle after
submission does not invalidate in-flight work. The resource state retains its
device owner. Avoid keeping raw implementation pointers beyond that ownership.
Sharing a handle does not synchronize concurrent data access.

Kernel, shader, and callable resource captures retain the allocation referenced
during recording. Rebinding or destroying the original handle does not change
that allocation's capture. Later uploads and updates change its contents with
the same ordering requirements as explicitly bound resources. See
[DSL capture syntax](dsl.md#resource-captures).

## Resource creation

| Device operation | Result | Contract |
| --- | --- | --- |
| `create_buffer<T>(count)` | `Buffer<T>` | Allocate zero-filled primitive non-bool or aggregate storage |
| `create_uninitialized_buffer<T>(count)` | `Buffer<T>` | Allocate without initialization; initialize every element before reading it |
| `create_buffer<T>(span<const T>)` | `expected<Buffer<T>, Error>` | Allocate and synchronously upload initial elements |
| `create_immutable_buffer<T>(span<const T>)` | `expected<ImmutableBuffer<T>, Error>` | Initialize and seal primitive non-bool or aggregate storage |
| `create_uniform<T>(value)` | `UniformValue<T>` | Allocate and initialize one primitive or aggregate value |
| `create_texture2d<float4>(width, height, mip_count = 1)` | `Texture2D<float4>` | Allocate RGBA32F pixels |
| `create_sampler(SamplerDesc)` | `Sampler` | Nearest/linear filter; clamp-to-edge/repeat addressing |

See [Mipmaps and texture tables](textures.md) for per-level transfers, dynamic LOD and descriptor arrays.
Counts and offsets for public buffer operations are in elements. Bound buffer
counts must fit the 32-bit DSL address space. Texture upload/download uses a
flat row-major array with exactly `width * height` pixels. A nonempty texture
extent is required for dispatch and presentation.

Registered records and fixed arrays use Runes' canonical layout. Transfers
convert semantic fields between host objects and device storage, including
32-bit bool fields, nested records, matrix columns and padding. Count-based
buffer allocation fills storage with zero; upload host objects such as `T{}`
when nonzero C++ member defaults are desired. Full types and layouts are checked
at binding and participate in cache identity. See [structure storage](structs.md).

`SamplerDesc` defaults to nearest filtering and clamp-to-edge in both axes.
Creation from a complete span and uniform creation upload directly without a
redundant zero fill; initialization still finishes before the handle is returned.
Allocation APIs retain C++ exceptions: oversized checked buffer/texture
allocations throw `std::length_error`, allocation failures may throw
`std::bad_alloc`, and synchronous initialization helpers returning raw handles
can throw `std::runtime_error` for transfer failures. An expected return does
not suppress allocation exceptions raised before that result is constructed.

### Immutable buffers

Use `create_immutable_buffer<T>(values)` for data that stays fixed for the
allocation's lifetime. Creation copies the input and completes its upload before
returning. Copies of the handle retain the same sealed allocation.

```cpp
const std::array<float, 3> coefficients{1.f, 2.f, 3.f};
auto created = device.create_immutable_buffer<float>(coefficients);
if (!created) throw std::runtime_error(created.error().describe());
auto coefficients_buffer = std::move(*created);
Kernel1D kernel = [coefficients_buffer](BufferWrite<float> output) {
    output.write(0u, coefficients_buffer->read(0u));
};
```

`ImmutableBuffer<T>` supports `size()`, `empty()`, host `download_at()`/`download()`,
read-only captures, and binding to `BufferRead<T>` parameters. Encoder copies
may use it as a source, and encoder downloads retain their normal asynchronous
semantics. It has no upload/write operations or conversion to `Buffer<T>` or
write-capable DSL arguments. Runtime also rejects writes through raw commands,
writable aliases and extension declarations. Native interop cannot export or
wrap immutable storage, including a lease declared as a native read, because
the lease would expose a writable address.

Immutability and compiler facts are separate policies. The default
`ImmutableBufferPolicy::bounded_facts` retains at most 64 KiB of semantic contents
per buffer; larger allocations retain no host fact mirror. Pass
`ImmutableBufferPolicy::opaque` as the second creation argument to retain no
compiler contents at any size, for example for a voxel arena. Both policies
keep the same write and native-interop restrictions. Opaque captures also remain
dynamic in CPU native-object specialization and can reuse code across payloads.

Retained contents can supply compile-time semantic facts to the shared IR
optimizer. Host/record/vector/matrix padding is excluded from those facts and canonicalized
to zero in retained-content uploads. Signed zero and NaN payload bits are retained.
Each entry independently admits facts under `CompileOptions::immutable_fact_bytes`
(64 KiB by default); buffers without admitted contents keep runtime reads.
Increasing that entry budget does not create host mirrors for opaque/large
storage. Formal buffers
bound after compilation supply no compile-time contents. Disabling `optimize_ir`
does not change immutability. Ordinary `Buffer<T>` and `UniformValue<T>` retain
their existing dynamic update behavior.

## Native ray tracing

Include `<runes/raytracing.hpp>` and link `Runes::RayTracing` plus the native
backend. `raytracing::create_device(compute)` obtains an optional extension of
the existing device; it does not create another GPU device or command queue.
`compute.capabilities().ray_tracing` reports whether the extension is available.
Vulkan and Metal provide native acceleration structures and compute ray queries.
Metal requires `RUNES_ENABLE_RAYTRACING`, macOS 12 or later and a device reporting
`supportsRaytracing`; ray kernels compile as MSL 2.4 on older systems and MSL 3.1
on macOS 14 or later to support native curves. Ordinary compute language
requirements and project versions are unchanged. Interpreter returns
`unsupported`. LLVM CPU implements the same extension with Embree when built
with `RUNES_ENABLE_RAYTRACING=ON`. Metal uses standard limits
below 2^28 primitives and 2^24 instances per native acceleration structure.

Vulkan and Metal split meshes, curves and instance lists into native structures
according to primitive, instance and buffer limits. Queries traverse all scene parts,
retain the nearest hit and restore the original instance and primitive indices.
Parts share vertex buffers and prototype curve records; uploads are prepared
one part at a time. Exceeding one structure's limit does not discard geometry.
Device memory exhaustion still reports an allocation error; this is not an
out-of-core residency mechanism.

Metal uses Tier 2 argument buffers for grouped queries and preserves the direct
binding path on Tier 1 devices. On Tier 1, an input requiring multiple native
parts returns an explicit unsupported diagnostic. Round curve partitions share
the uploaded control buffer; primitive offsets restore original segment IDs.

`Device::create_buffer<T>` accepts an optional `BufferUsage` argument after the
count or initial span. Mesh inputs must opt in to
`BufferUsage::acceleration_build_input`; ordinary buffer allocation is unchanged.

```cpp
auto rt = runes::raytracing::create_device(compute);
if (!rt) throw std::runtime_error(rt.error().describe());
auto vertices = compute.create_buffer<runes::float3>(
    vertex_span, runes::BufferUsage::acceleration_build_input);
auto indices = compute.create_buffer<std::uint32_t>(
    index_span, runes::BufferUsage::acceleration_build_input);
if (!vertices || !indices) throw std::runtime_error("mesh upload failed");
auto mesh = rt->create_mesh(*vertices, *indices);
if (!mesh) throw std::runtime_error(mesh.error().describe());
std::array instances{runes::raytracing::Instance{.mesh = *mesh}};
auto accel = rt->create_accel(instances);
if (!accel) throw std::runtime_error(accel.error().describe());
```

`create_mesh` consumes nonempty `Buffer<float3>` vertices and flat u32 indices
whose count is divisible by three. Every vertex must be finite and each index
must be in range; these buffer-content conditions are caller preconditions.
Runes validates buffer type, allocation usage, counts, limits and device
ownership without adding a GPU readback. Triangle geometry is opaque and
double-sided. Inputs describe one indexed triangle mesh, with no updates,
compaction or alpha testing.

`create_bspline_curves(controls, first_controls, normals)` creates cubic uniform
B-spline geometry. Each u32 segment index selects four consecutive `float4`
controls, with radius in W. Without normals it represents an uncapped round
tube; per-control `float3` normals select an oriented ribbon with Embree's
normal-oriented curve semantics. Radii must be nonnegative, all controls and
normals finite, and normals nonzero. GPU ribbon endpoint tangents and normals
must define a nondegenerate orientation. Input spans are copied during the
synchronous build and need not outlive it.

CPU uses Embree. Vulkan builds conservative AABBs and refines procedural
intersections using exact B-spline-to-Bezier conversion, interval subdivision
and a shared numeric solver. Metal requires macOS 14 for curves: round tubes
use native B-splines plus procedural companions for exit intersections, including
rays entering an open endpoint; ribbons use the same solver as Vulkan. Curves
are never expanded into triangle assets. Both closest and occlusion queries
accept mixed triangle/curve instances. `Hit.primitive_index` identifies the
input segment, and `Hit.barycentrics` contains `(u, 0)` for tubes or `(u, v)`
for ribbons, with both parameters in [0, 1]. Instance indices retain caller
ordering even when Metal expands a round curve into two native instances.

The procedural solver bounds parameter intervals to 1/4096 before refinement;
it accepts squared-radius and normal-plane residuals within 1e-5 relative to
radius, using a 1e-6 radius floor for numeric scaling. Ribbon position residuals
use the corresponding scale. Endpoint parameters have a 2e-6 rounding allowance.
Near tangencies, distance is ill-conditioned; native comparisons check the
surface residual as well as which root is returned.

`create_accel` consumes a nonempty span of `Instance` values, each containing a
mesh, column-major `float4x4 object_to_world` (identity by default), and an
eight-bit `mask` (255 by default). Transforms must be finite, affine and
invertible. `Hit.instance_index` is the input position; transforms preserve the
ray parameter even under nonuniform scaling. Both factories return expected
immutable handles after submitting to the device's default stream and waiting
for completion. Complete any preceding writes on other streams before calling
the factories. Later mesh-buffer writes do not update a built structure.

An `Accel` retains its meshes. Commands and captures retain the `Accel`, so
releasing host handles does not invalidate submitted queries. Mesh input buffers
can be released after their build completes; shading code must retain any
geometry buffers it still reads. Query reads participate in normal resource
dependency tracking. Across streams, explicitly pass events using the existing
stream/encoder wait API. Bind `Accel` to an `AccelRef` parameter, or capture it
with `accel->trace_closest(ray)` / `accel->occluded(ray)`; see
[ray-query DSL contracts](dsl.md#ray-queries).

## Compilation and binding

`Device::compile(kernel, CompileOptions{})` returns an expected typed
`ComputePipeline<Dimensions, ParameterTuple>`. Recording errors propagate from
`build_error()`. Kernel construction records and validates its independent
callable graph. Compilation lowers that graph according to
[`CompileOptions::call_policy`](dsl.md#call-policy), which defaults to `Auto`.
Explicit `ir_function()` inspection uses the generic `Inline` default.
An explicit `Callable::with_policy` overrides either default.
Captured resources must belong to the
compilation device; a foreign-device capture reports `invalid_binding`.
`CompileOptions::fast_math` defaults to false; native compilers include it in
their device-local cache keys. The interpreter
accepts the option but does not alter its execution for it.

The kernel fixes its block size during recording. Call `set_block_size(x, y, z)`
once at the top level of a compute kernel, omitting trailing unit dimensions.
Defaults are `{64,1,1}` for 1D, `{8,8,1}` for 2D and `{4,4,4}` for 3D.
The recorded and compiled handles expose `block_size()`. For tuning, compile
`kernel.with_block_size({16, 4, 1})` to create a separate variant without
re-running the recording lambda or changing the original kernel. Compilation
checks device limits and the concrete Metal pipeline's thread limit. Vulkan
creates the native specialization during compilation and may reuse a compatible
shader module across block sizes.

```cpp
Kernel2D fill = [](BufferWrite<std::uint32_t> output) {
    set_block_size(16, 4);
    const auto id = dispatch_id();
    output.write(id.y * dispatch_size().x + id.x, 1u);
};
auto pipeline = device.compile(fill);
if (!pipeline) return std::unexpected(pipeline.error());
return commands.dispatch((*pipeline)(output), DispatchSize::two(width, height));
```

Calling `pipeline(arguments...)` returns a `BoundKernel` with the checked
argument types declared by the kernel. The aliases `Shader1D<P...>`,
`Shader2D<P...>` and `Shader3D<P...>` accept those DSL parameter types directly.
[Dispatch values and binding groups](dsl.md#dispatch-values-and-binding-groups)
use a common binding order. Each value snapshot uses the canonical
`data_layout<T>()` including zeroed padding and four-byte boolean lanes.
Snapshots have no resource identity and create no resource dependencies.
Vulkan packs the entire value range into push constants if it fits the physical
device limit. Larger blocks share the dispatch metadata storage. Metal passes
up to 4096 bytes of metadata and values through `setBytes` and uses retained
storage above that limit. The interpreter and CPU consume the command snapshot.
Captures are retained by the typed pipeline and appended to those
bindings automatically. A fully captured kernel is bound with `pipeline()`.
The call retains handles; actual handle validity, dispatch shape and device
ownership are checked during recording/submission. `generated_source()` returns
a string view of interpreter IR or Metal MSL whose lifetime follows the
pipeline. Independent MSL emission is described in
[architecture](architecture.md#msl-lowering).

Native code caches use finalized IR and compilation options, including resource
descriptors but excluding captured handle identities. Captured immutable semantic
contents and specialization policy contribute to preparation identity. Ordinary
mutable resource contents do not become shared-compiler facts; backend-specific
guarded specialization may use a snapshot while retaining dynamic behavior. Each typed
pipeline retains its own capture bindings even when it shares compiled code
with another pipeline. Preparation cache identity includes structural IR and
optimization options; CPU object identity also includes semantic IR, normalized captured data and
target identity. See
[CPU cache details](backends.md#llvm-cpu-backend).

### Rebinding resource banks

Use explicit parameters for a fixed signature. For a variable bank of resources
captured by helpers during recording, enumerate the handles in a stable slot
order with `BindingTable::add`. An empty handle or `nullptr` reserves a missing
slot. `layout()` returns the first slot index for each allocation, or
`BindingTable::missing` for an absent slot. The layout records aliases without
including resource identities.

```cpp
BindingTable initial;
initial.add(scene.vertices);
initial.add(scene.normals);
auto result = device.compile(kernel, {.immutable_fact_bytes = 0});
if (!result) throw std::runtime_error(result.error().describe());
UnboundShader program{initial, std::move(*result)};

BindingTable next;
next.add(other.vertices);
next.add(other.normals);
auto shader = program.bind(next);
```

Every captured resource must be present. The unbound shader retains compiled
code and slot indices. Tables, recordings and bound shaders each own their
resources independently. `bind` returns another shader of the original type.
Detaching an empty shader or one specialized on immutable contents throws
`std::invalid_argument`. Rebinding also throws for different slot counts,
missing slots or alias patterns, incompatible captured types or access, or
resources belonging to a different device. A zero fact budget prevents
immutable specialization and CPU capture snapshots.

Only rebind recordings that have the same host control flow and embedded
constants. If caching unbound shaders, include the layout, all host values
that affect recording, the block size and compilation options in the key.
`device.program_library<Library>()` provides a default-constructed application
library shared by copies of the host device. Synchronize access to its contents
and avoid storing the owning device in the library.

## Command recording

`CommandEncoder` is move-only. Populate it, check operation results, and move it
into `Device::submit` or `Stream::submit`. Submission consumes the encoder;
empty or already-finished encoders are rejected. Do not record concurrently
into one encoder.

| Operation | Result | Meaning |
| --- | --- | --- |
| `dispatch(bound, DispatchSize)` | `expected<void, Error>` | Record a compute command with a logical invocation extent |
| `dispatch(bound, count)` | `expected<void, Error>` | 1D convenience for `DispatchSize::one(count)` |
| `copy(source, target, count, source_offset, target_offset)` | `expected<void, Error>` | Buffer copy; offsets default to zero |
| `upload(buffer, values, offset)` | `expected<void, Error>` | Copy a host span into command-owned storage immediately; offset defaults to zero |
| `update(uniform, value)` | `expected<void, Error>` | Record a snapshot of a uniform update |
| `upload(texture, pixels)` | `expected<void, Error>` | Record an entire texture upload |
| `download(buffer)` / `download(texture)` | `expected<Readback<T>, Error>` | Record full readback into owned storage |
| `present(swapchain, image)` | `expected<bool, Error>` | Record display or report temporary drawable absence |

Use `DispatchSize::one/two/three` to construct extents. Every dispatch/group
axis must be positive. For 1D kernels, y/z must be one; for 2D, z must be one.
Submission checks device group/shared-memory limits and partial-group support;
Metal also checks the concrete pipeline's maximum threads per group.

A prepared kernel containing a barrier inside a branch or loop additionally
requires `dispatch.axis % threadgroup.axis == 0` on every axis. This requirement
applies on every backend, even when `non_uniform_threadgroups` is true. Recording
rejects a partial group with `invalid_binding` before appending a command;
submission validates the requirement again. Round tails up to full groups
and mask resource accesses while all
lanes participate in synchronization. Existing partial-group behavior for
barrier-free kernels and kernels with only top-level barriers is unchanged.
The [DSL uniformity rules](dsl.md#simt-and-memory) describe which nested control
flow is accepted.

Copy ranges are checked without overflowing offset-plus-count arithmetic.
Partially overlapping in-place copies at different offsets are rejected;
identical ranges are permitted. A zero-count copy records no command. Upload
spans may be changed or released after successful recording because commands
own their snapshots.

The runtime tracks whole-resource read-after-write, write-after-read, and
write-after-write dependencies within each command list. Aliases within a
command are merged. This tracks all outstanding readers; it does not infer
cross-stream synchronization, texture subresources, or byte-range independence.

## Streams and events

Each device has a lazily created default stream and can create additional
streams. Each stream submits in queue order. Independently scheduled streams
must explicitly synchronize conflicting resource accesses.

| Operation | Result and behavior |
| --- | --- |
| `Device::default_stream()` / `create_stream()` | `expected<Stream, Error>` |
| `Device::submit(commands)` | `expected<Submission, Error>` on the default stream |
| `Stream::submit(commands)` | `expected<Submission, Error>` on that stream |
| `Stream::signal()` | `expected<Event, Error>` for an immutable completion point |
| `Stream::wait(event)` | `expected<Submission, Error>`; enqueue a wait without blocking the caller |
| `CommandEncoder::wait(event)` | `expected<void, Error>`; attach a dependency to the entire recorded submission |
| `Stream::synchronize()` | `expected<void, Error>`; host-wait for a new completion point |
| `Submission::event()` | `Event` associated with that submission |
| `Event::wait()` / `ready()` | Host wait returning `expected<void, Error>` / boolean poll |

To order two streams on the same device, obtain the producer submission's
`event()`, successfully enqueue `consumer_stream.wait(event)`, and then submit
consumer work on that stream. An event is a fixed point: later producer work
does not extend it. Reusing it preserves the same wait. Cross-device events and
empty events are rejected. If multiple host threads submit to one stream, use
host synchronization when the relative call order matters.

When recording consumer work, call `commands.wait(event)` for each producer and
submit that encoder once. These dependencies apply before **all** commands in
the batch, even when added after a dispatch or transfer; they are not barriers
between commands. Repeated waits on the same event are deduplicated. Recording
does not submit work or block the host. Device ownership is checked at submission,
and completed events remain dependencies so their failures reach the submission
and its readbacks. An encoder containing only waits is nonempty and can be
submitted; its dependencies also order the next work on that stream, matching
`Stream::wait`. `dependency_count()` counts resource edges between commands,
excluding these submission dependencies.

## Readback and synchronous access

`Readback<T>` owns its staging/result storage. `ready()` polls completion;
`wait()` returns `expected<vector<T>, Error>`. A readback with no submitted
command reports an error rather than blocking indefinitely. Rejected submissions
attach their failure to associated readbacks.

A readback recorded after a dispatch on the same encoder observes that
sequence's writes:

```cpp
// commands already contains a dispatch writing output; stream owns that device.
auto readback = commands.download(output);
if (!readback) { throw std::runtime_error(readback.error().describe()); }
auto submitted = stream.submit(std::move(commands));
if (!submitted) { throw std::runtime_error(submitted.error().describe()); }
auto values = readback->wait();
if (!values) { throw std::runtime_error(values.error().describe()); }
```

`Buffer::upload/download/upload_at/download_at`, `UniformValue::update/read`, and
`Texture2D::upload/download` are synchronous convenience APIs using the owner's
**default stream**. Buffer `upload` requires exactly the allocated element count;
use `upload_at(index, value)` and `download_at(index)` for one element, or command
transfers for partial ranges. The single-element helpers also transfer data and
wait for completion; they are not direct memory access. These helpers do not automatically wait
for independent streams. Wait for the relevant producer submission first,
enqueue its event on the default stream, or record the transfer on the original
stream. Avoid blocking transfer helpers from a completion callback.

Vulkan submission contexts keep a bounded pool of host-visible transfer buffers.
Each upload or readback reserves a separate buffer until the submission's GPU
work and host readback copies have completed. Retired contexts reuse compatible
capacity, with at most 16 buffers and 4 MiB retained per context; larger transfers
or exhausted pools allocate uncached storage. Transfer sizes and padding are
independent of cached capacity. This pool does not change cross-stream ordering
or the lifetime of user-visible buffers.

These synchronous data-access helpers are rejected inside a DSL recording
definition. Immutable host metadata, including buffer `size()/empty()` and
texture `width()/height()`, remains available there. Use the handle's `->`
syntax to record device operations; its reads return snapshots when executed
on the device, without a host transfer during recording.

## Completion and profiling

`Submission::wait()` returns `expected<void, Error>` and `ready()` polls it.
`wait_for(std::chrono::nanoseconds timeout)` waits for completion publication or
the timeout, waking as soon as completion is published. It returns a readiness
`bool`, including for failed work; call `wait()` or `profile()` to inspect the
result. Empty submissions return `false` immediately, and nonpositive timeouts
only poll readiness. Scheduling can delay the calling thread beyond the timeout.
`profile()` waits and returns `expected<SubmissionProfile, Error>`:

- `elapsed_ms`: host time from backend enqueue to final completion publication,
  including queue/dependency waits, excluding prior recording/validation.
- `gpu_ms`: optional whole-command-buffer GPU time. Metal includes transfers,
  compute and any render/display work. Interpreter reports no value.
- `dispatch_count` and `dependency_count` count compute dispatches and resource
  edges in this submission. A transfer can add edges. The scheduler narrows
  read/write parameters from expanded IR and merges aliases within a command.
  Atomics retain both effects. Two reads alone generate no dependency.
- `intervals` contains `{name, gpu_ms}` entries in command order. Use
  `commands.begin_interval("phase")` and `commands.end_interval()` around
  one or more commands, checking both results. Names can repeat. Ranges must
  have nonempty names, be disjoint and close before submission. Vulkan reuses
  timestamp query pools after completion. The list is empty when unavailable,
  including on Metal, CPU and Interpreter. Whole-submission timing is separate.

`on_complete(CompletionCallback)` returns `expected<void, Error>` for callback
registration. The callback receives `expected<SubmissionProfile, Error>`.
Registration with an invalid submission or empty callback fails. A valid
registration is notified at most once, including registration racing completion.
Already-complete submissions may invoke the callback synchronously during
registration; otherwise it runs on the thread publishing completion, such as a
CPU worker or Metal completion callback thread.

Callbacks must be short and non-blocking. Dispatch UI work to the UI thread and
capture state with a sufficient lifetime. Callback exceptions are isolated.
`wait()` guarantees work/readback completion, but does not guarantee that user
callbacks have returned. Code needing drained statistics callbacks must track
that separately. Execution/dependency errors are propagated through wait,
profile and callback results. Backend completion joining is specified in
[backend contracts](backends.md#completion-and-threading).

## Presentation

Presentation is a Runtime capability and does not require the Graphics module.
`NativeSurface` is an opaque tagged bridge for Cocoa, Win32, Xlib and Wayland.
The Vulkan [surface table](runtime.md#vulkan-surfaces) specifies the
handle, display connection and integer window-ID fields. Window creation,
input and view lifetime belong to the application. Keep the view alive and
attached while presenting, and serialize swapchain configuration and present
recording on its UI thread.

`Device::create_swapchain(surface, options)` returns `expected<Swapchain, Error>`.
`SwapchainOptions` defaults to 1x1 drawable pixels, VSync on, and three buffers.
Extents must be positive and the buffer count at least two; the Metal
implementation accepts two or three buffers and 1..16384 pixels per axis.
`resize(width, height)` and
`set_vsync(enabled)` return expected results. `options()` and `device_id()`
inspect the handle. Drawable sizes are pixels, not Cocoa points.

`commands.present(swapchain, image)` requires an open encoder, a valid swapchain
and a nonempty RGBA32F texture from the same device. A successful `true` means a
present command was recorded. A successful `false` means no drawable is
available: discard the frame's encoder and retry on a later UI tick. An error
is distinct from temporary absence. Recorded commands retain their acquired
drawable and input texture until completion.

Present declares a texture read in the same dependency graph as compute and
transfers. Metal samples the image into its native drawable; differing image
and drawable extents are allowed. There is no implicit host readback. A backend
without presentation returns `unsupported` for a valid request.

### Vulkan surfaces

Public headers contain no Win32, Xlib, Wayland or Vulkan native API types:

| SurfaceKind | NativeSurface fields |
| --- | --- |
| `win32_window` | `handle = HWND` |
| `xlib_window` | `display = Display*`, `window_id = X11 Window` |
| `wayland_surface` | `display = wl_display*`, `handle = wl_surface*` |
| `cocoa_view` | Metal view in `handle` |

The window/display connection must outlive its swapchain and retained commands.
The example adapter in `examples/platform/glfw_window.*` only owns the window and
translates handles. The backend owns surface negotiation, display conversion and
presentation; it does not require Graphics to be linked.

Acquisition uses timeout zero; `CommandEncoder::present` returns false when no image
is immediately available. Abandoned encoders return acquired images to the generation
for reuse. Acquired images survive resize until their commands retire. Out-of-date
and suboptimal generations are recreated; minimized windows skip work. Presentation
wait semaphores belong to swapchain images. Queue-family sharing is concurrent when
presentation uses a different family. VSync chooses FIFO; uncapped mode prefers
MAILBOX, then IMMEDIATE, then FIFO.

## Portable windows

`<runes/gui/window.hpp>` exposes only C++ types and `NativeSurface`. A Window creates
no graphics context, device or swapchain. Core/Runtime/backend consumers do not
import GUI or GLFW unless they request that component.

```cpp
runes::Window window{{.title = "Preview", .size = {640, 480}}};
// Keep window alive until its swapchains and submissions have been released.
while (!window.should_close()) {
    runes::Window::poll_events();
    if (window.key_pressed(runes::WindowKey::escape)) window.request_close();
    const auto pixels = window.framebuffer_size();
    // Resize the swapchain to drawable pixels; skip zero dimensions.
    // Record conversion and presentation through Runtime's normal command API.
}
```

Pass `window.surface()` to `Device::create_swapchain`. The application decides
how Escape and close requests affect rendering and file output. On macOS, GLFW
turns application Quit into close requests and returns control to the caller.

On Windows and Linux, CPU swapchains use the same `CommandEncoder::present`
path as GPU swapchains. `NativeSurface` carries an optional Runtime RHI
`PresentationTarget` implemented by GUI. CPU links no native window libraries;
GUI can be built without LLVM. A custom window adapter may supply its own target.

The CPU stream consumes the RGBA32F display texture in command order, quantizes
it to an independently owned opaque RGBA8 frame and hands it to GUI. Exposure,
tone mapping and sRGB conversion belong to the caller's display conversion.
Submission completion means the texture has been consumed and the frame handed
off; it does not wait for UI drawing. `Window::poll_events()` performs bilinear
scaling and native GDI, X11 or Wayland `wl_shm` painting, retaining the last
successful frame for resize/expose redraws. Creating a software presentation
target schedules an initial black frame so Wayland can map before compilation.

Reservations, queued frames and the retained frame share `buffer_count` capacity.
Closed, hidden, minimized or full targets return no reservation, so `present`
returns false. An abandoned encoder releases its reservation. Closing cancels
queued and late frames and destroys native presentation state on the UI thread
before the window. Compute and handoff errors reach Submission; native painting
errors are reported by event polling. macOS CPU presentation remains unsupported;
`native_graphics` and `gpu_timing` remain disabled and `vsync` is a best-effort hint.

### Window contract

- Create, access, move and destroy windows on the window thread: the main thread
  on macOS, and the thread of the first Window operation elsewhere. Access on
  another thread throws `logic_error`; destruction there terminates because
  destructors cannot throw.
- `poll_events()` is process-wide. Call once per UI iteration; it clears prior
  key-press flags, then pumps events for all windows. Key repeats are not new
  presses. With no windows it does not initialize GLFW.
- A close request marks state, retaining the native window until destruction.
  Release swapchains and pending presentation work before destroying Window.
- Multiple windows share window-system lifetime. Destroying one does not
  terminate the others. Moving retains the native handle; access to a moved-from
  object throws `logic_error`.
- `size()` and `resize()` use logical content dimensions. `framebuffer_size()`
  uses pixels and returns zero for closed, hidden or reported minimized windows.
  The window manager may constrain requested dimensions. Resize requests may
  settle asynchronously during event polling. Neither size
  determines the application's rendered image resolution. Wayland does not
  report minimization state; presentation may still report no drawable.
- Dimensions must be positive and fit native signed integers; titles cannot
  contain embedded null characters. Non-resizable windows reject resize.
- Linux can request `WindowPlatform::x11` or `wayland`. All live windows share
  one platform; incompatible or unavailable requests fail. `automatic` uses
  GLFW's platform selection.

Invalid options throw `invalid_argument`; initialization and creation failures
throw `runtime_error` with GLFW diagnostics. Device and swapchain operations
retain Runtime's existing `expected` contract.

This component owns GLFW initialization and termination. Applications already
managing GLFW or another GUI toolkit should retain their own windows and pass
`NativeSurface` directly to Runtime instead of mixing global GLFW ownership.

See [build and component setup](build.md#gui-component).

## Errors and diagnostics

`Error` contains `code`, `message`, `location`, `node_id`, and optionally
`generated_source`; `describe()` formats the diagnostic. Locations/IR node IDs
are populated where available, rather than guaranteed for every runtime error.

| Error code | Typical source |
| --- | --- |
| `invalid_program`, `type_mismatch`, `invalid_control_flow` | Malformed IR, incompatible operations, illegal recording/submission sequence |
| `invalid_binding` | Invalid handles, ownership/type mismatch, capability or range-contract failure |
| `out_of_bounds` | Buffer/array/index/texture access or copy range outside storage |
| `divergent_barrier` | Barrier control flow cannot be proven group-uniform, or an unsupported early exit may skip synchronization |
| `backend_unavailable` | Missing backend/device or invalid device operation |
| `compilation_failed` | Native source or pipeline compilation |
| `execution_failed` | Execution, dependency, conversion or native command failure |
| `unsupported` | Operation or capability absent from this implementation |

C++ constraints reject many type/access errors before runtime. Recording
errors appear in `build_error()`. Compile, command recording, submission,
registration and completion have their own expected results; success at an
earlier stage does not imply execution succeeded. Allocation and raw-handle
initialization exceptions remain part of the API as described above.
