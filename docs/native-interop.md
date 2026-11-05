# Native buffer interop

Native interop is an optional, expert-facing same-process API for sharing whole
scalar `Buffer<float>` and `Buffer<std::uint32_t>` allocations with Metal or
Vulkan. It provides retained native leases, checked import/export, compute
recording callbacks, and explicit native timeline handoffs. It does not provide
automatic derivatives or framework adapters.

Enable `RUNES_ENABLE_NATIVE_INTEROP` and the desired native backend. Use the
`Runes::MetalInterop` or `Runes::VulkanInterop` component/target and include
`<runes/interop/metal.hpp>` or `<runes/interop/vulkan.hpp>`. The common
`Runes::NativeInterop` target and `<runes/interop/common.hpp>` contain no native
SDK types. The Vulkan opt-in header includes Vulkan headers without defining
loader/platform macros. The Metal header is valid in plain C++; its `void*`
addresses denote the explicitly documented Objective-C protocols.

This page describes the implementation contract. Backend test results,
installation checks, and graphics regression measurements are recorded
separately; API availability alone is not native acceptance or a performance
claim.

## Device identity and retained buffers

Open `runes::metal::interop::Context` or
`runes::vulkan::interop::Context` with `open(device)`, then obtain a
`NativeDeviceLease` with `native_device(context)`. Contexts and leases retain the
exact Runes device. Reopening a context on that same device is valid; creating a
second Runes device for the same physical GPU does not make its resources
interchangeable.

The Metal device lease exposes a borrowed `id<MTLDevice>` through `device()`.
The Vulkan lease exposes `VkDevice`, `VkPhysicalDevice`, the selected
`queue_family()`, `get_device_proc_addr()`, and `memory_properties()`.
Vulkan interop uses the Runes-created logical device and selected queue family;
it does not adopt another logical device. Empty inspection methods return
null/zero. Keep the lease alive throughout native use.

Create a backend `BufferImport<T>` descriptor and call
`import_buffer(context, descriptor)`. Import never allocates replacement GPU
storage, clears bytes, submits, waits, or reads data back. Descriptor/registry
storage can allocate on the host. The imported buffer retains its native object
and the required external owner. Extra native bytes beyond the logical element
count are outside the Runes buffer and remain untouched.

Metal descriptors contain the device lease, a bridged `id<MTLBuffer>`, logical
count, and an optional allocator owner. Import strongly retains the Metal
object. The buffer must belong to the exact native device, have sufficient
length, use shared/private storage and default/tracked hazards, and have no
heap by default. `HeapImportPolicy::retained_automatic` explicitly opts into a
tracked automatic heap allocation with a mandatory retained allocator owner.
The resource must not be aliasable, and the owner must prevent the allocator
from freeing, recycling or making it aliasable throughout all live leases and
in-flight commands. Placement heaps and untracked/aliasable resources remain
unsupported. Interop uses and exports revalidate the resource policy; callers
must not mutate native allocation metadata behind a live imported buffer.
Managed and memoryless resources remain unsupported.

Vulkan descriptors contain the device lease, `VkBuffer`, logical count, native
`byte_extent`, usage/flags/sharing metadata, queue families/current family, and
a required `allocation_owner`. That owner must retain the buffer, bound memory,
and native device. `byte_extent` is the `VkBufferCreateInfo::size`, not the memory
block size. The implementation requires storage, transfer-source,
transfer-destination usage, plus index-buffer usage for u32 imports; zero create flags; sufficient
extent within the device storage-buffer limit; and ownership/access by the
selected family. The descriptor is a caller declaration: Vulkan cannot recover
the parent logical device or all creation/binding facts from an arbitrary raw
buffer handle. Never pass a foreign-device handle to probe whether it is valid.

The device lease exposes the retained `instance()` and
`get_instance_proc_addr()` for initializing an external dynamic dispatcher.
It does not transfer instance/device ownership. External libraries must avoid
conflicting global function symbols and dispatch with the correct device on
every calling thread, including asynchronous destruction.

Both element counts and addressable shapes obey the existing checked u32
limits. Empty logical buffers still require a real nonzero native allocation.
Sub-buffer imports, element-type reinterpretation, distinct handles aliasing
the same memory, sparse/protected resources, foreign queue-family transfers,
OS external-memory handles, mapped host access, and native images/textures are
unsupported. Tensor views may share one canonical imported buffer normally.

`export_buffer(context, buffer)` returns a typed `BufferLease<T>` exposing the
same native handle, `count()`, `byte_extent()`, and `device_id()`.
`reimport_buffer(context, lease)` preserves the original Runes resource state.
Export is a lifetime operation; it does not synchronize external access.
Immutable buffer storage cannot be exported, wrapped, or declared for native
use, even with read-only access: a native lease would expose a writable address.
Identical live imports of one native handle share one canonical state.
Conflicting metadata, type, or allocator ownership is rejected. Raw import of
a live handle already registered as a Runes-owned export is rejected; reimport
its lease instead. Unannounced raw aliases remain a caller contract violation.

The per-device registry is lazy and holds weak resource references plus
primitive descriptor keys. Owner identity is compared against the retained
owner on a locked live resource; the registry must not itself retain an owner
or its custom-deleter control block. Expired generations can be pruned during
interop operations. There is no global registry or ordinary-allocation scan.

## Native compute inside an encoder

Create resource declarations with
`runes::interop::use(buffer, runes::ResourceAccess::read/write/read_write)`, then pass their
span and a retained callback to `record_compute(context, encoder, uses, callback)`.
Duplicate declarations of the same resource merge into one combined access.
Runes tracks hazards between this extension and ordinary compute/transfer work.

The callback runs when the submission is encoded, not when it is recorded.
Metal supplies a borrowed `id<MTLComputeCommandEncoder>`; Vulkan supplies a
borrowed command buffer, logical device, and device procedure loader. Bind the
native compute pipeline/descriptors and dispatch. Declare every accessed
buffer, including indirect argument-buffer references, and capture every
pipeline/descriptor/native owner by a retained value. Do not end or submit the
parent command buffer, wait, reenter Runes, record graphics/transfers, retain
borrowed encoder handles, or access undeclared resources. A callback error or
ordinary exception prevents native submission of that command list.

Commands retain callbacks and resources through native retirement. This path
does not prove synchronization with a separately submitted external producer;
use explicit signal import and acquire for that handoff.

## Native points and terminal status

Native timeline reachability and successful values are separate facts.
`export_signal(context, submission)` returns a retained `SignalLease` for a
Runes submission, including its full completion dependencies. A pending
submission can be exported; a known failed submission returns its error.
Never signal, reset, or destroy a Runes-owned event/semaphore through its lease.

For external work, create `runes::interop::ProducerStatus`, arrange for its
completion handler to call `complete(result)` only after the producer has
physically retired, then import its native point with `SignalImport`. This
descriptor carries the exact device lease, nonzero monotonic native value,
terminal status, native owner, and predecessor `SignalLease` objects. Metal
strongly retains its shared event. Vulkan requires an owner retaining its
timeline semaphore and device. Foreign work must already be submitted before
its point is imported, and declared predecessors must match its native waits.
Metal shared events can report a nil `device`, because they synchronize across
devices. The context lease and completion device identity still bind the imported
point to one Runes device; a nonnil event device must match that native device.

`ProducerStatus` copies share one single-assignment state. Empty and duplicate
completion calls return errors; concurrent first claims admit exactly one
completion. `complete` does not submit or wait. Completion callbacks may run
inline or on a backend completion thread and must remain short/nonblocking.
`SignalLease::on_complete` observes the joined status, not just the native value.
No GPU timing is synthesized for imported work.

All distinct terminal dependencies are retained even when they refer to the
same native timeline point. In particular, an external consumer that reports
its own success must still list its Runes producer as a predecessor. Otherwise
an earlier producer failure could be lost after the native point became
reachable. The API cannot inspect foreign shaders, waits, or retirement logic
to infer missing dependencies.

A timeout or downstream signal does not prove retirement. On a controlled
logical failure where the device can continue, reach the promised native point
only after the producer has stopped accessing resources, and report failure
through its terminal status. Never host-signal early to unblock still-running
work. A never-retiring producer or cyclic/unsignaled dependency is a protocol
violation and can retain resources indefinitely.

## Acquire and two-way ordering

Call `acquire(context, encoder, uses, signals)` exactly once at the start of an
otherwise empty, open encoder. It requires at least one signal; a zero-buffer
wait-only acquire is valid. Declare every buffer whose external accesses must
be handed back. The acquire conservatively marks them read/write, stages all
waits and the marker, and publishes the whole list atomically. Descriptor or
validation failure leaves the encoder unchanged. Known terminal failure is
checked again at submission; a failure still pending then joins the final
submission status.

Vulkan acquire resets only provisional resource history. Native timeline waits
supply external visibility, subsequent Runes operations establish new history,
and only successful queue submission publishes that history. No queue-family
transfer is inserted. Metal uses event waits plus its existing fence protocol.

An actual two-way sequence is:

1. Submit an external producer that writes an imported buffer, then signals
   point E1. Its retirement handler completes status P1.
2. Import E1/P1, acquire it in encoder A, record Runes work, and submit A.
   Export A's native signal RA without a host wait.
3. Submit an external consumer waiting on RA. Retain RA, the buffer lease, and
   all external owners until it retires. It signals E2 and completes P2.
4. Import E2/P2 with `predecessors={RA}`, acquire it in encoder B, and record
   further Runes work plus any explicit final readback. Wait once on B and
   inspect its status before using the values.

Metal may use a separate command queue from the retained exact device.
Vulkan external submissions must use `with_native_queue(context, callback)`;
it holds the same native queue mutex as Runes. The callback makes one prompt
native submission call and returns its `VkResult`. It must not record command
buffers, wait, reenter Runes, or retain/use the queue later. Prepare all ownership
and host storage before submission; a callback that submits successfully and
then throws violates this contract. The helper cannot infer foreign resource
retirement or create a terminal status on the caller's behalf.

## Error and allocation boundary

Descriptor, identity, and alias conflicts use `invalid_binding`; excluded modes
use `unsupported`; ordinary native/callback failures use `execution_failed`.
The existing Runtime does not promise recovery from process-wide allocator
exhaustion. Interop preserves that boundary: `std::bad_alloc` can propagate, and
an allocation failure during terminal completion publication/join registration
must not be treated as a recoverable expected-error or retried completion.
Acquire performs its host allocations before encoder publication, so a staging
exception leaves the caller's encoder unchanged; this is a local transaction,
not a universal no-allocation or OOM-recovery guarantee.

This buffer contract does not cover hardware texture derivative rules, image
layout interoperability, rendering visibility, stochastic estimators, or a
general differentiable renderer. Explicit image adapters and mathematical
derivative rules require their own API and validation.
