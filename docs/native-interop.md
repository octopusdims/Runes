# Native buffer interop

[Manual index](README.md) · [API index](api.md#entry-headers)

Native interop is an optional same-process API for sharing whole `Buffer<float>` and `Buffer<std::uint32_t>` allocations with external **Metal** or **Vulkan** code: zero-copy buffer import/export, inline native compute callbacks inside a `CommandEncoder`, and timeline-signal handoffs in both directions.

Enable `-DRUNES_ENABLE_NATIVE_INTEROP=ON` alongside Metal or Vulkan, link `Runes::MetalInterop` or `Runes::VulkanInterop`, and include `<runes/interop/metal.hpp>` or `<runes/interop/vulkan.hpp>`. (`Runes::NativeInterop` / `<runes/interop/common.hpp>` has no native SDK headers; the Metal header is valid plain C++ using bridged `void *` pointers.)

## Opening a context and sharing buffers

Open an interop context on an existing Runes `Device` to borrow its exact native device and import/export buffers:

```cpp
// Vulkan example (Metal follows the same open / native_device / import / export shape):
#include <runes/interop/vulkan.hpp>

auto ctx = *runes::vulkan::interop::open(device);
auto dev_lease = runes::vulkan::interop::native_device(ctx);
// dev_lease exposes VkDevice, VkPhysicalDevice, queue_family(), instance(),
// get_instance_proc_addr(), get_device_proc_addr(), and memory_properties().

// Export an existing Runes buffer to get its VkBuffer + byte_extent without copying:
auto lease = *runes::vulkan::interop::export_buffer(ctx, runes_buf);
VkBuffer raw_vk_buf = lease.buffer();

// Reimport the same Runes buffer from its lease (preserves canonical state):
auto same_buf = *runes::vulkan::interop::reimport_buffer(ctx, lease);
```

Keep `dev_lease` and any `BufferLease<T>` alive for the duration of external use. Two separate Runes devices on the same physical GPU are distinct—resources cannot cross between them.

### Import rules

`import_buffer(ctx, descriptor)` wraps an existing native allocation without allocating, clearing, submitting, or waiting:

- **Metal (`BufferImport<T>`):** takes the device lease, bridged `id<MTLBuffer>`, logical element count, and optional allocator owner. Requires shared or private storage, default/tracked hazards, and non-aliasable storage. Heap-backed buffers require `HeapImportPolicy::retained_automatic` plus a retained allocator owner. Managed, memoryless, and placement-heap buffers are rejected.
- **Vulkan (`BufferImport<T>`):** takes the device lease, `VkBuffer`, logical count, `byte_extent` (`VkBufferCreateInfo::size`), usage/flags/sharing metadata, queue family info, and a required `allocation_owner` keeping the buffer, bound memory, and device alive. Requires `STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST` (plus `INDEX_BUFFER` for `uint32_t`) and zero create flags.
- **General limits:** whole scalar `float`/`uint32_t` buffers only (no sub-buffers, textures, sparse/protected memory, OS external-memory handles, or type reinterpretation). `ImmutableBuffer<T>` cannot be exported or imported (a native handle would expose writable memory). Importing the same live handle twice with identical metadata shares one canonical Runes state; conflicting metadata or re-importing a Runes-owned export as raw fails with `invalid_binding`.

## Recording native compute inside a Runes encoder

Splice raw Metal or Vulkan compute commands directly into a `CommandEncoder` so Runes tracks read/write hazards with neighboring Runes dispatches and transfers:

```cpp
const std::array uses{
    runes::interop::use(in_buf, runes::ResourceAccess::read),
    runes::interop::use(out_buf, runes::ResourceAccess::write),
};

// Callback executes when the submission is encoded (not during recording):
auto ok = runes::vulkan::interop::record_compute(
    ctx, encoder, uses,
    [pipeline, desc_set](const runes::vulkan::interop::ComputeContext &vk) -> std::expected<void, runes::Error> {
        // Bind native pipeline/descriptors and call vkCmdDispatch on vk.command_buffer.
        // Never submit, wait, reenter Runes, or keep vk.command_buffer after returning.
        return {};
    });
```

On Metal, the callback receives a borrowed `id<MTLComputeCommandEncoder>`. Declare every buffer accessed by the native shader (including indirect argument-buffer targets) and capture native pipelines/owners by value so they stay alive until GPU retirement.

## Two-way timeline synchronization (`export_signal` & `acquire`)

When external code submits work on its own queue/command buffer, synchronize explicitly with timeline signals and terminal status:

1. **External producer → Runes:** create a `runes::interop::ProducerStatus`, submit external work that writes the shared buffer and signals native point `E1`, and call `status.complete(result)` from its retirement callback only after GPU work has physically finished. Import `(E1, status)` via `SignalImport`.
2. **Acquire in Runes:** at the very start of an empty `CommandEncoder`, call `acquire(ctx, encoder, uses, signals)` listing the modified buffers and imported signals. Record Runes work, submit, and call `export_signal(ctx, submission)` to get a `SignalLease` (`RA`) without waiting on the host.
3. **Runes → external consumer:** submit external work waiting on `RA` (on Vulkan, wrap the `vkQueueSubmit` call inside `with_native_queue(ctx, callback)` so it shares Runes' queue mutex; on Metal, a separate `MTLCommandQueue` on the same device is fine). Keep `RA`, buffer leases, and external owners alive until retirement, then signal `E2` and complete `P2`.
4. **Back to Runes:** import `(E2, P2)` with `predecessors = {RA}` (so an earlier failure in `RA` cannot be lost), call `acquire` in the next encoder, queue further Runes work or readback, and wait once on the final submission.

Never signal, reset, or destroy a Runes-owned event/semaphore through an exported `SignalLease`, and never signal a native timeline point from the host while GPU work is still touching shared buffers.
