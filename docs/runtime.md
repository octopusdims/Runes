# Runtime reference

[Manual index](README.md) · [API index](api.md#runtime-symbols)

Include `<runes/runtime.hpp>` plus the backend header(s) you want (`interpreter.hpp`, `cpu.hpp`, `metal.hpp`, or `vulkan.hpp`).

## Devices and backends

Create a device directly or register compiled backends in a `Context`:

```cpp
runes::Context context;
context.register_backend("interpreter", [] {
    return std::expected<runes::Device, runes::Error>{runes::interpreter::create_device()};
});
context.register_backend("vulkan", [] { return runes::vulkan::create_device(); });

auto device = context.create_device("vulkan");
if (!device) { throw std::runtime_error{device.error().describe()}; }
```

- `interpreter::create_device()` returns `Device` directly; `cpu::create_device()`, `metal::create_device()`, and `vulkan::create_device()` return `std::expected<Device, Error>`.
- `Context` is a thread-safe registry of explicitly linked factories (no dynamic plugin loading).
- Inspect a device with `valid()`, `id()`, `name()`, and `capabilities()` (group limits, shared memory, partial groups, native graphics, presentation, GPU timing, ray tracing, texture tables).
- Every buffer, texture, uniform, sampler, pipeline, stream, and event belongs to one `Device` instance. Cross-device use fails with `ErrorCode::invalid_binding`.
- Resources are reference-counted handles: recorded commands and captured shaders retain their storage until in-flight work finishes, so dropping host handles after submission is safe.

## Buffers and immutable storage

| Factory on `Device` | Return type | Behavior |
| --- | --- | --- |
| `create_buffer<T>(count[, usage])` | `Buffer<T>` | Zero-initialized buffer (`T` is any non-bool primitive or `RUNES_STRUCT`) |
| `create_uninitialized_buffer<T>(count[, usage])` | `Buffer<T>` | Uninitialized allocation; write before reading |
| `create_buffer<T>(span<const T>[, usage])` | `expected<Buffer<T>, Error>` | Allocates and synchronously uploads initial data |
| `create_immutable_buffer<T>(span<const T>[, policy])` | `expected<ImmutableBuffer<T>, Error>` | Uploads and seals read-only storage |
| `create_uniform<T>(value)` | `UniformValue<T>` | Single-element constant buffer (primitives, `bool`, or `RUNES_STRUCT`) |

- Element counts must fit `uint32_t`. For `RUNES_STRUCT` types, uploads and downloads pack/unpack registered fields into Runes' canonical layout automatically.
- `ImmutableBuffer<T>` cannot be written, updated, or exported through native interop. By default (`ImmutableBufferPolicy::bounded_facts`), buffers up to 64 KiB keep a host semantic copy that the IR optimizer can use for constant/range folding. Pass `ImmutableBufferPolicy::opaque` to skip content specialization (useful for large lookup tables or when sharing pipelines across different payloads).

## Textures, mipmaps, and texture tables

`Texture2D<float4>` stores linear RGBA32F pixels. Pass a mip count to allocate a pyramid and `generate_mip_chain` to build area-filtered levels on the host:

```cpp
const auto mips = runes::generate_mip_chain(width, height, base_pixels);
auto tex = device.create_texture2d<float4>(width, height, static_cast<std::uint32_t>(mips.size()));
for (std::uint32_t level = 0; level < tex.mip_count(); ++level) {
    if (auto ok = tex.upload_level(level, mips[level]); !ok)
        throw std::runtime_error{ok.error().describe()};
}
auto sampler = device.create_sampler({
    .filter = runes::TextureFilter::linear,
    .address_u = runes::TextureAddressMode::repeat,
    .address_v = runes::TextureAddressMode::clamp_to_edge,
    .mip_filter = runes::TextureFilter::linear,
});
```

- `width(level)`, `height(level)`, `upload_level(level, span)`, and `download_level(level)` address individual mip levels. Plain `upload`/`download`, integer device `read`/`write`, and raster targets operate on level 0.
- `sample_level(sampler, uv, lod)` takes normalized UVs and an explicit floating-point LOD (clamped to allocated levels; `mip_filter = TextureFilter::linear` blends adjacent levels).

### Texture tables

A `TextureTable<float4>` captures a fixed, nonempty array of `Texture2D<float4>` handles (dimensions and mip counts may differ) so kernels or raster shaders can index textures per lane:

```cpp
const auto caps = device.texture_table_features();
if (caps.supported && caps.enabled && images.size() <= caps.max_count) {
    auto table = device.create_texture_table(images);
    // Inside a kernel or fragment shader capturing `*table`:
    // auto color = (*table)->sample_level_or(id, sampler, uv, lod, float4{});
}
```

- Use `sample_level_or(index, sampler, uv, lod, fallback)` whenever the per-lane index can exceed `table.size()`.
- Supported on Interpreter (reference), Vulkan (nonuniform sampled-image indexing), and Metal (Tier 2 argument buffers). Unsupported devices return `ErrorCode::unsupported`. Never write to or render into a texture while it is sampled through a table.

## Ray tracing

Include `<runes/raytracing.hpp>`, link `Runes::RayTracing`, and obtain the device extension with `raytracing::create_device(compute_device)`. Supported on Vulkan, Metal (macOS 12+; curves require macOS 14 / MSL 3.1), and LLVM CPU (Embree 4.4+).

```cpp
auto rt = runes::raytracing::create_device(device);
auto verts = device.create_buffer<runes::float3>(vertex_span, runes::BufferUsage::acceleration_build_input);
auto indices = device.create_buffer<std::uint32_t>(index_span, runes::BufferUsage::acceleration_build_input);
auto mesh = rt->create_mesh(*verts, *indices);
auto accel = rt->create_accel(std::array{runes::raytracing::Instance{.mesh = *mesh}});
```

- **Triangles:** `create_mesh(vertices, indices)` builds an immutable opaque double-sided triangle BLAS from `float3` vertices and `uint32_t` indices (created with `BufferUsage::acceleration_build_input`).
- **Cubic B-spline curves:** `create_bspline_curves(controls, first_controls[, normals])` builds uniform cubic B-spline segments from `float4` `(x, y, z, radius)` control points and segment start indices. Omit `normals` for uncapped round tubes; pass per-control `float3` normals for Embree-style oriented ribbons.
- **TLAS instances:** `create_accel(instances)` takes `Instance{.mesh, .object_to_world, .mask}` (column-major invertible affine `float4x4`, 8-bit visibility mask defaulting to `0xff`). Mixed triangle and curve instances work in the same TLAS.
- **Partitioning & lifetime:** Vulkan and Metal automatically partition oversized meshes, curves, and instance lists across native acceleration structures while preserving global `instance_index` and `primitive_index` values. Factories build synchronously on the default stream; `Accel` retains its meshes, and mesh input buffers can be freed once `create_mesh` returns (keep them only if shading code reads them).

## Compilation and rebinding

`device.compile(kernel, CompileOptions{})` returns `std::expected<ShaderND<P...>, Error>` (aliases `Shader1D<P...>`, `Shader2D<P...>`, `Shader3D<P...>`).

- `CompileOptions` controls `fast_math` (default `false`), `optimize_ir` (default `true`), `call_policy` (default `CallPolicy::Auto`), `immutable_fact_bytes` (default 64 KiB), specialization growth budgets, and an optional `CompilationDiagnostics *diagnostics` sink.
- Invoke `shader(args...)` to get a `BoundKernel`. Value arguments and `BindingGroup` fields are snapshotted immediately into canonical `data_layout<T>()` storage (Vulkan uses push constants when they fit; Metal uses `setBytes` up to 4 KiB).
- `shader.generated_source()` exposes generated IR (Interpreter), MSL (Metal), or validated SPIR-V assembly (Vulkan). The offline SPIR-V API also provides canonical disassembly by default.
- Recompiling a published DSL graph with matching options, capture identities and parameter mapping can reuse its in-memory prepared IR. External mutable graphs and raw IR bypass this device-local lookup. Inspect `CompilationDiagnostics::preparation_cache_hit` independently of the disk cache. Skipped preparation stages report no new work.

### Compute shader caches

A device retains recent programs after a pipeline wrapper is released. See [Compute program lifetime](architecture.md#compute-program-lifetime) for retention and capture rules. To reuse compiled code on a later run, give each backend a private, trusted directory. The files contain executable code.

```cpp
auto cpu = runes::cpu::create_device({.shader_cache = {.directory = "cache/cpu"}});
auto vk = runes::vulkan::create_device({.shader_cache = {.directory = "cache/vulkan"}});
auto metal = runes::metal::create_device({.shader_cache = {.directory = "cache/metal"}});
```

Each layer can hit or rebuild independently. The optimizer always starts with validated input. Its disk lookup runs after call lowering, so changes in call decisions and aliases enter the key. The key also covers the optimization policy, specialization budgets and immutable buffer facts. A hit restores source locations and types from the current request, validates the restored IR and skips the optimization passes. Device capability and binding checks still apply.

| Disk artifact | Diagnostic | Work skipped on a hit |
| --- | --- | --- |
| Optimized compute IR (`.rnir`) | `optimized_ir_cache_hit` | IR optimization on CPU, Vulkan and Metal |
| Vulkan compute (`.rnspv`) | `codegen_cache_hit` | SPIR-V generation, assembly and SPIRV-Tools validation |
| Metal compute (`.rnmsl`) | `codegen_cache_hit` | MSL source generation. The device still builds the Metal library. |

The intermediate caches work even if the driver cannot persist native pipelines. Use `optimized_ir_cache_lookup_ms` and `codegen_cache_lookup_ms` for key construction, lookup and restoration. On a hit the pass list is empty or the corresponding codegen timing is absent. Metal reports `msl_codegen_ms` separately from `msl_library_compile_ms`. Each measurement belongs to the current request.

| Backend | Native disk lookup | Work on a native hit |
| --- | --- | --- |
| CPU | Look up a checked LLVM object by target, ABI, options, IR and frozen data | Link into the current JIT, skipping lowering and optimization |
| Vulkan | Query driver keys with `VK_KHR_pipeline_binary` and `VK_KHR_maintenance5` | Create a pipeline from the saved binaries |
| Metal | Key a compute binary archive by device, OS, MSL, entry and compile options on macOS 11+ | Compile the MSL library and require an exact archive hit for the pipeline |

`CompilationDiagnostics::memory_cache_hit()` counts reuse of a complete executable. `disk_cache_hit()` reports verified native object or pipeline reuse. A memory hit skips the native disk lookup. Each disk lookup reports `true` for a hit, `false` for a miss and an empty optional when skipped. Unavailable storage, invalid entries or missing driver support fall back to ordinary compilation. These counters exclude opaque driver caches.

`ShaderCacheOptions::directory` defaults to empty. The old CPU `cache_directory` and Vulkan `pipeline_cache_directory` remain fallbacks. Set `max_bytes` to zero to disable all disk layers even when a fallback is set. The default soft budget is 256 MiB shared by all layers in each backend directory. Individual intermediate files are limited to 128 MiB. Writers publish complete files by rename and evict older entries in batches. Hits refresh timestamps at most once every ten minutes. Concurrent writers can temporarily exceed the budget. Version tags and checksums detect obsolete or damaged artifacts. Keep the directory private, as these checks cannot authenticate files from an untrusted source.

### Rebinding resource banks

When helpers capture a variable set of resources and you want to reuse one compiled shader across different scenes or buffer banks without recompiling, detach its captures with `BindingTable` and `UnboundShader`:

```cpp
BindingTable bank_a;
bank_a.add(scene_a.vertices);
bank_a.add(scene_a.normals);

// Disable immutable-fact specialization when detaching captures.
auto compiled = device.compile(kernel, {.immutable_fact_bytes = 0});
UnboundShader detached{bank_a, std::move(*compiled)};

BindingTable bank_b;
bank_b.add(scene_b.vertices);
bank_b.add(scene_b.normals);
auto shader_for_b = detached.bind(bank_b);
```

- Pass `nullptr` (or an empty handle) to `BindingTable::add` for an absent optional slot. `table.layout()` captures slot count, missing slots, and repeated-handle aliasing—include it in your own cache key alongside host recording switches and compile options.
- `device.program_library<MyCache>()` provides a thread-safe per-`Device` cache slot shared by copies of that `Device` handle (don't store the `Device` itself inside the cache to avoid reference cycles).

## Commands, streams, and events

`CommandEncoder` is move-only. Record dispatches and transfers, check each `std::expected`, and move the encoder into `device.submit(std::move(enc))` (default stream) or `stream.submit(std::move(enc))`:

| Encoder method | Purpose |
| --- | --- |
| `dispatch(bound_kernel, count_or_DispatchSize)` | Launch 1D/2D/3D compute work (logical extent; block shape comes from the kernel) |
| `copy(src, dst, count[, src_off, dst_off])` | Copy elements between buffers (partial overlapping in-place copies are rejected) |
| `upload(buf, span[, off])` / `upload(tex, span)` | Copy host data into command-owned storage immediately |
| `update(uniform, value)` | Queue a uniform value update in stream order |
| `download(buf)` / `download(tex)` | Queue an async transfer returning `Readback<T>` |
| `begin_interval("name")` / `end_interval()` | Mark disjoint GPU timing ranges (reported in `SubmissionProfile::intervals` on Vulkan) |
| `wait(event)` | Make the entire submission wait for an `Event` from another stream |
| `present(swapchain, tex)` | Present an RGBA32F texture (`false` means no drawable was ready—discard encoder and retry next tick) |

- Within one encoder, Runes tracks whole-resource read/write hazards automatically and inserts native barriers/fences.
- Across separate `Stream`s on the same device, order conflicting accesses explicitly via `Event`: grab `prod_sub.event()` (or `stream.signal()`), then call `consumer_stream.wait(ev)` or `consumer_encoder.wait(ev)`.

## Readback, completion, and profiling

- **Async readback:** `auto rb = encoder.download(buf);` followed by `stream.submit(...)` and `auto vec = rb->wait();` (poll with `rb->ready()`).
- **Synchronous helpers:** `buf.upload(...)`, `buf.download()`, `buf.upload_at(i, v)`, `buf.download_at(i)`, `uniform.update(v)`, `uniform.read()`, and `tex.upload/download()` run on the device's **default stream** and wait for completion. If a separate stream wrote the buffer, wait on its submission/event first.
- **Completion:** `Submission` provides `wait()`, `ready()`, `wait_for(timeout)`, `event()`, `profile()`, and `on_complete(callback)`. Keep completion callbacks short and nonblocking (dispatch UI work back to the UI thread). Note that `wait()` guarantees device work and readbacks are done, not that user callbacks have returned.
- **Profiling (`Submission::profile()`):**
  - `elapsed_ms` — host wall time from enqueue to completion.
  - `gpu_ms` — optional whole-command-buffer GPU duration (Metal & Vulkan; absent on Interpreter/CPU).
  - `dispatch_count`, `dependency_count` — compute dispatches and inferred intra-submission resource edges.
  - `intervals` — `{name, gpu_ms}` entries recorded with `begin_interval`/`end_interval` (Vulkan).

### Per-dispatch profiling

Set `RUNES_KERNEL_PROFILE=1` before creating a device. This switch is read once per process. Set `RUNES_PROFILE_RUN` to a distinct run identifier when comparing captures. Each `SubmissionProfile::kernels` entry carries its command index, dispatch dimensions, threadgroup size, static binding access counts, private and shared IR allocation sizes, and a label of the form `run/s<submission>/d<dispatch>/<kernel_id>`. Match the final component to `CompilationDiagnostics::kernel_id`. A kernel may occur more than once in a single command list.

| Backend | Per-dispatch measurement |
| --- | --- |
| Vulkan | GPU timestamps at dispatch boundaries. Existing named ranges remain available. |
| Metal | Compute pass boundaries when the device exposes a timestamp counter set and stage sampling. Calibration spans the submission. |
| LLVM CPU | Host steady clock around command execution. Queue and dependency waits are reported once per submission. |

Absent measurements stay empty. Whole-command-buffer time can include barriers, transfers and gaps. Keep profiling off for performance comparisons because additional timestamps, labels and queries can alter execution.

For Vulkan, setting `RUNES_VULKAN_PIPELINE_STATS=1` together with kernel profiling requests [pipeline executable statistics](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPipelineExecutableStatisticsKHR.html). Call `runes::vulkan::executable_statistics(device)` while the compute pipelines are still alive. The driver determines the available names and formats. A supported statistics run bypasses native pipeline binary reuse to build a fresh executable with statistics enabled. IR and SPIR-V cache entries remain usable. Register counts and static allocations describe the compiled program. Measuring memory traffic requires a device counter or vendor capture.

On macOS, set `MTL_CAPTURE_ENABLED=1` and `RUNES_METAL_CAPTURE_PATH` to an unused absolute path ending in `.gputrace` for direct Xcode capture. Kernel profiling must also be enabled. The capture runs for the lifetime of the device. Keep captured workloads small.

### Vulkan startup

Compute-only clients may pass `.enable_presentation = false` when creating a device. This skips surface and swapchain discovery. Clients that need a window should keep the default. Validation or debug labels still require instance extension discovery. Physical acceleration structure limits are fetched once at first use.

`runes::vulkan::initialization_timings(device)` returns a sequence of non-overlapping host durations in milliseconds. Keep an outer timer around device creation to account for wrapping and return costs. The pipeline cache stage covers capability setup. Loading an individual native pipeline belongs to compilation.

## Presentation and portable windows

Swapchain presentation lives in Runtime (no `Runes::Graphics` needed).

### Using `Runes::GUI` (recommended)

Enable `RUNES_ENABLE_GUI=ON`, link `Runes::GUI`, and include `<runes/gui/window.hpp>`:

```cpp
runes::Window window{{.title = "Preview", .size = {640, 480}}};
auto fb = window.framebuffer_size();
auto swapchain = device.create_swapchain(
    window.surface(), {.width = fb.width, .height = fb.height, .vsync = true});

while (!window.should_close()) {
    runes::Window::poll_events();
    if (window.key_pressed(runes::WindowKey::escape)) window.request_close();
    // resize swapchain when framebuffer_size() changes, dispatch compute, call encoder.present(...)
}
```

- Works on **Vulkan**, **Metal**, and **LLVM CPU** (Windows GDI / Linux X11 & Wayland software frames via `Window::poll_events()`).
- Keep all `Window` operations and destruction on the window thread (main thread on macOS), and release swapchains and pending submissions before destroying the `Window`.
- Because `Runes::GUI` manages GLFW lifecycle internally, apps that already own GLFW or another toolkit should build a `NativeSurface` directly instead of linking `Runes::GUI`.

### Manual `NativeSurface` bridge

Public headers expose no Win32, X11, Wayland, or AppKit types:

| `SurfaceKind` | `NativeSurface` fields |
| --- | --- |
| `win32_window` | `handle = HWND` |
| `xlib_window` | `display = Display *`, `window_id = X11 Window` |
| `wayland_surface` | `display = wl_display *`, `handle = wl_surface *` |
| `cocoa_view` | `handle = NSView *` (Metal-backed view) |

`Swapchain::resize(w, h)` and `Swapchain::set_vsync(bool)` take pixel extents (not Cocoa points). On Vulkan, `vsync = true` selects `FIFO`; `vsync = false` prefers `MAILBOX`, then `IMMEDIATE`, then `FIFO`.

## Optional native compute

### Feature discovery

Include `<runes/runtime/compute_features.hpp>` and call `query_compute_features(device)`. Each `ComputeFeature` reports four booleans (`known`, `supported`, `enabled`, `lowered`). On Vulkan, pass `vulkan::DeviceOptions{.enable_optional_compute_features = true}` to enable supported optional extensions (FP32 buffer atomics, cooperative matrix prerequisites, etc.); default device creation leaves them off.

### FP32 buffer atomics

Compute shaders can call `atomic_fetch_add(index, value)` on `BufferReadWrite<float>`.
- Interpreter and LLVM CPU always support it.
- Vulkan requires `VK_EXT_shader_atomic_float` (`shaderBufferFloat32AtomicAdd`) with `enable_optional_compute_features = true`.
- Metal requires macOS 13+ on Apple7+ GPUs (emits MSL 3.0 `device atomic_float` only for kernels using it).
- Unsupported GPU devices fail compilation with `ErrorCode::unsupported` (no hidden CAS emulation).

### Prepared cooperative matrix multiplication

Include `<runes/runtime/cooperative_matmul.hpp>` for hardware-accelerated FP16×FP16 → FP32 matrix multiplication:

```cpp
auto matmul = runes::prepare_cooperative_matmul(device, {.m = m, .n = n, .k = k});
if (!matmul) { /* fall back to a portable compute kernel */ }
auto ok = matmul->encode(encoder, packed_a, packed_b, output_c);
```

- `packed_a` (`M×K`) and `packed_b` (`K×N`) are row-major `Buffer<uint32_t>` packing two IEEE FP16 elements per word (low half first); `output_c` (`M×N`) is a row-major `Buffer<float>` overwritten with the product.
- Dimensions must be complete tiles for the selected native mode: Vulkan uses an enumerated `SPV_KHR_cooperative_matrix` subgroup mode; Metal uses `mpp::tensor_ops::matmul2d` (16×16×16 on Metal 4 / macOS 26+) or 8×8×8 SIMD-group matrix ops on older Apple GPUs.
- Inspect `matmul->selection()` (backend, tile size, subgroup width, dispatch count) and `matmul->generated_source()`. Unsupported devices or unaligned shapes return an error so the caller can choose its own fallback.

## Errors and diagnostics

`Error` holds `code`, `message`, optional `location`, `node_id`, and `generated_source`; call `error.describe()` to format it.

| `ErrorCode` | Typical cause |
| --- | --- |
| `invalid_program`, `type_mismatch`, `invalid_control_flow` | Malformed IR, mismatched types, invalid loop/encoder state |
| `invalid_binding` | Null/foreign-device handle, bad host index, capability or dispatch-shape violation |
| `out_of_bounds` | Out-of-range buffer, array, texture, or copy access |
| `divergent_barrier` | Barrier or subgroup collective inside non-uniform control flow or with early kernel return |
| `backend_unavailable` | Unregistered backend or missing GPU device |
| `compilation_failed` | Native MSL, SPIR-V, or LLVM compilation failure |
| `execution_failed` | Runtime execution, transfer, or dependency error |
| `unsupported` | Feature absent on the selected backend/device |
