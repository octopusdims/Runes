# Backends

[Manual index](README.md) · [Architecture](architecture.md) · [Runtime](runtime.md)

## Capability matrix

| Feature | Interpreter | LLVM CPU | Metal | Vulkan |
| --- | --- | --- | --- | --- |
| Compute execution | Deterministic host evaluator | LLVM 22 ORC JIT (SIMD + scalar) | Runtime MSL | Native SPIR-V 1.3 |
| Retained `CallPolicy::Preserve` | IR call frames | Internal `noinline` LLVM fn | `noinline` MSL helper | `OpFunction` (`DontInline`) |
| Streams & events | Worker thread FIFO | Shared worker pool | `MTLSharedEvent` timeline | Per-stream timeline semaphores |
| Partial groups (no nested barriers) | Active lanes | Barrier-separated segments | Device-dependent | Barrier-separated segments |
| Uniform nested barriers | Per-lane continuation | Resumable native entry | Native MSL control flow | Native SPIR-V control flow |
| Raster (`Runes::Graphics`) | Unsupported | Unsupported | Metal render pipeline | Dynamic rendering |
| Ray tracing (`Runes::RayTracing`) | Unsupported | Embree 4.4+ (triangles & curves) | macOS 12+ (curves: macOS 14+) | Vulkan RT query (triangles & curves) |
| Presentation / swapchain | Unsupported | Windows/Linux software via `Runes::GUI` | Cocoa (`CAMetalLayer`) | Win32, X11, Wayland |
| GPU timestamps | No | No | Whole command buffer | Whole command buffer + intervals |
| Compute reuse | Prepared layouts and barrier segments | Recent JIT programs or opt-in disk objects | Recent native programs | Recent native variants and optional disk binaries |

`Device::capabilities()` reports exact limits for the active device. Uniform nested barriers and `subgroup_sum` require full threadgroups (`dispatch % block == 0`) on all four backends.

## Compute Callables (`CallPolicy`)

All four backends support `CallPolicy::Preserve` for compute helpers without barriers, shared/private arrays, tile/subgroup operations, dispatch builtins or autodiff. A helper with a simple return needs no early-exit flag. With IR optimization enabled, the compiler can also [remove fields forwarded unchanged](architecture.md) from a retained helper's calling convention.

`CallPolicy::Auto` prioritizes execution time. Its runtime default keeps calls inline on the four backends. Opt in per compile to compare a narrower profile against explicit `Inline` and `Preserve` on the same device.

```cpp
auto trial = device.compile(kernel, {.experimental_auto_preserve = true});
```

The trial considers leaf helpers with at least eight source call sites and 64 operations (statements plus nonconstant, nonlocal expressions). It accepts one FP32 input and one FP32 result, scalar addition, multiplication, less-than comparisons and conditionals. Captures, nested calls, literal arguments, disabled IR optimization and fast math keep the inline path. Explicit policies take precedence. The selected profile participates in preparation cache identity.

Offline `ir::lower_entry` and `compiler::prepare_entry` retain their broader sharing heuristic for exploration. Set `auto_profile` to `ir::AutoCallProfile::scalar_arithmetic` for the trial or `ir::AutoCallProfile::inline_only` for the runtime baseline. Compare runtime IR and execution separately from offline code size using the [policy benchmark](examples.md).

## Interpreter

`src/backends/interpreter` runs validated IR directly on the host with deterministic z/y/x group and lane traversal:

- **Checks:** out-of-bounds buffer/array/texture accesses are caught in every build; Debug builds also catch integer div/mod by zero, signed overflow, out-of-range float-to-int casts, non-finite sample coordinates, and divergent barrier rendezvous. A per-lane counter stops loops after 1,000,000 accumulated iterations.
- **Barriers:** top-level barriers split execution into statement segments; nested barriers keep a per-lane continuation stack and resume all lanes in lockstep between barriers.
- **Streams:** each `Stream` owns a FIFO worker thread; commands execute serially so intra-list dependencies are satisfied automatically.
- **Debugging:** `interpreter::create_debug_device(trace)` attaches single-lane execution tracing (`Runes::Debug`).

## LLVM CPU

Link `Runes::CPU` and include `<runes/backends/cpu.hpp>`:

```cpp
auto device = runes::cpu::create_device({
    .worker_threads = 0, // 0 = hardware concurrency
    .shader_cache = {.directory = "out/runes-cpu-cache"},
});
```

### Compilation and SIMD selection

- Lowered to LLVM IR, optimized at `-O3`, and JIT-compiled with LLVM ORC. `CompileOptions::fast_math` defaults to `false`; strict `sqrt`, `floor`, and `fma` keep IEEE semantics.
- **Automatic SIMD width:** barrier-free kernels without private arrays lower to masked SIMD matching the host ISA (**16** on AVX-512, **8** on AVX2, **4** on SSE2/NEON, **1** otherwise). Kernels using shared memory, private arrays, barriers, or full-group collectives use the scalar scheduler (private arrays ≤4 KiB per lane stay on the native stack; larger arrays and barrier-spanning state use reusable worker scratch). Check `CompilationDiagnostics::cpu_selected_vector_width` vs `cpu_effective_vector_width` to inspect the choice.
- **On-disk object cache:** keyed by SHA-256 of semantic IR, normalized immutable captures, target features, LLVM version, and compiler options. Verified hits skip lowering and LLVM optimization. Only point `shader_cache.directory` at a directory you control, since it stores native machine code.

### CPU ray tracing and presentation

- **Ray tracing (Embree 4.4+):** builds triangle and cubic B-spline BLAS/TLAS scenes with robust traversal. Scalar kernels call `rtcIntersect1`/`rtcOccluded1`; SIMD kernels use SoA packet queries (`rtcIntersect4/8/16`) matching the active width. Use finite ray-origin offsets rather than relying on exact `t = 0` self-intersections.
- **Software presentation:** on Windows and Linux, `Swapchain` quantizes the RGBA32F display texture to RGBA8 and hands frames to `Runes::GUI` (GDI / X11 / Wayland `wl_shm`) with zero window-library dependency in `Runes::CPU`.

## Metal

`src/backends/metal` compiles MSL at runtime into device-local `MTLComputePipelineState` / `MTLRenderPipelineState` objects.

### Strict math and codegen behavior

- **Safe algebra:** on macOS 15+, strict compiles select `MTLMathModeSafe` with default fast math functions (explicit `fast_math = true` switches to Fast algebra). Strict `exp`/`exp2` guard NaN/±Inf inputs and `atan2(±0, ±0)` matches IEEE signs.
- **Strict float comparisons:** because Metal predicates can flush subnormals even under Safe algebra, strict float comparisons and float-to-bool casts use integer bit ordering (`+0 == -0`, subnormals nonzero, ordered NaN comparisons false).
- **Threadgroup booleans:** stored as unsigned integer words with explicit conversions on read/write to avoid lost mask updates in native threadgroup boolean storage.
- **Private arrays** use explicit zero-fill loops with auto-unrolling disabled. Dynamic scalar float loads use a `volatile` temporary. When an earlier statement may have written the array, Metal codegen keeps a loop with such a load in the kernel. This avoids losing stored interval endpoints through a helper's array reference on Apple M4. Other eligible loops can still use separate helpers.

### Resource binding, streams, and presentation

- **Aliasing & argument buffers:** independent bindings use direct MSL slots; overlapping buffer bindings lazily compile a Tier 2 argument-buffer variant (cached by alias pattern, not addresses). Aliased read/write textures emit `fence()` after stores.
- **Texture tables:** require Tier 2 argument buffers (up to Apple's 1M textures/stage argument-buffer limit).
- **Streams & swapchain:** each stream owns an `MTLCommandQueue` and `MTLSharedEvent` timeline; intra-list hazards lower to Metal fences. Swapchains wrap `CAMetalLayer` (BGRA8Unorm conversion from RGBA32F, 2–3 buffers, main-thread configuration, non-blocking drawable timeout returning `present == false` when busy).

## Vulkan

Link `Runes::Vulkan` and include `<runes/backends/vulkan.hpp>`:

```cpp
auto device = runes::vulkan::create_device({
    .device_index = std::nullopt, // auto-prefers discrete GPUs
    .validation = false,
    .enable_optional_compute_features = false,
});
```

### Requirements and SPIR-V codegen

- Requires **Vulkan 1.3** with `timelineSemaphore`, `synchronization2`, `dynamicRendering`, and `maintenance4` (`LocalSizeId`), plus a graphics/compute queue family. Loaded dynamically via `volk` with allocations managed by VMA.
- `Runes::CodegenSPIRV` (`codegen::compile_spirv`) builds and validates SPIR-V 1.3 modules via SPIRV-Tools independently of Runtime.
- **Layouts & sets:** buffers, uniforms, metadata, and pulled vertices use word-addressed storage buffers matching Runes' canonical host layout. Compute and vertex stages bind descriptor set 0; fragment binds set 1.
- **Strict math & lowering:** strict FP32 modules declare `SignedZeroInfNanPreserve` (failing with `unsupported` if the GPU cannot provide it), use integer bit ordering for strict float comparisons, guard `exp`/`exp2` NaNs/infinities, and use a degree-15 range-reduced polynomial for strict `acos`.
- **Small branch lowering & immutable locals:** single-local pure branches (≤16 ops/arm) lower directly to `OpSelect`. Write-once initialized locals in barrier-free (or nested-barrier-only) entries bind directly to SPIR-V SSA IDs instead of `OpVariable Function` storage (toggle via `CompileOptions::spirv_immutable_locals`).
- **Aliasing:** buffer and texture parameters carry SPIR-V `Aliased` so identical resources bound through two slots preserve snapshot ordering.

### Submission, synchronization, and raster

- Compute, transfers, and raster share one native queue; `vulkan_resource_state` tracks each resource's last writer, active reader scopes, and image layouts across command lists and emits `Synchronization2` barriers automatically.
- Headless applications can set `DeviceOptions::enable_presentation = false` to skip surface discovery and request only the main graphics/compute queue. With swapchains enabled, Win32 also reserves a queue from each other family reporting desktop presentation support. Without that query, including on Linux, all nonempty families remain candidates. The swapchain checks the actual surface before choosing a queue. Stream and interop submissions always use the main queue.
- Retired submission contexts pool up to 16 host-visible staging buffers (≤4 MiB per context) and reuse timestamp query pools for `begin_interval`/`end_interval` profiling.
- Graphics uses `VK_KHR_dynamic_rendering` with vertex pulling and a negative-height viewport so host vertex layouts and top-left coordinates match Metal.

## Backend contracts

Backend RHI interfaces live in `include/runes/runtime/rhi/` (`runes::rhi`) as a source-level boundary (not a binary plugin ABI). To integrate a custom backend:

1. Subclass `rhi::DeviceImpl` (`kind`, `name`, `capabilities`, `create_buffer`, `create_texture`, `create_sampler`, `create_stream`, `compile_impl(const ComputeCompileRequest &)`, plus optional `extension(name)` for Graphics/RayTracing/ComputeFeatures and `create_swapchain`).
2. Populate `ResourceState` metadata via `rhi::initialize_resource` and keep concrete native storage in backend subclasses.
3. Subclass `rhi::StreamImpl` and implement `enqueue_prepared(CommandList, Completion)`: `rhi::submit_commands` handles ownership, capability, binding, and dependency-graph validation before calling your override.
4. Set `Completion::device_id` and `dependencies` **before** work can execute, retain command resources until GPU retirement, write downloaded bytes into `ReadbackState` before calling `Completion::finish(...)`, and never block a native callback thread waiting on another callback.
5. For custom raster or compute-interop commands, implement `rhi::ExtensionCommand` (`resource_usages`, `validate`, `encode`) so Runes' hazard tracker sees every resource access.
