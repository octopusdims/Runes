# Optional native compute capabilities

`<runes/runtime/compute_features.hpp>` provides
`query_compute_features(const Device&)`. It uses an optional device extension;
existing backends and custom `DeviceImpl` implementations acquire no new pure
virtual method. Unsupported backends return `ErrorCode::unsupported`, rather
than a fabricated capability snapshot.

Each `ComputeFeature` separates `known`, `supported`, `enabled`, and `lowered`.
Unknown is different from unsupported. Native hardware support does not imply
that device creation enabled a feature, or that Runes exposes a corresponding
DSL operation. Storage, arithmetic, BF16 type support, BF16 dot products, and
matrix operations are separate capabilities.

Vulkan's default `DeviceOptions` leaves optional feature enabling disabled.
Explicit discovery is lazy and cached under a mutex; ordinary device creation
and ordinary kernels do not enumerate cooperative matrix modes. Set
`enable_optional_compute_features = true` when creating a Vulkan device to
enable the supported dependencies used by the optional compute paths.
This does not enable every advertised extension: BF16 native enabling remains
deferred. Query failure is reported to the explicit caller; unused discovery
does not add a failure condition to default graphics device creation.

Vulkan reports the driver's actual subgroup properties and cooperative matrix
mode list, including component types, dimensions, scope, and saturation mode.
Unrecognized native component tokens are retained. Metal reports conservative
GPU-family support; it does not fabricate a Vulkan-style enumerated mode list.
Metal subgroup width is pipeline-specific, so the device snapshot leaves the
width unknown. A prepared matrix pipeline reports its actual execution width.

The exact DSL operations `size_query`, `lane_id_query`, and `sum_f32` have
individual lowering flags. Their implementation does not make the whole
`basic` or `arithmetic` operation family lowered. See [subgroups.md](subgroups.md)
for control-flow, active-lane, and full-threadgroup requirements.

# FP32 buffer atomic addition

`BufferArg<float, runes::ResourceAccess::read_write>::atomic_fetch_add(index, value)` is a
compute operation returning a snapshot of the value before its addition. It
extends the existing scalar integer fetch-add API and anchored effect node.
The result is evaluated once at the recorded operation, including when it is
used more than once later. Unused results do not remove the side effect.

`ComputeFeatures::atomics.buffer_f32_add` is the exact native capability.
Vulkan queries `VK_EXT_shader_atomic_float` and the independent
`shaderBufferFloat32AtomicAdd` feature, enabling it only through
`enable_optional_compute_features`. Buffer atomic float load/store/exchange,
threadgroup atomics, image atomics, FP16 and BF16 are separate capabilities and
are not implied. The lowering uses a typed float storage-buffer array and
`OpAtomicFAddEXT`; it does not reinterpret a uint pointer as a float pointer.
Normal loads/stores of that parameter use the same typed array. Other buffer
parameters retain their existing representation. The native gate runs before
shader-module/pipeline creation. See
[VK_EXT_shader_atomic_float](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_shader_atomic_float.html)
and [SPV_EXT_shader_atomic_float_add](https://github.khronos.org/SPIRV-Registry/extensions/EXT/SPV_EXT_shader_atomic_float_add.html).

Optional Vulkan memory-model enablement requires both `vulkanMemoryModel` and
`vulkanMemoryModelDeviceScope`, preserving the Device-scope contract of integer
and floating buffer atomics. If DeviceScope is unavailable, that memory model
and its dependent cooperative-matrix path remain disabled; float atomic-add
extension availability remains independent. See the
[memory-model feature definitions](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceVulkanMemoryModelFeatures.html).

The initial Metal lowering is available on macOS 13 or later with verified
Apple7-or-newer family support. Other GPU families remain unknown in this
capability snapshot. Only a function containing float atomic addition selects
MSL 3.0; ordinary functions retain their previous language options. The Metal
operation uses `device atomic_float` and `memory_order_relaxed`. MSL 3.0 float
fetch-add supports device memory; threadgroup float fetch-add is a later MSL
4.1 feature outside this contract. See the
[MSL specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
sections 2.6 and 6.16.4.5, and Apple's
[GPU feature table](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).

The operation guarantees relaxed atomicity for one storage location. It is not
a collective: divergent branches and partially occupied final threadgroups
are allowed. It is not a barrier for unrelated locations, and concurrent
non-atomic accesses to the same location are not made safe by this API. Floating
addition order, rounding, subnormal and exceptional behavior follow the backend;
contention does not provide a deterministic reduction order. Graphics entries
and non-scalar float atomics are rejected in this first implementation.

Interpreter and LLVM CPU execution provide host reference semantics (a buffer
mutex and LLVM atomic floating add respectively). This does not add a native
GPU-capability extension to those backends or promise a particular CPU hardware
instruction. Unsupported native GPU configurations return an explicit error;
there is no hidden GPU CAS fallback. Higher-level deterministic or portable
reductions remain an Ansuz scheduling choice.

# Prepared cooperative matrix multiplication

`<runes/runtime/cooperative_matmul.hpp>` adds a reusable prepared operation:

```cpp
auto prepared = runes::prepare_cooperative_matmul(device, {m, n, k});
if (!prepared) return std::unexpected(prepared.error());
auto encoded = prepared->encode(encoder, packed_a, packed_b, output);
```

The inputs are contiguous row-major FP16 matrices `A[M,K]` and `B[K,N]`, packed
as two IEEE FP16 storage encodings per `Buffer<uint32_t>` element, low half
first. The output is a contiguous row-major `Buffer<float>` matrix `C[M,N]`.
All matrices begin at storage offset zero. Dimensions must be positive; element
counts must fit the current u32 addressing contract. The operation overwrites
the output with the product; it does not consume a prior accumulator buffer.

FP32 specifies accumulator and result **types**, not a strict scalar IEEE
evaluation sequence. Internal precision, FMA/reassociation, and exceptional or
subnormal behavior follow the native matrix API. Bitwise parity with a SIMT
reduction is not promised. In particular, Vulkan permits implementation-dependent
internal precision for cooperative multiply-add operations; see the
[Vulkan SPIR-V environment](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html).
Higher layers must select a suitable numerical tolerance and preserve their
portable fallback when this arithmetic contract is unsuitable.

On macOS 26 with a Metal 4 device, complete 16x16x16 tiles use
`mpp::tensor_ops::matmul2d` in MSL 4.0, with a FP32 cooperative accumulator,
an explicit K-tile loop and one native SIMD group per threadgroup. The separate
`tensor_multiply_add` capability identifies this API. The shader overwrites
the output without loading its previous contents. This path uses shader
execution on the validated Apple M4; availability does not promise neural
accelerator execution. See Apple's [inline tensor operations](https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4).

Other complete Metal tiles use the existing 8x8x8 SIMD-group API, including
devices or SDKs without Metal 4. Both paths obtain SIMD width from the compiled
pipeline and retain the same one-command, zero-staging resource contract.
The Vulkan implementation selects an actual enumerated
non-saturating subgroup mode with FP16 inputs and FP32 accumulator/result,
verifies enabled dependencies including Vulkan memory model, FP16 arithmetic,
16-bit storage, subgroup size control and full subgroups, and requires complete
tiles. It checks dispatch and storage-buffer limits before creating the native
pipeline. Vulkan instructions obey the collective participation and uniform
operand requirements of
[SPV_KHR_cooperative_matrix](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html).

`selection()` describes the implementation actually prepared: backend, tile,
subgroup width, dispatch count, and staging allocation/byte counts.
`generated_source()` exposes the dedicated MSL or SPIR-V assembly for inspection.
This prepared operation is an optional command extension; general matrix
fragment DSL values and arbitrary fragment composition remain future work.
Accordingly, the generic matrix family's `lowered` flag remains false.

Preparation retains the device and pipeline, but no input tensors. Each
successful `encode` records one extension command which retains its pipeline
and all three buffers. Resource usages are compute-read for inputs and
compute-write for output, integrated into the existing Metal fence or Vulkan
resource tracker. There is no hidden submission, host wait, readback, upload,
or tensor staging allocation. Input buffers may alias each other; output must
have distinct storage. Invalid device, type, capacity, or output aliasing is
rejected before recording the command.

The Runes operation itself reports unsupported cases; it does not silently
choose a fallback. Ansuz owns automatic-versus-required selection policy and
portable handling of tails, strided views, nonzero offsets, BF16, and unsupported
devices. Performance is workload-dependent: availability of native matrix
execution does not imply that it is faster for every shape.

`compute_features_tests` covers discovery and default/opt-in behavior.
`cooperative_matmul_tests` covers supported native execution, unsupported
devices/shapes, device/capacity/alias rejection, command dependencies and retained
lifetimes. Its finite-value numerical checks do not establish exceptional-value
or subnormal equivalence to scalar arithmetic.
