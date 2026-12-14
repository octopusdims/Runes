# API index

[Manual index](README.md) · [Components](build.md#components)

Quick map from public headers and primary symbols to their reference sections. Names live in `runes` unless qualified otherwise.

## Entry headers

| Include | Exposes | Link target |
| --- | --- | --- |
| `runes/core.hpp` | Host types, layouts, errors, version macros | `Runes::Core` |
| `runes/struct.hpp` | `RUNES_STRUCT`, `DataType`, `data_layout` | Header-only (`Runes::DSL` for recording) |
| `runes/math/host.hpp` | Immediate host vector/matrix math (no DSL/Runtime) | Header-only |
| `runes/math.hpp` | Host math + DSL math functions | `Runes::DSL` |
| `runes/dsl.hpp`, `runes/dsl/syntax.hpp` | Recording DSL without `$` macros | `Runes::DSL` |
| `runes/dsl/sugar.hpp` | Optional `$if`/`$for`/`$while`/`$return` macros | `Runes::DollarSyntax` + backend |
| `runes/compute.hpp` | Compute kernels, pipelines, builtins, shared memory | `Runes::DSL` / `Runes::Runtime` + backend |
| `runes/runtime.hpp` | `Context`, `Device`, resources, encoders, streams, swapchains | `Runes::Runtime` + backend |
| `runes/backends/interpreter.hpp` | `interpreter::create_device` | `Runes::Interpreter` |
| `runes/backends/cpu.hpp` | `cpu::create_device(CpuOptions)` | `Runes::CPU` |
| `runes/backends/metal.hpp` | `metal::create_device` | `Runes::Metal` |
| `runes/backends/vulkan.hpp` | `vulkan::create_device(DeviceOptions)` | `Runes::Vulkan` |
| `runes/graphics.hpp` | Structured raster shaders, pipelines, `RenderEncoder` | `Runes::Graphics` + backend |
| `runes/raytracing.hpp` | Triangle/B-spline `Mesh`, `Accel`, `trace_closest`, `occluded` | `Runes::RayTracing` + backend |
| `runes/gui/window.hpp` | Portable `Window`, events, `NativeSurface` | `Runes::GUI` |
| `runes/debug.hpp` | `DebugOptions`, `compile_debug`, lane trace, `DebugPrintBuffer` | `Runes::Debug` + backend |
| `runes/autodiff.hpp` | `ad::jvp`, `ad::vjp`, `ad::grad` | `Runes::Autodiff` |
| `runes/algorithms.hpp` | Prepared `map`, `gather`, `reduce_*`, `ArrayView`, `SoAView` | `Runes::Algorithms` + backend |
| `runes/algorithms/host.hpp` | Header-only `algorithms::host_map` over spans | Header-only |
| `runes/interop/{common,metal,vulkan}.hpp` | Buffer/signal leases, native compute hooks, `acquire` | `Runes::{Native,Metal,Vulkan}Interop` |
| `runes/ir.hpp` | Executable `ir::Function`, `validate`, `dump`, `stable_hash` | `Runes::IR` |
| `runes/compiler.hpp` | `compiler::EntrySource`, `PreparedEntry`, `prepare_entry` | `Runes::Compiler` |
| `runes/codegen/msl.hpp`, `msl_graphics.hpp` | Offline MSL generation (`compile_msl`, `compile_graphics_msl`) | `Runes::CodegenMSL` / `CodegenMSLGraphics` |
| `runes/codegen/spirv.hpp` | Offline SPIR-V generation (`compile_spirv`, `SpirvArtifact`) | `Runes::CodegenSPIRV` |
| `runes/runes.hpp` | Convenience compute umbrella (DSL, Runtime, IR, codegen, Interpreter) | Link the components used |

Standard umbrella headers never include `runes/dsl/sugar.hpp`.

## DSL symbols

Recording APIs are declared in `runes::dsl` and re-exported into `runes` through `runes/dsl.hpp`.

| Header | Principal symbols | Reference |
| --- | --- | --- |
| `runes/dsl/kernel.hpp` | `Kernel1D/2D/3D`, `set_block_size`, `record_region`, `dump_ast`, `build_error` | [Recording model](dsl.md#recording-model) |
| `runes/dsl/value.hpp`, `var.hpp` | `Value<T>`, `Var<T>`, `Bool/Int/UInt/Float` + vectors, `def`, `snapshot`, `clone`, `set_swizzle` | [Values and variables](dsl.md#values-and-variables) |
| `runes/struct.hpp` | `RUNES_STRUCT`, `DataType`, `data_layout`, `field<&T::member>` | [Registered structs](dsl.md#registered-structs) |
| `runes/dsl/operators.hpp` | Arithmetic, scalar broadcasts, `all`/`any`/`none`, `cast`, `bitcast`, `make_float*`, `extract<I>` | [Expressions and vectors](dsl.md#expressions-and-vectors) |
| `runes/math/functions.hpp`, `floating_point.hpp`, `matrix.hpp` | `sqrt`, `sin`, `cos`, `floor`, `atan2`, `acos`, `exp`, `exp2`, `log2`, `pow`, `fma`, `isfinite`, `lerp`, `saturate`, `step`, `smoothstep`, `reflect`, `refract`, `dot`, `cross`, `normalize_safe`, `determinant`, `nextafter` | [Device math](dsl.md#device-math) |
| `runes/dsl/stmt.hpp` | `select`, `if_value`, `if_`, `if_else`, `for_`, `while_`, `loop_`, `break_`, `continue_`, `return_` | [Control flow](dsl.md#control-flow) |
| `runes/dsl/sugar.hpp` | `$if`, `$elif`, `$else`, `$for`, `$while`, `$loop`, `$break`, `$continue`, `$return` | [Optional DollarSyntax](dsl.md#optional-dollarsyntax) |
| `runes/dsl/callable.hpp`, `core/call_policy.hpp` | `Callable<R(Args...)>`, `with_policy`, `CallPolicy::{Auto,Inline,Preserve}` | [Callables and call policy](dsl.md#callables-and-call-policy) |
| `runes/dsl/dispatch.hpp` | `DispatchTable`, `DispatchCandidates`, `dispatch`, `dispatch_case` | [Typed dispatch](dsl.md#typed-dispatch) |
| `runes/dsl/binding_group.hpp`, `runtime/binding.hpp` | `RUNES_BINDING_GROUP`, `BindingGroup<T>`, `ReadBuffer<T>`, `WriteBuffer<T>` | [Dispatch values and binding groups](dsl.md#dispatch-values-and-binding-groups) |
| `runes/dsl/buffer.hpp`, `texture.hpp` | `BufferRead/Write/ReadWrite`, `read_or`, `atomic_fetch_add`, `Uniform`, `TextureRead/Write/ReadWrite`, `SamplerRef` | [Resources and captures](dsl.md#resources-and-captures) |
| `runes/dsl/builtin.hpp`, `local.hpp`, `shared.hpp` | `dispatch_id`, `thread_id`, `threadgroup_id`, `Array`, `PrivateArray`, `ThreadgroupArray`, `threadgroup_barrier` | [SIMT, memory, and atomics](dsl.md#simt-memory-and-atomics) |
| `runes/dsl/subgroup.hpp` | `subgroup_size`, `subgroup_lane_id`, `subgroup_sum` | [Subgroup primitives](dsl.md#subgroup-primitives) |
| `runes/dsl/precision.hpp`, `math/precision.hpp` | `fp16_bits`, `fp16_value`, `bf16_bits`, `bf16_value`, `encode_f16`/`decode_f16` | [Low-precision conversions](dsl.md#low-precision-conversions) |
| `runes/raytracing/trace.hpp` | `Ray`, `Hit`, `AccelRef`, `trace_closest`, `occluded` | [Ray queries](dsl.md#ray-queries) |

## Runtime symbols

| Header | Principal symbols | Reference |
| --- | --- | --- |
| `runes/runtime/context.hpp`, `device.hpp` | `Context`, `Device`, `DeviceCapabilities`, `program_library` | [Devices and backends](runtime.md#devices-and-backends) |
| `runes/runtime/buffer.hpp`, `uniform.hpp` | `Buffer<T>`, `ImmutableBuffer<T>`, `ImmutableBufferPolicy`, `UniformValue<T>` | [Buffers and immutable storage](runtime.md#buffers-and-immutable-storage) |
| `runes/runtime/texture.hpp`, `sampler.hpp`, `texture_table.hpp` | `Texture2D<float4>`, `generate_mip_chain`, `Sampler`, `SamplerDesc`, `TextureTable<float4>` | [Textures, mipmaps, and texture tables](runtime.md#textures-mipmaps-and-texture-tables) |
| `runes/raytracing/{mesh,accel,device}.hpp` | `raytracing::Device`, `Mesh`, `Instance`, `Accel`, `create_mesh`, `create_bspline_curves`, `create_accel` | [Ray tracing](runtime.md#ray-tracing) |
| `runes/runtime/pipeline.hpp`, `binding_table.hpp`, `compile_options.hpp` | `Shader1D/2D/3D`, `ComputePipeline`, `BoundKernel`, `BindingTable`, `UnboundShader`, `CompileOptions` | [Compilation and rebinding](runtime.md#compilation-and-rebinding) |
| `runes/runtime/command_encoder.hpp`, `stream.hpp`, `event.hpp` | `CommandEncoder`, `DispatchSize`, `Stream`, `Event`, `begin_interval`/`end_interval` | [Commands, streams, and events](runtime.md#commands-streams-and-events) |
| `runes/runtime/readback.hpp`, `submission.hpp`, `profiling.hpp` | `Readback<T>`, `Submission`, `SubmissionProfile`, `GpuInterval`, `CompletionCallback` | [Readback, completion, and profiling](runtime.md#readback-completion-and-profiling) |
| `runes/runtime/surface.hpp`, `swapchain.hpp`, `gui/window.hpp` | `NativeSurface`, `Swapchain`, `SwapchainOptions`, `Window`, `WindowOptions`, `WindowKey` | [Presentation and portable windows](runtime.md#presentation-and-portable-windows) |
| `runes/runtime/compute_features.hpp`, `cooperative_matmul.hpp` | `query_compute_features`, `ComputeFeatures`, `prepare_cooperative_matmul` | [Optional native compute](runtime.md#optional-native-compute) |
| `runes/error.hpp`, `runtime/diagnostics.hpp` | `Error`, `ErrorCode`, `SourceLocation`, `CompilationDiagnostics`, `PreparationDiagnostics` | [Errors and diagnostics](runtime.md#errors-and-diagnostics) |

## Graphics symbols (`runes::graphics`)

| Header under `runes/graphics/` | Principal symbols | Reference |
| --- | --- | --- |
| `structured.hpp` | `vertex_shader`, `fragment_shader`, `vertex_layout` | [Structured stages](graphics.md#structured-stages) |
| `stage_io.hpp`, `raster_shader.hpp` | `StageIO`, `Attribute`, `Varying`, `Position`, `Color`, `make_vertex_shader`, `make_fragment_shader` | [Explicit stage interfaces](graphics.md#explicit-stage-interfaces) |
| `resource.hpp` | `Resource`, `ResourceContract`, `EmptyResources`, `bind`, `bind_resources`, `ResourceSet` | [Resource contracts](graphics.md#resource-contracts) |
| `vertex_attribute.hpp`, `raster_state.hpp`, `raster_pipeline.hpp` | `VertexLayout`, `PipelineDesc`, `CullMode`, `BlendState`, `DepthState`, `RenderPipeline`, `BoundDraw` | [Vertex layouts and pipeline state](graphics.md#vertex-layouts-and-pipeline-state) |
| `buffer.hpp`, `render_pass.hpp`, `viewport.hpp`, `command_encoder.hpp` | `VertexBuffer`, `IndexBuffer`, `RenderTarget`, `DepthTarget`, `RenderPassDesc`, `RenderEncoder` | [Render passes](graphics.md#render-passes) |
| `device.hpp` | `graphics::Device`, `create_device`, `compile`, `append`, `submit` | [Shared command submission](graphics.md#shared-command-submission) |

## Compiler, IR, and RHI interfaces

| Header | Principal symbols | Reference |
| --- | --- | --- |
| `runes/ast/function.hpp`, `function_builder.hpp`, `tile.hpp` | `ast::Function`, `FunctionBuilder`, `tile::Builder` | [Architecture and IR](architecture.md#ast-and-ir-structure) |
| `runes/ir.hpp`, `ir/translators/ast2ir.hpp`, `ir/passes/pipeline.hpp` | `ir::Function`, `ir::validate`, `ir::dump`, `ir::stable_hash`, `ir::lower_entry`, `ir::prepare_function` | [Architecture and IR](architecture.md#shared-ir-preparation) |
| `runes/codegen/binding_layout.hpp`, `msl.hpp`, `spirv.hpp` | `BindingLayout`, `compile_msl`, `compile_spirv`, `MslArtifact`, `SpirvArtifact` | [Architecture and IR](architecture.md#msl-lowering) |
| `runes/runtime/rhi/{device_interface,resource,command,stream_interface,completion,swapchain_interface,device_extension}.hpp` | `DeviceImpl`, `ResourceState`, `CommandList`, `StreamImpl`, `Completion`, `SwapchainImpl`, `ExtensionCommand`, `DeviceExtension` | [Backend contracts](backends.md#backend-contracts) |
