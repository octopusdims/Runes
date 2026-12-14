# API index

[Manual index](README.md)

This index maps major interface families to headers and their reference
contracts. Template signatures are abbreviated; the headers define exact
constraints and overloads. Names are in `runes` unless qualified otherwise.

## Header entry points

| Include | Exposes | Link target for implementation |
| --- | --- | --- |
| `runes/core.hpp` | Host types, layouts, math and errors | `Runes::Core` |
| `runes/ir.hpp` | Structured IR, validation and hashing | `Runes::IR` |
| `runes/codegen/msl_graphics.hpp` | Offline graphics MSL | `Runes::CodegenMSLGraphics` |
| `runes/dsl.hpp`, `runes/dsl/syntax.hpp` | Recording DSL without `$` macros | `Runes::DSL` |
| `runes/struct.hpp` | `RUNES_STRUCT`, pure data descriptions and canonical layouts; [structure contracts](structs.md) | Header-only for descriptions; `Runes::DSL` for DSL recording |
| `runes/math/host.hpp` | Immediate vector/matrix math without recording or runtime dependencies; [contracts](dsl.md#standalone-host-math) | Header-only |
| `runes/math.hpp` | Host math and mathematical DSL helpers | `Runes::DSL` for recording |
| `runes/algorithms/host.hpp` | Multi-input/output `algorithms::host_map` over spans | Header-only |
| `runes/algorithms.hpp` | Explicit prepared map/gather/reductions, AoS/SoA views; [contracts](algorithms.md) | Optional `Runes::Algorithms` plus the execution backend |
| `runes/autodiff.hpp` | `ad::jvp`, `ad::vjp`, `ad::grad`, retained derivative Callables and transform reports; [contracts](autodiff.md) | Optional `Runes::Autodiff` |
| `runes/interop/common.hpp`, `runes/interop/metal.hpp`, `runes/interop/vulkan.hpp` | Exact-device buffer/signal leases, native compute recording and acquire; [contracts](native-interop.md) | Optional `Runes::NativeInterop`, `Runes::MetalInterop`, `Runes::VulkanInterop` |
| `runes/compute.hpp` | Compute kernels, pipelines, builtins and workgroup memory | `Runes::DSL` for recording; `Runes::Runtime` plus the execution backend for pipelines |
| `runes/runtime/buffer.hpp`, `runes/runtime/texture.hpp` | Buffer/uniform and texture/sampler handles with DSL access | `Runes::Runtime` plus the backend used; `runes/dsl/buffer.hpp` and `runes/dsl/texture.hpp` only use `Runes::DSL` |
| `runes/runtime/swapchain.hpp` | Native surfaces and swapchains | `Runes::Runtime` plus the backend used |
| `runes/gui/window.hpp` | Portable windows, input and native surfaces; [contracts](runtime.md#portable-windows) | `Runes::GUI` |
| `runes/runtime.hpp` | Devices, resources, commands, streams, events, readback, completion, surfaces and swapchains | `Runes::Runtime` plus the backend used |
| `runes/backends/cpu.hpp` | `cpu::create_device(CpuOptions = {})`; [LLVM CPU backend](backends.md#llvm-cpu-backend) | `Runes::CPU` |
| `runes/backends/interpreter.hpp` | Runtime and Interpreter device factory | `Runes::Interpreter` |
| `runes/backends/metal.hpp` | Runtime and Metal device factory | `Runes::Metal` |
| `runes/backends/vulkan.hpp` | `vulkan::create_device(DeviceOptions = {})`; GPU index and validation options | `Runes::Vulkan` |
| `runes/codegen/spirv.hpp` | `compile_spirv`, `SpirvArtifact`, descriptor/host layout and specialization reflection | `Runes::CodegenSPIRV` |
| `runes/codegen.hpp`, `runes/codegen/msl.hpp` | Compute MSL generation and reflection | `Runes::CodegenMSL` |
| `runes/graphics.hpp` | Raster contracts, shaders, pipelines, encoders and device extensions | `Runes::Graphics` plus an explicitly chosen backend |
| `runes/raytracing.hpp` | Static triangle meshes, B-spline curves, instances and ray-query resource handles | `Runes::RayTracing` plus the native backend; [contracts](runtime.md#native-ray-tracing) |
| `runes/runes.hpp` | Broad compute umbrella including DSL, Runtime, Interpreter declarations, IR and codegen | Link each used component; commonly Interpreter and CodegenMSL |
| `runes/dsl/sugar.hpp` | Optional `$` control-flow macros | `Runes::DollarSyntax` plus the execution backend used |

Each function-module umbrella re-exports its existing convenience names in
`runes`; leaf headers retain their `runes::dsl` declarations. Language-wide
aliases such as `Float` and `Value` remain available through `runes/dsl.hpp`.

Headers do not enable optional compiled components. See
[component availability](build.md#components). Function modules group their DSL access and host resources. Device creation,
recording internals, IR, and submission remain shared infrastructure. Fine-grained
headers can be included independently; standard umbrellas do not include the sugar header.

## Types and diagnostics

| Header | Symbols | Contract |
| --- | --- | --- |
| `runes/math/types.hpp` | `Vec`, `FloatMatrix`, named scalar/vector/matrix types, `DslPrimitive` | [DSL types](dsl.md#types-and-expressions), [data layout](architecture.md#data-layout) |
| `runes/error.hpp` | `ErrorCode`, `SourceLocation`, `Error::describe` | [Errors](runtime.md#errors-and-diagnostics) |
| `runes/version.hpp` | `RUNES_VERSION_MAJOR/MINOR/PATCH/STRING` | Library version macros; current version 0.3.0 |

## DSL

Recording names live in `runes::dsl`; the syntax umbrella re-exports the main
types, control-flow functions and builtins in `runes`. Vector/matrix construction
and extraction helpers can be qualified with `runes::dsl`.

| Header | Symbols | Contract |
| --- | --- | --- |
| `runes/dsl/kernel.hpp` | `Kernel1D/2D/3D`, `record_region`, `build_error`, `ast_function/ast_ptr/dump_ast`, `recording` | [Recording model](dsl.md#recording-model) |
| `runes/dsl/value.hpp`, `runes/dsl/var.hpp` | Immutable `Value<T>`, noncopyable `Var<T>`, `load/store`, `set_swizzle`, `Bool/Int/UInt/Float` and vector aliases, `def`, `snapshot`, `clone` | [Types and expressions](dsl.md#types-and-expressions) |
| `runes/struct.hpp` | `RUNES_STRUCT`, `DataType`, `data_layout`, named `Value<T>/Var<T>`, `field<&T::member>` | [Registered structures](structs.md) |
| `runes/dsl/dispatch.hpp` | `DispatchTable`, `DispatchCandidates`, `dispatch`, `dispatch_case` | [Dispatching implementations](dispatch.md) |
| `runes/dsl/binding_group.hpp`, `runes/runtime/binding.hpp` | `RUNES_BINDING_GROUP`, `BindingGroup<T>`, `ReadBuffer<T>`, `WriteBuffer<T>` | [Dispatch values and binding groups](dsl.md#dispatch-values-and-binding-groups) |
| `runes/dsl/operators.hpp` | Arithmetic and vector comparisons with scalar broadcasts, `all`, `any`, `none`, compound assignment on `Var`, u32 masked shifts, `cast`, `bitcast`, named vector/matrix constructors, `extract<I>` | [Types and expressions](dsl.md#types-and-expressions) |
| `runes/math/functions.hpp`, `runes/math/floating_point.hpp` | `sqrt`, `sin`, `cos`, `floor`, `atan2`, `acos`, `exp`, `isfinite`, `next_float_up/down`, `nextafter`, `lerp`, `saturate`, `step`, `smoothstep`, `reflect`, `refract`, `min_component`, `max_component` | [Device math](dsl.md#device-math) |
| `runes/raytracing/trace.hpp` | `Ray`, `Hit`, `AccelRef`, `trace_closest`, `occluded` | [Ray queries](dsl.md#ray-queries) |
| `runes/dsl/stmt.hpp` | `select`, `if_value`, `if_`, `if_else`, `for_`, `while_`, `loop_`, `break_`, `continue_`, `return_` | [Control flow](dsl.md#control-flow) |
| `runes/dsl/sugar.hpp` | `$if/$elif/$else/$for/$while/$loop/$break/$continue/$return` | [DollarSyntax](dsl.md#optional-dollarsyntax) |
| `runes/dsl/buffer.hpp`, `runes/dsl/texture.hpp`, `runes/dsl/resource_parameter.hpp` | `BufferRead/Write/ReadWrite`, guarded `read_or`, `Uniform`, `TextureRead/Write/ReadWrite`, `SamplerRef` | [Resource parameters](dsl.md#resource-parameters) |
| `runes/dsl/builtin.hpp` | `BuiltinUInt3`, dispatch/thread/group ID and size functions | [SIMT](dsl.md#simt-and-memory) |
| `runes/dsl/local.hpp`, `runes/dsl/shared.hpp` | `Array`, `ThreadgroupArray`, `threadgroup_barrier` | [Memory](dsl.md#simt-and-memory) |
| `runes/dsl/buffer.hpp` | Read-write buffer `atomic_fetch_add` via resource proxies | [Atomic operations](dsl.md#simt-and-memory) |
| `runes/dsl/callable.hpp`, `runes/dsl/struct.hpp` | Independent `Callable<R(Args...)>`, `with_policy`, signature deduction, `build_error/ast_function/ast_ptr/dump_ast/recording`, registered structure arguments/results/references, tuple `Struct` compatibility | [Callables and structs](dsl.md#callables-and-structs), [named structures](structs.md) |
| `runes/core/call_policy.hpp` | `CallPolicy::Auto`, `CallPolicy::Inline`, `CallPolicy::Preserve` | [Call policy](dsl.md#call-policy) |

## Runtime

| Header | Symbols | Contract |
| --- | --- | --- |
| `runes/runtime/context.hpp` | `Context`, `DeviceFactory`, `register_backend`, `create_device`, `registered_backends` | [Devices and backends](runtime.md#devices-and-backends) |
| `runes/runtime/device.hpp` | `Device`, validity/identity/capabilities, resource factories, `compile`, stream factories, `submit`, `create_swapchain` | [Device operations](runtime.md#devices-and-backends) |
| `runes/runtime/buffer.hpp`, `runes/runtime/uniform.hpp` | `Buffer<T>`, readonly `ImmutableBuffer<T>`, `UniformValue<T>`, synchronous access according to handle permissions, device access through `->` | [Creation](runtime.md#resource-creation), [synchronous access](runtime.md#readback-and-synchronous-access), [captures](dsl.md#resource-captures) |
| `runes/runtime/texture_table.hpp` | `TextureTable<float4>`, `Device::texture_table_features`, `create_texture_table`, `sample_level_or` | [Texture tables](textures.md) |
| `runes/debug.hpp` | `DebugOptions`, `debug_print`, diagnostics export and Interpreter trace | [Debugging](debugging.md) |
| `runes/runtime/texture.hpp`, `runes/runtime/sampler.hpp` | `Texture2D`, `generate_mip_chain`, `upload_level`, `download_level`, `Sampler`, `SamplerDesc`, `TextureFilter`, `TextureAddressMode`, recording capture conversions | [Resources](runtime.md#resource-creation), [captures](dsl.md#resource-captures) |
| `runes/runtime/pipeline.hpp` | `Shader1D/2D/3D`, `ComputePipeline`, typed call operator, `BoundKernel`, `generated_source` | [Compilation and binding](runtime.md#compilation-and-binding) |
| `runes/runtime/binding_table.hpp` | `BindingTable`, `UnboundShader<Shader>` | [Rebinding resource banks](runtime.md#rebinding-resource-banks) |
| `runes/runtime/command_encoder.hpp` | `CommandEncoder`, dispatch/copy/upload/update/download/present, `empty`, `dependency_count` | [Command recording](runtime.md#command-recording) |
| `runes/runtime/stream.hpp`, `runes/runtime/event.hpp` | `Stream`, `Event`, submit/signal/wait/synchronize, validity and polling | [Streams and events](runtime.md#streams-and-events) |
| `runes/runtime/readback.hpp` | `Readback<T>::ready/wait` | [Readback](runtime.md#readback-and-synchronous-access) |
| `runes/runtime/submission.hpp`, `runes/runtime/profiling.hpp` | `Submission`, `SubmissionProfile`, `CompletionCallback`, wait/wait_for/ready/event/profile/on_complete | [Completion and profiling](runtime.md#completion-and-profiling) |
| `runes/runtime/surface.hpp`, `runes/runtime/swapchain.hpp` | `SurfaceKind`, `NativeSurface`, `SwapchainOptions`, `Swapchain`, resize/set_vsync/options/device_id | [Presentation](runtime.md#presentation) |
| `runes/runtime/rhi/device_info.hpp` | `DeviceId`, `DeviceCapabilities` | [Capabilities](backends.md#capability-matrix) |
| `runes/runtime/rhi/pipeline.hpp`, `runes/runtime/compile_options.hpp` | `DispatchSize`, `ThreadgroupSize`, `CompileOptions::call_policy` | [Compilation](runtime.md#compilation-and-binding), [dispatch](runtime.md#command-recording) |

The Interpreter factory returns `Device` directly. Native backend factories
return `expected<Device, Error>`; see [device creation](runtime.md#devices-and-backends).

## Graphics

All entries below live in `runes::graphics`.

| Header under `runes/graphics/` | Symbols | Contract |
| --- | --- | --- |
| `stage_io.hpp` | `FixedString`, `Attribute`, `Varying`, `Position`, `Color`, `StageIO`, `EmptyIO`, stage input/output proxies | [Stage interfaces](graphics.md#stage-interfaces) |
| `structured.hpp` | `vertex_shader`, `fragment_shader`, `vertex_layout` | [Writing stages with records](graphics.md#writing-stages-with-records) |
| `resource.hpp` | `Resource`, `ResourceContract`, `EmptyResources`, `bind`, `bind_resources`, `ResourceSet` | [Resource contracts](graphics.md#resource-contracts) |
| `raster_shader.hpp` | `VertexShader`, `FragmentShader`, `make_vertex_shader`, `make_fragment_shader`, recording diagnostics/IR | [Stage interfaces](graphics.md#stage-interfaces) |
| `vertex_attribute.hpp` | `VertexAttributeDesc`, `VertexLayout::attribute/stride/attributes` | [Vertex layouts](graphics.md#vertex-layouts-and-pipelines) |
| `raster_state.hpp` | `PipelineDesc`, `CullMode`, `FrontFace`, `BlendState`, `DepthState`, `CompareFunction` | [Pipeline state](graphics.md#vertex-layouts-and-pipelines) |
| `buffer.hpp` | `VertexBuffer`, `IndexBuffer`, `GraphicsIndex`, `RenderTarget`, `DepthTarget` | [Devices and resources](graphics.md#devices-and-resources) |
| `raster_pipeline.hpp` | `RenderPipeline`, `BoundDraw`, `bind`, `generated_source` | [Binding](graphics.md#resource-contracts) |
| `render_pass.hpp`, `viewport.hpp` | `RenderPassDesc`, `Viewport`, `ScissorRect` | [Render recording](graphics.md#render-recording) |
| `command_encoder.hpp` | `RenderEncoder`, begin/end pass, viewport/scissor, indexed draw and dependency count | [Render recording](graphics.md#render-recording) |
| `device.hpp`, `submission.hpp` | Graphics `Device`, factories, allocation/compile/append/submit; shared `Submission` | [Shared submission](graphics.md#shared-command-submission) |

## Ray tracing

`runes/raytracing.hpp` is the module entry point. `ray.hpp` and `hit.hpp`
contain registered `RayData`/`HitData` records and their DSL value aliases;
their calls use the same structure passing rules as other records. `trace.hpp` contains
`AccelRef` and ordered query operations. `mesh.hpp` owns triangle structures,
`accel.hpp` owns instance structures, and `device.hpp` exposes the existing
static factories. These files live under `runes/raytracing/`; native resources
are optional and link `Runes::RayTracing`.

## IR and code generation

| Header | Symbols | Contract |
| --- | --- | --- |
| `runes/ir.hpp` | `runes::Type`, `Parameter`, `Node`, `Statement`, `Block`, `SharedAllocation`, `Function`, node/block IDs and enums | [IR structure](architecture.md#ir-structure) |
| `runes/ir.hpp` | `ir::validate`, `ir::dump`, `ir::stable_hash`, `runes::type_of<T>` | [Validation](architecture.md#validation-and-diagnostics), [hashing](architecture.md#structural-hashing) |
| `runes/ast/expression.hpp`, `runes/ast/statement.hpp`, `runes/ast/function.hpp`, `runes/ast/function_builder.hpp` | Independent `ast::Function`, nodes, statements, calls, returns, capture slots and `FunctionBuilder` | [Source functions](architecture.md#ir-structure) |
| `runes/compiler.hpp` | `compiler::EntrySource`, `EntrySignature`, `PreparedEntry`, `describe_entry`, `prepare_entry` | [Compilation](architecture.md#recording-and-execution-flow) |
| `runes/ir/translators/ast2ir.hpp` | `ir::EntryLayout`, `ASTToIROptions`, `ASTToIRResult`, `describe_entry`, `lower_entry` | [Translation](architecture.md#recording-and-execution-flow) |
| `runes/ir/translators/diagnostics.hpp` | `ir::TranslationDiagnostics`, `ir::CallDecision`, source expansion contributions | [Translation](architecture.md#recording-and-execution-flow) |
| `runes/ir/passes/pipeline.hpp` | `ir::prepare_function`, `OptimizationOptions`, `OptimizationDiagnostics`, pass and fixed-point exit reasons | [Optimization](optimization.md) |
| `runes/runtime/diagnostics.hpp` | `PreparationDiagnostics`, `CompilationDiagnostics`, combined phase reports | [Diagnostics](runtime.md#errors-and-diagnostics) |
| `runes/runtime/kernel.hpp` | `Kernel::create`, lazy IR inspection, retained captures | [Recording model](dsl.md#recording-model) |
| `runes/ast/tile.hpp`, `runes/dsl/tile.hpp` | Symbolic Tile graph, validation and `tile::Builder`; buffer parameters with optional scalar bases | [Source functions](architecture.md#ir-structure) |
| `runes/codegen/binding_layout.hpp` | `codegen::ParameterBinding`, `BindingLayout`, `msl_binding_layout` | [MSL lowering](architecture.md#msl-lowering) |
| `runes/codegen/msl.hpp` | `codegen::MslArtifact`, `compile_msl`, `generate_msl` | [MSL lowering](architecture.md#msl-lowering) |

## Implementation interfaces

Publicly installed implementation declarations are useful to backend authors,
but their `detail` types do not promise stable source or binary compatibility.
Avoid using them for ordinary application resource access.

| Header group | Principal interfaces | Contract |
| --- | --- | --- |
| `runes/dsl/recorder.hpp` | `Recorder`, `RecorderScope`, recording failures | [Recording and execution flow](architecture.md#recording-and-execution-flow) |
| `runes/runtime/rhi/device_interface.hpp` | `DeviceImpl`, `submit_commands` | [Device/backend contracts](backends.md#devices-resources-and-pipelines) |
| `runes/runtime/rhi/device_extension.hpp` | `DeviceExtension`, base interface for named optional device capabilities | [Commands and extensions](backends.md#commands-and-extensions) |
| `runes/runtime/rhi/resource.hpp`, `pipeline.hpp` | Resource states/descriptors/bindings, `PipelineImpl` | [Ownership and storage](backends.md#devices-resources-and-pipelines) |
| `runes/runtime/rhi/command.hpp`, `stream_interface.hpp` | `CommandList`, resource usage/dependencies, validation, `StreamImpl`, `ExtensionCommand`, `NativeCommandContext` | [Commands and extensions](backends.md#commands-and-extensions) |
| `runes/runtime/rhi/completion.hpp` | `Completion`, `ReadbackState` | [Completion and threading](backends.md#completion-and-threading) |
| `runes/runtime/rhi/swapchain_interface.hpp` | `SwapchainImpl` | [Presentation contracts](backends.md#commands-and-extensions) |
| `runes/graphics/device_interface.hpp` | `GraphicsDeviceImpl`, draw/pipeline states, `GraphicsMslArtifact`, `compile_graphics_msl`, `generate_graphics_msl` | [Graphics implementation boundary](graphics.md#limits) |

Native Objective-C++ implementation headers remain under `src/backends/metal`
and are not installed.
