# Graphics reference

[Manual index](README.md) · [API index](api.md#graphics)

Include `runes/graphics.hpp` and link `Runes::Graphics`. The optional module
records vertex/fragment IR, validates typed contracts, and submits indexed
raster commands through the shared runtime. Native execution supports Metal and
Vulkan; shader recording and internal offline MSL generation can be built without
either native backend. See [Vulkan raster and layouts](backends.md#vulkan-submission-and-graphics).

## Devices and resources

`graphics::create_device(compute_device)` returns
`expected<graphics::Device, Error>` and shares that exact compute device.
`graphics_device.compute_device()` returns a handle to it. This overload discovers
the compute device's raster extension and also supports custom backends. It can
be linked through Graphics and the chosen backend directly.
Devices without a raster extension return an error.

Allocate geometry, render targets and shader resources through the same device:

| Operation | Resource |
| --- | --- |
| `create_vertex_buffer<Vertex>(span<const Vertex>)` | `VertexBuffer<Vertex>`; `Vertex` must be trivially copyable |
| `create_index_buffer<Index>(span<const Index>)` | `IndexBuffer<Index>`; index type is `uint16_t` or `uint32_t` |
| `create_render_target(width, height)` | RGBA32F `RenderTarget` |
| `create_depth_target(width, height)` | Depth32F `DepthTarget` |
| `create_buffer/create_uniform/create_texture2d/create_sampler` | Shared runtime resource types |

Geometry creation uploads initial data and returns a handle directly; allocation
or initialization failures can throw. `VertexBuffer` and `IndexBuffer` expose
`size()`. `RenderTarget` exposes `width()`, `height()`, `download()`, and a mutable
`texture()` reference for compute/sampling. Its synchronous download uses the
owning default stream, with the [runtime ordering rules](runtime.md#readback-and-synchronous-access).
`DepthTarget` exposes its extent but has no public download operation.

## Writing stages with records

Register the vertex and varying records at global scope. The vertex shader
reads named fields and writes clip-space `position` plus interpolated fields.
The fragment shader returns the `float4` color for attachment zero.

```cpp
#include <runes/graphics.hpp>
using namespace runes;

struct Vertex { float3 position; float2 uv; };
struct Varyings { float2 uv; };
RUNES_STRUCT(Vertex, position, uv);
RUNES_STRUCT(Varyings, uv);

auto textured_pipeline(graphics::Device &device, Texture2D<float4> image, Sampler sampler) {
    auto vs = graphics::vertex_shader<Vertex, Varyings>([](auto input, auto output) {
        output.position = make_float4(input.position, 1.f);
        output.uv = input.uv;
    });
    auto fs = graphics::fragment_shader<Varyings>([image, sampler](auto input) {
        return image->sample_level(sampler, input.uv, 0.f);
    });
    return device.compile(vs, fs);
}
```

Use the same varying record in both stages. Each field must be a primitive
scalar, vector or matrix supported by the backend. Nested records and arrays
are rejected. The name `position` is reserved in the varying record. Every
assignment records a stage write at its control-flow position.

`device.compile(vs, fs, descriptor, options)` infers the vertex type and
generates `graphics::vertex_layout<Vertex>()`. Registration order assigns
logical locations starting at zero for each record. Vertex buffers carry
the original C++ bytes, so the derived layout uses `sizeof(Vertex)` and the
host `offsetof` of each registered field, including any alignment padding.
Compute buffer packing remains independent.

For explicit resource slots, use `vertex_shader<Vertex, Varyings, Contract>`
or `fragment_shader<Varyings, Contract>` and accept `Resources<Contract>`
as the final lambda argument. The same [resource contracts](#resource-contracts)
and capture rules apply to both stage APIs. Use the explicit interfaces below
for arbitrary locations, custom vertex layouts or empty stage inputs.

## Stage interfaces

`StageIO<Fields...>` declares stage inputs and outputs. Semantic/location pairs
must be unique. Names label contracts; stage linkage uses locations and types.

| Field | Role |
| --- | --- |
| `Attribute<Name, T, Location>` | Vertex input attribute |
| `Varying<Name, T, Location>` | Vertex output / fragment input |
| `Position` | Required `float4` clip-space vertex output |
| `Color<Attachment, T>` | Fragment output; current native output is `Color<0, float4>` |
| `EmptyIO` | No declared input fields |

For example:

```cpp
using namespace runes;
using namespace runes::graphics;

using VIn = StageIO<Attribute<"position", float2, 0u>>;
using VOut = StageIO<Position>;
using FOut = StageIO<Color<0u, float4>>;

auto vertex = make_vertex_shader<VIn, VOut>(
    [](VertexInput<VIn> input, VertexOutput<VOut> output) {
        const auto p = input.get<0u>();
        output.position(dsl::make_float4(p.x, p.y, 0.0f, 1.0f));
    });
auto fragment = make_fragment_shader<EmptyIO, FOut>(
    [](FragmentInput<EmptyIO>, FragmentOutput<FOut> output) {
        output.color(float4{1.0f, 0.5f, 0.0f, 1.0f});
    });
```

`VertexInput::get<Location>()` reads a declared attribute; `vertex_id()` and
`instance_id()` provide scalar unsigned builtins. These input reads and IDs
return immutable `Value<T>` snapshots, with the same value semantics as compute.
`VertexOutput::position`
writes position and `set<Location>` writes a declared varying.
`FragmentInput::get<Location>` reads a varying and `FragmentOutput::color`
writes the declared color. Fragment varying inputs must match vertex outputs
in type and location.

Shader definitions run synchronously during construction. They use the same
expressions, locals and structured control flow as compute where the stage
allows them, including independently recorded callables. They expose
`build_error`, `ir_function`, `ir_ptr`, and `dump_ir` for the finalized entry,
plus `ast_function`, `ast_ptr`, `dump_ast` and `recording` for the source
function and separate binding sidecar. Closures can capture runtime resources as described in
[resource captures](dsl.md#resource-captures). Writing outputs on every relevant path is the shader author's
responsibility; declaration compatibility alone does not establish coverage of
all control-flow paths.

## Resource contracts

`Resource<Name, Proxy>` declares a slot and `ResourceContract<Slots...>` groups
uniquely named slots. The third template parameter to `make_vertex_shader` or
`make_fragment_shader` is the resource contract; it defaults to
`EmptyResources`. A shader with resources receives a third argument that exposes
`get<Name>()`, returning the corresponding DSL proxy.

```cpp
using TintResources = ResourceContract<Resource<"tint", Uniform<float4>>>;
auto tinted = make_fragment_shader<EmptyIO, FOut, TintResources>(
    [](FragmentInput<EmptyIO>, FragmentOutput<FOut> output, auto resources) {
        output.color(resources.template get<"tint">().value());
    });
```

On the host, `bind<Name>(resource)` names an existing runtime handle.
`bind_resources<Contract>(...)` produces a `ResourceSet<Contract>` in declaration
order. Every slot must be supplied exactly once, with a matching name, type and
access mode. Source order of named bindings is irrelevant. Missing, duplicate,
or wrong-type bindings fail C++ compilation. Resource proxy access modes govern
device operations; a const host handle may still bind a write parameter. `ResourceSet`
retains the underlying bindings; the intermediate named binding refers to the
supplied handle and should be consumed while that handle is alive.

`RenderPipeline::bind(vertices, indices, vertex_resources, fragment_resources)`
returns `BoundDraw`. Empty contracts permit `bind(vertices, indices)`.
These bind operations do not return expected values; recording and submission
perform runtime handle and ownership checks.

Captured resources coexist with explicit contracts. Each shader stage appends
its captures after its contract slots; callers supply only the declared
`ResourceSet`s. Nested callables can contribute captures to either stage.
Compilation checks that all captures belong to the graphics device, and the
typed render pipeline retains each stage's bindings separately from cached
native code. Capture ownership and later content updates follow the
[runtime rules](runtime.md#resource-ownership).

## Vertex layouts and pipelines

`VertexLayout{sizeof(Vertex)}` describes one interleaved vertex buffer.
`attribute<T>(location, offsetof(Vertex, member))` appends a location/type/offset
mapping. Use a standard-layout host type when using `offsetof`, respect Runes
vector alignment, and supply a mapping for each required attribute. The layout
stride must equal `sizeof(Vertex)`; matching locations, types and in-stride
attribute extents are checked by graphics code generation.

`graphics_device.compile<Vertex>(vertex_shader, fragment_shader, layout, desc, options)`
returns `expected<RenderPipeline<Vertex, VertexResources, FragmentResources>, Error>`.
It checks source stage linkage, recording errors and layout before native pipeline
creation. Shader construction retains validated AST without expanding Callable
bodies. `CompileOptions` controls shared preparation, immutable captured facts,
fast math and target options; `PipelineDesc` contains only fixed raster state.
An optional `CompilationDiagnostics` sink reports vertex and fragment preparation
separately, plus backend cache, codegen and native creation when available. `pipeline.generated_source()` exposes the generated MSL as a view
owned by the pipeline.

`PipelineDesc` has these settings:

| Setting | Values / default |
| --- | --- |
| `cull` | `none` (default), `front`, `back` |
| `front_face` | `counter_clockwise` (default), `clockwise` |
| `blend.enabled` | False by default; enables the fixed alpha blend described below |
| `depth.enabled` | False by default |
| `depth.write_enabled` | True by default; relevant when depth is enabled |
| `depth.compare` | `less` (default), `less_equal`, `always` |

Enabled blending computes source RGB times source alpha plus destination RGB
times one minus source alpha; alpha uses source alpha plus destination alpha
times one minus source alpha. Arbitrary blend factors/operations are not exposed.
The native raster pipeline uses RGBA32F color and optional Depth32F depth.

## Render recording

`RenderEncoder` is move-only. `begin_pass(target, descriptor, depth)` opens a
pass, with an optional `DepthTarget*`. Targets must have positive, matching
extents. `RenderPassDesc` defaults to clearing color to `{0,0,0,1}`, depth to
`1.0`, and `clear = true`. The initial viewport/scissor cover the target.

`set_viewport(Viewport)` and `set_scissor(ScissorRect)` require an active pass.
Viewport width/height must be positive, with an ordered depth range inside
[0,1]. The scissor must have a nonzero extent and fit within the target.

`draw_indexed(bound_draw, index_count, first_index = 0, instance_count = 1)`
records indexed triangles. Both counts must be positive, the selected indices
must be in the index buffer, and each referenced vertex must exist. A
depth-enabled pipeline requires a depth target. An active color or depth
attachment cannot simultaneously be a shader texture resource. Shader resource
dependencies between draws require separate passes; attachment ordering is
provided by the render scope.

`end_pass()` closes the pass. All these operations return
`expected<void, Error>`. The encoder owns attachment states from `begin_pass`,
so the original target and depth handles may be moved or destroyed.

A `RenderPassCommand` contains attachments, load/clear policy and ordered draws.
Backends open one native render scope per command. A pass with no draws still
clears when `clear` is true; a pass with no draws and `clear = false` emits no
command. Close every active pass before append/submit. Dependencies are tracked
between passes, with each resource represented once per pass.

## Shared command submission

`graphics_device.submit(render_encoder)` uses the shared default stream;
`submit(stream, render_encoder)` selects another stream on the same device.
Both return `expected<Submission, Error>` with the common runtime wait and
profiling behavior.

`graphics_device.append(command_encoder, render_encoder)` returns
`expected<void, Error>` and inserts render passes into an existing compute/transfer
sequence. It consumes the render encoder and validates its commands against
the graphics device. The enclosing sequence can then be submitted to that
device or one of its streams.

A compute dispatch can fill a sampled texture, a draw can read it and write a
render target, and a later dispatch can read `target.texture()`. Whole-resource
dependencies preserve that sequence without an intermediate CPU readback. All
resources, pipelines and the submission stream must share a device.

Use Runtime [swapchains](runtime.md#presentation) to present a texture.
Window creation and input handling belong to the application; they are not
part of the Graphics API.

## Limits

Native raster executors are available for Metal and Vulkan. The interpreter has no raster
fallback. Current interfaces expose one vertex buffer, indexed triangles with
instance counts, one `float4` color attachment and optional depth. There is no
public MSAA configuration, stencil state, arbitrary blend equation, tessellation
or geometry stage.

Varying and attribute types must be accepted by the selected backend generator.
Vulkan uses host byte layouts and assigns matrix-aware physical varying locations;
Metal retains its MSL-specific limits.
Texture sampling takes an explicit level of detail. On devices advertising
`texture_table_features().enabled`, both stages can capture a texture table
and sample it with a per-lane index. Use `table->sample_level_or(index, sampler,
uv, lod, fallback)` when the index can exceed the table size. Within a shader stage, a
sampled texture parameter cannot also use direct read/write access; sampled
textures must have read-only access. Compute threadgroup memory/barriers and
compute dispatch builtins are not raster-stage operations.

Offline graphics emission is available through `runes/codegen/msl_graphics.hpp`.
`codegen::compile_graphics_msl` returns source plus independent vertex and fragment
binding layouts. Link `Runes::CodegenMSLGraphics`; a Metal device is not required.
Portable validation remains in Graphics, and native MSL binding state belongs to
the Metal render pipeline.

Named contracts are shared with compute. Include `runes/dsl/resource_contract.hpp`
for recording without Runtime, and `runes/runtime/resource_set.hpp` for host binding.
`make_kernel<1, Contract>([](Resources<Contract> resources) { ... })` records a
compute entry with the same contract used by vertex or fragment shaders.
Bindings are ordered by the contract, checked for name/type/access agreement,
and own resource state independently of the original handle.
See `examples/11_shared_resources.cpp` for a compute producer, a fragment stage
and a compute consumer in one submission, sharing a contract and a Callable.
