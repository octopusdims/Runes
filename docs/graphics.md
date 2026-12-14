# Graphics reference

[Manual index](README.md) · [API index](api.md#graphics-symbols-runesgraphics)

`Runes::Graphics` adds typed vertex/fragment shaders and indexed triangle drawing on top of an existing compute `Device`, sharing buffers, textures, Callables, and command submissions directly with compute. Native execution runs on **Metal** and **Vulkan**; shader recording and offline MSL generation build without a GPU backend.

Include `<runes/graphics.hpp>` and link `Runes::Graphics` plus your chosen backend.

## Devices and resources

Attach a graphics view to an existing compute device:

```cpp
auto gfx = runes::graphics::create_device(compute_device);
if (!gfx) { throw std::runtime_error{gfx.error().describe()}; }
```

`gfx->compute_device()` returns the underlying compute device. Create raster resources alongside ordinary compute buffers/textures on the same device:

| Factory | Resource | Notes |
| --- | --- | --- |
| `create_vertex_buffer<V>(span<const V>)` | `VertexBuffer<V>` | `V` must be trivially copyable |
| `create_index_buffer<I>(span<const I>)` | `IndexBuffer<I>` | `I` is `uint16_t` or `uint32_t` |
| `create_render_target(w, h)` | `RenderTarget` | RGBA32F color target; `.texture()` exposes a `Texture2D<float4>` for compute |
| `create_depth_target(w, h)` | `DepthTarget` | Depth32F attachment (not downloadable) |

`create_buffer`, `create_uniform`, `create_texture2d`, and `create_sampler` forward directly to the shared compute device.

## Structured stages

The cleanest way to write raster shaders in Runes 0.3 is with `RUNES_STRUCT` vertex and varying records:

```cpp
#include <runes/graphics.hpp>
using namespace runes;

struct Vertex { float3 position; float2 uv; };
struct Varyings { float2 uv; };
RUNES_STRUCT(Vertex, position, uv);
RUNES_STRUCT(Varyings, uv);

auto make_pipeline(graphics::Device &device, Texture2D<float4> image, Sampler sampler) {
    auto vs = graphics::vertex_shader<Vertex, Varyings>([](auto in, auto out) {
        out.position = dsl::make_float4(in.position, 1.f);
        out.uv = in.uv;
    });
    auto fs = graphics::fragment_shader<Varyings>([image, sampler](auto in) {
        return image->sample_level(sampler, in.uv, 0.f);
    });
    return device.compile(vs, fs);
}
```

- Both stages share the same `Varyings` struct; `position` is reserved for clip-space output.
- Fields must be primitive scalars, vectors, or matrices (no nested structs or arrays).
- `device.compile(vs, fs, desc, options)` derives `graphics::vertex_layout<Vertex>()` automatically from `sizeof(Vertex)` and each registered member's host `offsetof` (assigning locations `0, 1, ...` in registration order).
- `vertex_id()` and `instance_id()` are available inside vertex shaders.
- See `examples/07_offscreen_raster.cpp` for a complete depth-tested textured draw.

## Explicit stage interfaces

When you need custom attribute locations, sparse layouts, or empty stage inputs, use `StageIO` directly:

```cpp
using namespace runes::graphics;
using VIn  = StageIO<Attribute<"position", float2, 0u>>;
using VOut = StageIO<Position>;
using FOut = StageIO<Color<0u, float4>>;

auto vs = make_vertex_shader<VIn, VOut>([](VertexInput<VIn> in, VertexOutput<VOut> out) {
    const auto p = in.get<0u>();
    out.position(dsl::make_float4(p.x, p.y, 0.f, 1.f));
});
auto fs = make_fragment_shader<EmptyIO, FOut>([](FragmentInput<EmptyIO>, FragmentOutput<FOut> out) {
    out.color(float4{1.f, 0.5f, 0.f, 1.f});
});
```

Compile explicit stages with `device.compile<Vertex>(vs, fs, layout, desc, options)`, where `VertexLayout{sizeof(Vertex)}` maps each location via `.attribute<T>(location, offsetof(Vertex, member))`.

## Resource contracts

Shaders can either **capture** runtime handles in their lambda (bound automatically by `pipeline.bind(vb, ib)`) or declare explicit named slots with `ResourceContract`—which can also be shared with compute kernels via `make_kernel<Dim, Contract>`:

```cpp
using ImageRead = ResourceContract<Resource<"image", TextureRead<float4>>>;

auto fs = graphics::fragment_shader<Varyings, ImageRead>([](auto in, Resources<ImageRead> res) {
    return res.get<"image">().read(dsl::make_uint2(0u, 0u));
});

// At draw time:
auto draw = pipeline.bind(vb, ib, ResourceSet<EmptyResources>{},
                          bind_resources<ImageRead>(bind<"image">(shared_tex)));
```

Missing, duplicate, or mismatched resource names/types fail at C++ compile time. Pass `vertex_shader<Vertex, Varyings, Contract>` or `fragment_shader<Varyings, Contract>` to attach explicit contracts to structured shaders.

## Vertex layouts and pipeline state

`PipelineDesc` configures fixed raster state:

| Field | Values / default |
| --- | --- |
| `cull` | `CullMode::none` (default), `front`, `back` |
| `front_face` | `FrontFace::counter_clockwise` (default), `clockwise` |
| `blend.enabled` | `false` (default); `true` enables standard alpha blending (`src * src.a + dst * (1 - src.a)` for RGB and alpha) |
| `depth.enabled` | `false` (default) |
| `depth.write_enabled` | `true` (default, when depth is enabled) |
| `depth.compare` | `CompareFunction::less` (default), `less_equal`, `always` |

`pipeline.generated_source()` exposes generated MSL (Metal) or SPIR-V disassembly (Vulkan). Offline graphics MSL generation is available independently via `<runes/codegen/msl_graphics.hpp>` (`Runes::CodegenMSLGraphics`, `codegen::compile_graphics_msl`).

## Render passes

`RenderEncoder` records one or more render passes:

```cpp
graphics::RenderEncoder render;
graphics::RenderPassDesc pass{.clear_color = {0.05f, 0.05f, 0.08f, 1.f}, .clear_depth = 1.f};
render.begin_pass(color_target, pass, &depth_target);
render.set_viewport({0.f, 0.f, float(w), float(h), 0.f, 1.f});
render.set_scissor({0u, 0u, w, h});
render.draw_indexed(pipeline.bind(vb, ib), index_count, /*first_index=*/0u, /*instance_count=*/1u);
render.end_pass();
```

- `color_target` and optional `depth_target` must match in extent.
- A depth-enabled pipeline requires a `DepthTarget *` in `begin_pass`.
- An attachment active in a pass cannot simultaneously be read as a shader texture inside that pass; use separate passes when feeding one draw's output into another.
- Close every pass with `end_pass()` before submitting or appending.

## Shared command submission

Submit standalone raster passes with `graphics_device.submit(std::move(render))` (or `submit(stream, std::move(render))`), or splice them directly into a compute `CommandEncoder` with `graphics_device.append(commands, std::move(render))`:

```cpp
CommandEncoder commands;
commands.dispatch(compute_producer(...), DispatchSize::two(w, h));
graphics.append(commands, std::move(render)); // reads compute texture, writes render target
commands.dispatch(compute_consumer(target.texture(), ...), count);
auto sub = compute.submit(std::move(commands));
```

Runes tracks whole-resource dependencies across compute, raster, and transfer commands in one submission with no CPU round-trip. See `examples/11_shared_resources.cpp` for a runnable compute → raster → compute pipeline.

## Current limits

- Native raster execution supports **Metal** and **Vulkan** (no Interpreter or CPU rasterizer).
- Exposes one interleaved vertex buffer, indexed/instanced triangles, one RGBA32F color attachment, and optional Depth32F.
- No MSAA, stencil buffer, custom blend equations, geometry/tessellation stages, or automatic mip derivatives (`sample_level` takes explicit LOD).
- Compute-only operations (`threadgroup_barrier`, `ThreadgroupArray`, `dispatch_id`) are not available in raster stages.
