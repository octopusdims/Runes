# Mipmaps and texture tables

## Allocate and populate an image

`Texture2D<float4>` stores linear RGBA32F texels. The two-argument factory
allocates a single level. To build a pyramid from row-major host data, pass
the number of levels to the same factory. This example assumes a `Device`
named `device` and a span of `width * height` pixels named `pixels`.

```cpp
using namespace runes;

const auto levels = generate_mip_chain(width, height, pixels);
auto image = device.create_texture2d<float4>(
    width, height, static_cast<std::uint32_t>(levels.size()));
for (std::uint32_t l = 0; l < image.mip_count(); ++l) {
    if (auto upload = image.upload_level(l, levels[l]); !upload)
        throw std::runtime_error{upload.error().describe()};
}
```

Each dimension halves with integer division down to one. A 5 by 3 image
has levels 5 by 3, 2 by 1 and 1 by 1. You can allocate any nonempty prefix.
An invalid level count throws `std::invalid_argument`. The host generator
includes level zero and weights overlapping source texels by area so odd
edges contribute. It performs no color conversion or alpha premultiplication.
Regenerate or upload lower-resolution levels after changing the base image.

`width(l)` and `height(l)` report a level's size or zero for a missing level.
`upload_level` and `download_level` return errors for invalid levels. Uploads
must cover exactly one level. `upload`, `download`, integer-coordinate device
reads and writes, and raster attachments use level zero.

## Sample an explicit level

```cpp
auto sampler = device.create_sampler({
    .filter = TextureFilter::linear,
    .address_u = TextureAddressMode::repeat,
    .address_v = TextureAddressMode::clamp_to_edge,
    .mip_filter = TextureFilter::linear,
});
Kernel1D sample = [image, sampler](BufferRead<float2> coords, BufferRead<float> lods,
                                   BufferWrite<float4> output) {
    const auto i = dispatch_id().x;
    output.write(i, image->sample_level(sampler, coords.read(i), lods.read(i)));
};
```

Dispatch one lane per coordinate and supply matching LOD and output sizes.
`TextureRead<float4>` plus `SamplerRef` work as explicit parameters with the
same `sample_level` operation. Use normalized UV coordinates and finite float
LODs. LOD is clamped to the allocated levels of the selected image. `filter`
selects nearest or bilinear sampling within a level. `mip_filter` defaults to
nearest. Linear mip filtering blends adjacent levels, so an LOD of 1.25 gives
level one weight 0.75 and level two weight 0.25 when both are present.

## Select a texture per lane

A `TextureTable<float4>` captures a fixed, nonempty array of images. Their
dimensions and mip counts may differ. The table retains the images, including
after their original host handles are destroyed. Recreate the table when
membership changes. The number of slots is part of the shader signature.

```cpp
const auto caps = device.texture_table_features();
if (!caps.enabled || images.size() > caps.max_count)
    throw std::runtime_error{"texture table unavailable or too large"};
auto created = device.create_texture_table(images);
if (!created) throw std::runtime_error{created.error().describe()};
auto table = *created;
Kernel1D lookup = [table, sampler](BufferRead<std::uint32_t> ids, BufferWrite<float4> out) {
    const auto i = dispatch_id().x;
    const auto id = ids.read(i);
    out.write(i, table->sample_level_or(id, sampler, float2{0.5f, 0.5f}, 0.f, float4{}));
};
```

`images` is a contiguous range of nonempty `Texture2D<float4>` handles from
the same device. `table.size()` is known at recording time. Use `sample_level`
only for indices in range. The interpreter reports `out_of_bounds` for an
invalid index. `sample_level_or` guards the access on every backend. Never
write a table member through a second binding or render into it during the
same operation.

`supported` describes hardware or backend support, `enabled` describes the
current device and `max_count` bounds a single array. Total resource limits
still apply across all shader bindings. The interpreter supplies reference
sampling. Vulkan requires nonuniform sampled image array indexing. Metal
uses Tier 2 argument buffers. LLVM CPU supports explicit mip sampling of
individual images. On devices with tables disabled, creation returns
`ErrorCode::unsupported`. Applications can select their own fallback before
recording a kernel.
