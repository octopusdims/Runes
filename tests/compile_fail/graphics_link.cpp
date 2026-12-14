#include <runes/graphics.hpp>

struct Vertex { runes::float4 position; };
struct Out { runes::float4 color; };
struct In { runes::float4 uv; };
RUNES_STRUCT(Vertex, position);
RUNES_STRUCT(Out, color);
RUNES_STRUCT(In, uv);

void invalid(runes::graphics::Device &device) {
    auto vs = runes::graphics::vertex_shader<Vertex, Out>([](auto v, auto o) {
        o.position = v.position;
        o.color = v.position;
    });
    auto fs = runes::graphics::fragment_shader<In>([](auto v) { return v.uv; });
    (void)device.compile(vs, fs);
}
