#include <runes/graphics.hpp>

struct Inner { runes::float2 uv; };
RUNES_STRUCT(Inner, uv);
struct Outer { Inner nested; };
RUNES_STRUCT(Outer, nested);

auto invalid = runes::graphics::vertex_layout<Outer>();
