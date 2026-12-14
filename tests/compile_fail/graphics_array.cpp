#include <runes/graphics.hpp>

struct Varyings { float uv[2]; };
RUNES_STRUCT(Varyings, uv);
auto invalid = runes::graphics::fragment_shader<Varyings>([](auto) { return runes::float4{}; });
