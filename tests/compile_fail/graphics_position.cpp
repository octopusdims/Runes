#include <runes/graphics.hpp>

struct Varyings { runes::float2 position; };
RUNES_STRUCT(Varyings, position);
auto invalid = runes::graphics::fragment_shader<Varyings>([](auto) { return runes::float4{}; });
