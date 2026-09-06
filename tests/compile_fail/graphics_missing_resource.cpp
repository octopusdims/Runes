#include <runes/graphics.hpp>

using namespace runes;
using Contract = graphics::ResourceContract<
    graphics::Resource<"image", TextureRead<float4>>>;

int main() {
    auto resources = graphics::bind_resources<Contract>();
    (void)resources;
}

