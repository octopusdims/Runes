#include <runes/runtime.hpp>

struct ResourceField {
    runes::Buffer<float> value;
};
RUNES_STRUCT(ResourceField, value);
runes::Value<ResourceField> invalid;
