#include <runes/dsl.hpp>

struct PointerField {
    float *value;
};
RUNES_STRUCT(PointerField, value);
runes::Value<PointerField> invalid;
