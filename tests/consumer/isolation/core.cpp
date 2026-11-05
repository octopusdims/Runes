#include <runes/core.hpp>
#include <array>
struct Sample {
    float weight;
    std::array<float, 2> values;
};
RUNES_STRUCT(Sample, weight, values);
int main() {
    static_assert(runes::RegisteredStruct<Sample>);
    constexpr auto type = runes::type_of<Sample>();
    static_assert(type.is_aggregate());
    static_assert(runes::storage_member(type, runes::type_of<float>(), offsetof(Sample, weight)));
    if (type.size_bytes() != sizeof(Sample) || type.to_string() != "Sample") return 1;
    if (runes::type_of<runes::float3>().size_bytes() != 16) return 2;
    runes::Error error{.code = runes::ErrorCode::invalid_program, .message = "core only"};
    return error.describe().find("core only") == std::string::npos;
}
