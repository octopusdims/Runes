#include <runes/core.hpp>
#include <array>
struct Sample {
    float weight;
    std::array<float, 2> values;
};
RUNES_STRUCT(Sample, weight, values);
int main() {
    static_assert(runes::RegisteredStruct<Sample>);
    runes::Error error{.code = runes::ErrorCode::invalid_program, .message = "core only"};
    return error.describe().find("core only") == std::string::npos;
}
