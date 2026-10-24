#include <runes/dsl.hpp>

enum class InvalidTag : int { Value = -1 };
void record() {
    runes::Kernel1D kernel = [] { runes::dispatch<InvalidTag::Value>(runes::dispatch_id().x, [] {}, []<auto> {}); };
}
