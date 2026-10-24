#include <runes/dsl.hpp>

void record() {
    runes::Kernel1D kernel = [] { runes::dispatch<0x100000000ull>(runes::dispatch_id().x, [] {}, []<auto> {}); };
}
