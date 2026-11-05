#include <runes/interop/common.hpp>

int main() {
    auto status = runes::interop::ProducerStatus::create();
    if (!status || !status->valid() || !status->complete()) return 1;
    if (status->complete()) return 2;
    if (runes::interop::use(runes::Buffer<float>{}, runes::ResourceAccess::read)) return 3;
    return 0;
}
