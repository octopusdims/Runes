#include "backends/vulkan/vulkan_loader.hpp"

#include <atomic>
#include <barrier>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

namespace {
std::atomic<unsigned> wrong_instance{0};
VkInstance instance(unsigned index) { return reinterpret_cast<VkInstance>(std::uintptr_t{index}); }
VkDevice device(unsigned index) { return reinterpret_cast<VkDevice>(std::uintptr_t{index}); }
VkResult VKAPI_CALL submit_a(VkQueue, std::uint32_t, const VkSubmitInfo2 *, VkFence) { return VK_SUCCESS; }
VkResult VKAPI_CALL submit_b(VkQueue, std::uint32_t, const VkSubmitInfo2 *, VkFence) { return VK_SUCCESS; }
template <unsigned Index>
PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice handle, const char *name) {
    if (handle != device(Index)) ++wrong_instance;
    if (std::string_view{name} == "vkQueueSubmit2")
        return reinterpret_cast<PFN_vkVoidFunction>(Index == 1 ? submit_a : submit_b);
    return nullptr;
}
PFN_vkVoidFunction VKAPI_CALL instance_proc(VkInstance handle, const char *name) {
    if (std::string_view{name} != "vkGetDeviceProcAddr") return nullptr;
    return reinterpret_cast<PFN_vkVoidFunction>(handle == instance(1) ? device_proc<1> : device_proc<2>);
}
VolkInstanceTable load_instance(unsigned index) {
    VolkInstanceTable table{};
    std::scoped_lock lock{runes::vulkan::detail::loader_mutex()};
    volkLoadInstanceTable(&table, instance(index));
    return table;
}
bool load_device(unsigned index, const VolkInstanceTable &instance_table) {
    VolkDeviceTable table{};
    runes::vulkan::detail::load_device_table(table, device(index), instance_table.vkGetDeviceProcAddr);
    return table.vkQueueSubmit2 == (index == 1 ? submit_a : submit_b);
}
}

int main() {
    volkInitializeCustom(instance_proc);
    const auto a = load_instance(1);
    const auto b = load_instance(2);
    // B is now the global dispatcher. Loading A must still use A, and must
    // restore B for other serialized loader calls after it returns.
    if (!load_device(1, a) || !load_device(2, b) || wrong_instance != 0 ||
        ::vkGetDeviceProcAddr != b.vkGetDeviceProcAddr) {
        std::cerr << "device-table loading used another instance's dispatcher\n";
        return 1;
    }
    constexpr unsigned worker_count = 8;
    std::barrier start{worker_count};
    std::atomic<unsigned> wrong_table{0};
    std::vector<std::jthread> workers;
    for (unsigned worker = 0; worker != worker_count; ++worker) {
        workers.emplace_back([&, index = worker % 2 + 1] {
            start.arrive_and_wait();
            for (unsigned round = 0; round != 64; ++round) {
                const auto table = load_instance(index);
                std::this_thread::yield();
                if (!load_device(index, table)) ++wrong_table;
            }
        });
    }
    workers.clear(); // jthread joins before checking the counters.
    if (wrong_table != 0 || wrong_instance != 0) {
        std::cerr << "concurrent loader calls crossed instance dispatchers\n";
        return 1;
    }
    std::cout << "Vulkan loader instance isolation passed (512 concurrent loads)\n";
}
