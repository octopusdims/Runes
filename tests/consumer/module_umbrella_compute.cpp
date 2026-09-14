#include <runes/compute.hpp>

void use_compute_umbrella() {
    runes::Kernel1D kernel = [] {
        auto dispatch = runes::dispatch_id();
        auto dispatch_extent = runes::dispatch_size();
        auto thread = runes::thread_id();
        auto group = runes::threadgroup_id();
        auto group_extent = runes::threadgroup_size();
        runes::ThreadgroupArray<float, 4> shared;
        shared.write(0u, 1.f);
        runes::threadgroup_barrier();
        (void)dispatch; (void)dispatch_extent; (void)thread;
        (void)group; (void)group_extent;
    };
    runes::Kernel2D kernel_2d = [] {};
    runes::Kernel3D kernel_3d = [] {};
    (void)kernel; (void)kernel_2d; (void)kernel_3d;
}
