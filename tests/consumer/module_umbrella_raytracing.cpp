#include <runes/raytracing.hpp>

runes::Hit use_raytracing_umbrella(runes::AccelRef scene, const runes::Ray &ray) {
    (void)runes::occluded(scene, ray);
    return runes::trace_closest(scene, ray);
}
