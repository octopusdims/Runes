// 03_structs_and_dispatch.cpp
// Data-oriented Runes 0.3 compute: registered structs (`RUNES_STRUCT`),
// binding groups (`RUNES_BINDING_GROUP`), immutable buffers, Callables with
// mutable `Var<T>&` references, and tag-based polymorphic `DispatchTable`.
//
// Usage: runes-structs-dispatch [--backend interpreter|cpu|vulkan|metal]

#include "common/example_helpers.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>

using namespace runes;
using namespace runes::examples;

enum class ForceKind : std::uint32_t { gravity = 0, drag = 1, spring = 2 };

struct Particle {
    float3 position;
    float3 velocity;
    std::uint32_t force_kind;
    float mass;
};
RUNES_STRUCT(Particle, position, velocity, force_kind, mass);

struct SimPass {
    ReadBuffer<Particle> input;
    WriteBuffer<Particle> output;
    float dt;
};
RUNES_BINDING_GROUP(SimPass, input, output, dt);

// Host-side implementation types for `DispatchTable`. Only the compiled device
// expressions are emitted; no vtables or host objects exist on the device.
struct GravityForce {
    static constexpr ForceKind tag = ForceKind::gravity;
    static Float3 acceleration(Value<Particle>, Float3 origin) {
        (void)origin;
        return float3{0.f, -9.8f, 0.f};
    }
};

struct DragForce {
    static constexpr ForceKind tag = ForceKind::drag;
    static Float3 acceleration(Value<Particle> p, Float3) {
        return p.velocity * (-0.5f / p.mass);
    }
};

struct SpringForce {
    static constexpr ForceKind tag = ForceKind::spring;
    static Float3 acceleration(Value<Particle> p, Float3 origin) {
        return (origin - p.position) * (4.0f / p.mass);
    }
};

using ForceTable = DispatchTable<GravityForce, DragForce, SpringForce>;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        auto device = create_device_or_skip(backend);

        // Reusable Callable taking a mutable `Var<Particle>&` by reference.
        Callable<void(Var<Particle> &, float3, float)> integrate =
            [](Var<Particle> &p, Float3 accel, Float dt) {
                p.velocity += accel * dt;
                p.position += p.velocity * dt;
            };

        const std::array<float3, 1> anchor_host{float3{0.f, 2.f, 0.f}};
        auto anchor = require(device.create_immutable_buffer<float3>(std::span{anchor_host}));

        // Restrict dispatch to the force kinds actually present in the scene.
        const std::array<std::uint32_t, 3> active_tags{
            static_cast<std::uint32_t>(ForceKind::gravity),
            static_cast<std::uint32_t>(ForceKind::drag),
            static_cast<std::uint32_t>(ForceKind::spring),
        };
        const DispatchCandidates active{active_tags};

        Kernel1D step = [integrate, anchor, active](BindingGroup<SimPass> pass) {
            set_block_size(64);
            const auto i = dispatch_id().x;
            if_(i < pass.output.size(), [&] {
                const auto current = pass.input.read(i);
                const auto origin = anchor->read(0u);
                const auto accel = ForceTable::dispatch(
                    current.force_kind, active,
                    [] { return Float3{0.f}; },
                    [&]<typename Impl> { return Impl::acceleration(current, origin); });
                auto next = clone(current);
                integrate(next, accel, pass.dt);
                pass.output.write(i, next);
            });
        };

        const Shader1D<BindingGroup<SimPass>> shader = require(device.compile(step));

        const std::array<Particle, 3> initial{{
            {.position = {0.f, 10.f, 0.f}, .velocity = {1.f, 0.f, 0.f},
             .force_kind = static_cast<std::uint32_t>(ForceKind::gravity), .mass = 1.f},
            {.position = {1.f, 0.f, 0.f}, .velocity = {4.f, 0.f, 0.f},
             .force_kind = static_cast<std::uint32_t>(ForceKind::drag), .mass = 2.f},
            {.position = {0.f, 0.f, 0.f}, .velocity = {0.f, 0.f, 0.f},
             .force_kind = static_cast<std::uint32_t>(ForceKind::spring), .mass = 2.f},
        }};

        auto in_buf = require(device.create_buffer<Particle>(std::span{initial}));
        auto out_buf = device.create_buffer<Particle>(initial.size());
        constexpr float dt = 0.5f;

        CommandEncoder commands;
        require(commands.dispatch(shader(SimPass{in_buf, out_buf, dt}),
                                  static_cast<std::uint32_t>(initial.size())));
        require(require(device.submit(std::move(commands))).wait());

        const auto stepped = require(out_buf.download());
        check(stepped.size() == 3, "unexpected particle count");
        // Particle 0 (gravity): v = (1, -4.9, 0), p = (0.5, 7.55, 0)
        check_near(stepped[0].velocity.y(), -4.9f, 1e-4f, "gravity vy");
        check_near(stepped[0].position.y(), 7.55f, 1e-4f, "gravity py");
        // Particle 1 (drag): a = (-1, 0, 0), v = (3.5, 0, 0), p = (2.75, 0, 0)
        check_near(stepped[1].velocity.x(), 3.5f, 1e-4f, "drag vx");
        check_near(stepped[1].position.x(), 2.75f, 1e-4f, "drag px");
        // Particle 2 (spring toward (0,2,0)): a = (0, 4, 0), v = (0, 2, 0), p = (0, 1, 0)
        check_near(stepped[2].velocity.y(), 2.0f, 1e-4f, "spring vy");
        check_near(stepped[2].position.y(), 1.0f, 1e-4f, "spring py");

        std::cout << device.name() << ": stepped " << stepped.size()
                  << " particles through RUNES_STRUCT + BindingGroup + DispatchTable\n";
    });
}
