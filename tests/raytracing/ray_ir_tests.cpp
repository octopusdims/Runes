#include "../common/recording.hpp"
#include <runes/dsl.hpp>
#include <runes/raytracing/capture.hpp>
#include <runes/backends/interpreter.hpp>
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <algorithm>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
}
#ifdef RUNES_TEST_MSL
std::size_t count_occurrences(std::string_view source, std::string_view needle) {
    std::size_t count = 0, position = 0;
    while ((position = source.find(needle, position)) != std::string_view::npos) {
        ++count;
        position += needle.size();
    }
    return count;
}
#endif
template <typename M>
concept TraceMask = requires(AccelRef accel, Ray ray, M mask) {
    accel.trace_closest(ray, mask);
    accel.occluded(ray, mask);
};
enum class Mask : unsigned { all = 255 };
static_assert(TraceMask<unsigned> && TraceMask<UInt> && !TraceMask<float> && !TraceMask<Bool> && !TraceMask<Mask>);

Ray ray() { return {float3{0.f, 0.f, 1.f}, float3{0.f, 0.f, -1.f}, 0.f, 100.f}; }

void contracts() {
    Kernel1D kernel = [](AccelRef accel, BufferWrite<float> out) {
        const auto hit = trace_closest(accel, ray());
        out.write(0u, hit.t);
        out.write(1u, hit.t + cast<float>(hit.instance_index));
        out.write(2u, cast<float>(occluded(accel, ray(), 0xffu)));
    };
    check(!kernel.build_error(), "ray trace recording failed");
    const auto &f = runes::tests::executable(kernel);
    const auto trace = std::find_if(f.nodes.begin(), f.nodes.end(), [](const auto &node) {
                           return node.kind == ir::NodeKind::trace_closest;
                       })->id;
    const auto projection = std::find_if(f.nodes.begin(), f.nodes.end(), [](const auto &node) {
                                return node.kind == ir::NodeKind::trace_result;
                            })->id;
    const auto any = std::find_if(f.nodes.begin(), f.nodes.end(), [](const auto &node) {
                         return node.kind == ir::NodeKind::trace_occluded;
                     })->id;
    const auto &statements = f.block(f.entry_block).statements;
    const auto anchor =
        std::find_if(statements.begin(), statements.end(),
                     [&](const auto &statement) {
                         return statement.kind == ir::StatementKind::expression && statement.operands[0] == trace;
                     }) -
        statements.begin();
    check(!f.node(trace).location.file.empty() && !f.node(projection).location.file.empty(),
          "trace has no source location");
    check(ir::dump(f).find("accel<void,read>") != std::string::npos &&
              ir::dump(f).find("trace_closest") != std::string::npos &&
              ir::dump(f).find("[field=distance]") != std::string::npos,
          "ray IR dump is incomplete");
    auto different = f;
    for (auto &node : different.nodes) {
        if (node.kind == ir::NodeKind::trace_result &&
            node.index == static_cast<std::uint32_t>(runes::TraceResultKind::instance_id)) {
            node.index = static_cast<std::uint32_t>(runes::TraceResultKind::primitive_id);
        }
    }
    require(ir::validate(different));
    check(ir::stable_hash(f) != ir::stable_hash(different), "trace field omitted from hash");
    auto invalid = f;
    invalid.entry = runes::EntryKind::vertex;
    invalid.dimensions = 0;
    check(!ir::validate(invalid), "acceleration structure accepted by a raster entry");
    invalid = f;
    invalid.node(trace).index = 1u;
    check(!ir::validate(invalid), "trace accepted a buffer as its acceleration structure");
    invalid = f;
    invalid.parameters[0].element_type = runes::type_of<float>();
    check(!ir::validate(invalid), "acceleration structure accepted a value element type");
    invalid = f;
    invalid.parameters[0].access = runes::ResourceAccess::read_write;
    check(!ir::validate(invalid), "acceleration structure accepted write access");
    invalid = f;
    invalid.node(trace).operands[2] = f.node(trace).operands[0];
    check(!ir::validate(invalid), "trace accepted a float4 mask");
    invalid = f;
    invalid.node(trace).operands[3] = f.node(trace).operands[0];
    check(!ir::validate(invalid), "trace accepted an extra operand");
    invalid = f;
    invalid.node(projection).operands[0] = any;
    check(!ir::validate(invalid), "occlusion trace accepted a hit projection");
    invalid = f;
    invalid.node(projection).index = 100u;
    check(!ir::validate(invalid), "unknown trace result field accepted");
    invalid = f;
    invalid.node(projection).type = runes::type_of<std::uint32_t>();
    check(!ir::validate(invalid), "trace field accepted a wrong result type");
    invalid = f;
    const auto cyclic_origin = static_cast<ir::NodeId>(invalid.nodes.size());
    invalid.nodes.push_back(ir::Node{.id = cyclic_origin,
                                     .kind = ir::NodeKind::construct,
                                     .type = runes::type_of<float4>(),
                                     .operands = {projection, projection, projection, projection},
                                     .immediate = {4u}});
    invalid.node(trace).operands[0] = cyclic_origin;
    check(!ir::validate(invalid), "cyclic trace result graph accepted");
    invalid = f;
    invalid.block(f.entry_block).statements.erase(invalid.block(f.entry_block).statements.begin() + anchor);
    check(!ir::validate(invalid), "trace result used without an execution anchor");
    invalid = f;
    invalid.block(f.entry_block)
        .statements.insert(invalid.block(f.entry_block).statements.begin() + anchor, statements[anchor]);
    check(!ir::validate(invalid), "trace accepted multiple execution anchors");
    invalid = f;
    std::swap(invalid.block(f.entry_block).statements[0], invalid.block(f.entry_block).statements[anchor]);
    check(!ir::validate(invalid), "trace accepted operands before their declarations");
    auto recorded = kernel.ast_function();
    auto *recorded_body = &recorded;
    auto &recorded_statements = recorded_body->block(recorded_body->entry_block).statements;
    const auto recorded_anchor =
        std::find_if(recorded_statements.begin(), recorded_statements.end(), [&](const auto &statement) {
            return statement.kind == ast::StatementKind::expression &&
                   recorded_body->node(statement.operands[0]).kind == ast::ExpressionKind::trace_closest;
        });
    recorded_statements.erase(recorded_anchor);
    check(!ast::validate(recorded), "recorded graph accepted an unanchored trace");
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(f));
    check(msl.bindings.parameters[0].kind == runes::ParameterKind::acceleration_structure &&
              msl.bindings.parameters[0].slot == 0u && msl.bindings.parameters[1].slot == 1u &&
              msl.bindings.metadata_buffer_slot == 2u,
          "MSL acceleration structure buffer binding is incorrect");
    check(msl.source.find("RunesAccelArgument arg0 [[buffer(0)]]") != std::string::npos &&
              msl.source.find("intersection_query<instancing, triangle_data>") != std::string::npos &&
              msl.source.find("get_committed_user_instance_id()") != std::string::npos &&
              msl.source.find("get_committed_triangle_barycentric_coord()") != std::string::npos,
          "MSL trace lowering is incomplete");
    check(count_occurrences(msl.source, " = runes_trace_closest(") == 1u &&
              count_occurrences(msl.source, " = runes_trace_occluded(") == 1u,
          "MSL trace result projection executes a second query");
    check(msl.source.find("mask & 0xffu") != std::string::npos &&
              msl.source.find("accept_any_intersection(false)") != std::string::npos &&
              msl.source.find("accept_any_intersection(true)") != std::string::npos,
          "MSL ray mask or first-hit policy is missing");
    const auto result_name = "runes_trace" + std::to_string(trace);
    const auto result_declaration = msl.source.find("RunesTraceResult " + result_name + ";");
    const auto result_assignment = msl.source.find(result_name + " = runes_trace_closest(");
    check(result_declaration != std::string::npos && result_declaration < result_assignment &&
              msl.source.find("void runes_expr") == std::string::npos,
          "MSL ray results are not valid hoisted numeric snapshots");
#endif
    auto cpu = interpreter::create_device();
    const auto compiled = cpu.compile(kernel);
    // Preparation compacts nodes independently of the generic inspection IR.
    // The diagnostic must identify the same source trace, not reuse its old ID.
    check(!compiled && compiled.error().code == ErrorCode::unsupported &&
              compiled.error().node_id != ir::invalid_node &&
              compiled.error().location.file == f.node(trace).location.file &&
              compiled.error().location.line == f.node(trace).location.line &&
              compiled.error().location.column == f.node(trace).location.column,
          "interpreter silently accepted hardware ray tracing");
#ifdef RUNES_TEST_SPIRV
    const auto spv = require(codegen::compile_spirv(f));
    check(spv.parameters[0].kind == codegen::SpirvResourceKind::acceleration_structure,
          "SPIR-V acceleration structure descriptor missing");
    check(spv.assembly.find("OpCapability RayQueryKHR") != std::string::npos &&
              spv.assembly.find("OpRayQueryGetIntersectionInstanceIdKHR") != std::string::npos &&
              spv.assembly.find("OpRayQueryGetIntersectionBarycentricsKHR") != std::string::npos,
          "SPIR-V trace lowering is incomplete");
    std::size_t count = 0, pos = 0;
    while ((pos = spv.assembly.find("OpRayQueryInitializeKHR", pos)) != std::string::npos) {
        ++count;
        ++pos;
    }
    check(count == 2, "trace result projection executes a second query");
#endif
    // Unreferenced nodes retain the global type/resource contract, while
    // unreachable statements deliberately need not have validated operands.
    auto unreferenced = f;
    for (auto &block : unreferenced.blocks) {
        block.statements.clear();
    }
    require(ir::validate(unreferenced));
#ifdef RUNES_TEST_MSL
    const auto unused_msl = require(codegen::compile_msl(unreferenced));
    check(unused_msl.source.find("intersection_query") == std::string::npos &&
              unused_msl.source.find("RunesTraceResult") == std::string::npos,
          "unreferenced trace introduced MSL traversal or result storage");
#endif
#ifdef RUNES_TEST_SPIRV
    const auto unused_spv = require(codegen::compile_spirv(unreferenced));
    check(unused_spv.assembly.find("OpRayQueryInitializeKHR") == std::string::npos,
          "unreferenced trace executed without a statement anchor");
#endif
    unreferenced.parameters[0] = runes::Parameter{.kind = runes::ParameterKind::buffer,
                                                  .element_type = runes::type_of<float>(),
                                                  .access = runes::ResourceAccess::read};
    check(!ir::validate(unreferenced),
          "unreferenced trace accepted a missing acceleration structure resource");
#ifdef RUNES_TEST_MSL
    check(!codegen::compile_msl(unreferenced), "MSL accepted a missing acceleration structure");
#endif
#ifdef RUNES_TEST_SPIRV
    check(!codegen::compile_spirv(unreferenced),
          "unreferenced SPIR-V trace accepted a missing acceleration structure resource");
#endif
    Kernel1D empty = [] {};
    auto unreachable = runes::tests::executable(empty);
    unreachable.blocks.push_back(ir::Block{
        .id = static_cast<ir::BlockId>(unreachable.blocks.size()),
        .statements = {ir::Statement{.kind = ir::StatementKind::expression,
                                     .operands = {0u, ir::invalid_node, ir::invalid_node, ir::invalid_node}}}});
    require(ir::validate(unreachable));
#ifdef RUNES_TEST_MSL
    const auto unreachable_msl = require(codegen::compile_msl(unreachable));
    check(unreachable_msl.source.find("metal_raytracing") == std::string::npos &&
              unreachable_msl.source.find("RunesTraceResult") == std::string::npos,
          "unreachable statement introduced MSL ray query storage or capabilities");
#endif
#ifdef RUNES_TEST_SPIRV
    const auto unreachable_spv = require(codegen::compile_spirv(unreachable));
    check(unreachable_spv.assembly.find("RayQuery") == std::string::npos,
          "unreachable statement introduced ray query storage or capabilities");
#endif
}

void callables_and_scopes() {
    Callable<Hit(AccelRef, Ray)> closest = [](AccelRef accel, Ray value) {
        const auto hit = accel.trace_closest(value);
        if_(hit.hit, [&] { return_(hit); });
        return hit;
    };
    Callable<Ray(Ray)> offset = [](Ray value) {
        return Ray{value.origin, value.direction, next_float_up(sqrt(value.t_min * value.t_min)), value.t_max};
    };
    check(!closest.build_error() && !offset.build_error(), "Ray/Hit Callable recording failed");
    Kernel1D kernel = [closest, offset](AccelRef accel, BufferWrite<float> out) {
        Ray value = ray();
        const auto saved = closest(accel, value);
        const Ray moved_origin{float3{10.f, 0.f, 0.f}, value.direction, value.t_min, value.t_max};
        for_(3u, [&](UInt i) {
            const auto moved = offset(moved_origin);
            const auto hit = closest(accel, moved);
            if_(hit.hit, [&] { out.write(i, hit.t); });
        });
        out.write(3u, saved.t);
    };
    if (kernel.build_error()) {
        throw std::runtime_error{kernel.build_error()->describe()};
    }
    require(ir::validate(runes::tests::executable(kernel)));
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(runes::tests::executable(kernel)));
    check(count_occurrences(msl.source, " = runes_trace_closest(") == 2u,
          "MSL Callable expansion repeated a closest query for a result projection");
    const auto kernel_entry = msl.source.find("kernel void ");
    const auto loop = msl.source.find("    for (", kernel_entry);
    check(kernel_entry != std::string::npos && loop != std::string::npos &&
              msl.source.find("    RunesTraceResult runes_trace", kernel_entry) < loop,
          "MSL loop query result declaration was not hoisted");
#endif
#ifdef RUNES_TEST_SPIRV
    (void)require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    std::optional<Value<float>> escaped_hit;
    Kernel1D escaped = [&](AccelRef accel, BufferWrite<float> out) {
        if_(def(true), [&] { escaped_hit.emplace(accel.trace_closest(ray()).t); });
        out.write(0u, *escaped_hit);
    };
    check(escaped.build_error().has_value(), "hit escaped its branch scope");
    std::optional<AccelRef> escaped_accel;
    Kernel1D first = [&](AccelRef accel) { escaped_accel.emplace(accel); };
    Kernel1D second = [&] { (void)escaped_accel->occluded(ray()); };
    check(!first.build_error() && second.build_error(), "acceleration proxy escaped its recording context");
}

void capture_contracts() {
    auto device = interpreter::create_device();
    auto state = std::make_shared<rhi::AccelerationStructureState>();
    state->kind = rhi::AccelerationStructureState::Kind::instances;
    state->owner = device.implementation();
    state->device_id = device.id();
    const rhi::ResourceBinding binding{.kind = runes::ParameterKind::acceleration_structure,
                                       .acceleration_structure = state};
    const raytracing::detail::CapturedAccel accel{binding};
    Callable<Hit(Ray)> closest = [accel](Ray value) { return accel->trace_closest(value); };
    check(!closest.build_error(), "acceleration capture in Callable failed");
    Kernel1D kernel = [accel, closest](BufferWrite<float> out) {
        out.write(0u, closest(ray()).t);
        out.write(1u, cast<float>(accel->occluded(ray())));
    };
    check(!kernel.build_error() && runes::tests::bindings(kernel).size() == 1u,
          "acceleration capture did not deduplicate");
    check(runes::tests::bindings(kernel)[0].parameter_index == 1u &&
              runes::tests::executable(kernel).parameters[1].kind == runes::ParameterKind::acceleration_structure,
          "captured acceleration parameter remapping failed");
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(runes::tests::executable(kernel)));
    check(msl.source.find("RunesAccelArgument arg1 [[buffer(1)]]") != std::string::npos,
          "MSL captured acceleration structure binding is incorrect");
#endif
    require(
        detail::validate_captures(runes::tests::bindings(kernel), runes::tests::executable(kernel).parameters, 1u, device.id()));
    auto other = interpreter::create_device();
    check(!detail::validate_captures(runes::tests::bindings(kernel), runes::tests::executable(kernel).parameters, 1u, other.id()),
          "cross-device acceleration capture accepted");
#ifdef RUNES_TEST_SPIRV
    (void)require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    const raytracing::detail::CapturedAccel empty{
        rhi::ResourceBinding{.kind = runes::ParameterKind::acceleration_structure}};
    Kernel1D invalid = [empty] { (void)empty->occluded(ray()); };
    check(invalid.build_error().has_value(), "empty acceleration capture accepted");
    state->kind = rhi::AccelerationStructureState::Kind::triangles;
    Kernel1D blas = [accel] { (void)accel->occluded(ray()); };
    check(blas.build_error().has_value(), "triangle BLAS accepted as an instance acceleration capture");
}

void argument_buffer_acceleration() {
    Kernel1D kernel = [](AccelRef accel, BufferWrite<float> out) {
        out.write(0u, accel.trace_closest(ray()).t);
        out.write(1u, cast<float>(accel.occluded(ray())));
    };
    auto function = runes::tests::executable(kernel);
    for (unsigned i = 2u; i < 32u; ++i) {
        function.parameters.push_back({.name = "arg" + std::to_string(i),
                                       .kind = runes::ParameterKind::uniform,
                                       .element_type = runes::type_of<float>()});
    }
    require(ir::validate(function));
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(function));
    check(msl.bindings.uses_argument_buffer && msl.bindings.metadata_buffer_slot == 1u &&
              msl.source.find("RunesAccelArgument arg0 [[id(0)]]") != std::string::npos,
          "high-resource ray kernel did not place its acceleration structure in the argument buffer");
    check(count_occurrences(msl.source, " = runes_trace_closest(") == 1u &&
              count_occurrences(msl.source, " = runes_trace_occluded(") == 1u,
          "argument-buffer lowering duplicated or omitted a ray query");
#endif
#ifdef RUNES_TEST_SPIRV
    (void)require(codegen::compile_spirv(function));
#endif
}
} // namespace

int main() {
    try {
        contracts();
        callables_and_scopes();
        capture_contracts();
        argument_buffer_acceleration();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
