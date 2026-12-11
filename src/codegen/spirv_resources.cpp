#include "spirv_generator.hpp"
#include "ir/uniformity.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <stdexcept>

namespace runes::codegen::detail {

std::string SpirvGenerator::global(const std::string &tid, const std::string &storage, const std::string &name) {
    auto n = name.empty() ? id() : name;
    auto p = pointer(tid, storage);
    declarations << n << " = OpVariable " << p << ' ' << storage << '\n';
    interfaces.push_back(n);
    return n;
}

std::string SpirvGenerator::builtin(T t, const char *semantic) {
    auto n = global(type(t), "Input");
    annotations << "OpDecorate " << n << " BuiltIn " << semantic << '\n';
    return n;
}

std::string SpirvGenerator::word_pointer(const std::string &buffer, const std::string &index) {
    return result("OpAccessChain", pointer(type(u32), "StorageBuffer"), buffer + ' ' + constant(0) + ' ' + index);
}

std::string SpirvGenerator::float_pointer(const std::string &buffer, const std::string &index) {
    return result("OpAccessChain", pointer(type(f32), "StorageBuffer"), buffer + ' ' + constant(0) + ' ' + index);
}

std::string SpirvGenerator::word(const std::string &buffer, const std::string &index) {
    return load(u32, word_pointer(buffer, index));
}

std::string SpirvGenerator::storage_read(T t, const std::string &buffer, const std::string &byte_offset, bool unaligned,
                                         bool word_bool) {
    std::vector<std::string> components;
    for (unsigned c = 0; c < t.columns; ++c) {
        std::string column;
        for (unsigned l = 0; l < t.lanes; ++l) {
            const auto offset = add(byte_offset, (c * t.column_stride() + l) * (t.is_bool() && !word_bool ? 1u : 4u));
            auto index = value("OpShiftRightLogical", u32, offset + ' ' + constant(2));
            auto v = word(buffer, index);
            if (unaligned && !t.is_bool()) {
                auto shift =
                    value("OpIMul", u32, value("OpBitwiseAnd", u32, offset + ' ' + constant(3)) + ' ' + constant(8));
                auto needs_high = value("OpINotEqual", boolean, shift + ' ' + constant(0));
                auto yes = id(), no = id(), merge = id();
                body << "OpSelectionMerge " << merge << " None\nOpBranchConditional " << needs_high << ' ' << yes << ' '
                     << no << '\n';
                label(yes);
                auto low = value("OpShiftRightLogical", u32, v + ' ' + shift);
                auto high_shift = value("OpISub", u32, constant(32) + ' ' + shift);
                auto high = value("OpShiftLeftLogical", u32, word(buffer, add(index, 1)) + ' ' + high_shift);
                auto combined = value("OpBitwiseOr", u32, low + ' ' + high);
                branch(merge);
                label(no);
                branch(merge);
                label(merge);
                v = value("OpPhi", u32, combined + ' ' + yes + ' ' + v + ' ' + no);
            }
            if (t.is_bool()) {
                if (!word_bool) {
                    auto shift = value("OpIMul", u32,
                                       value("OpBitwiseAnd", u32, offset + ' ' + constant(3)) + ' ' + constant(8));
                    v = value("OpShiftRightLogical", u32, v + ' ' + shift);
                    v = value("OpBitwiseAnd", u32, v + ' ' + constant(255));
                }
                v = cast(u32, boolean, v);
            } else if (t.scalar != S::u32)
                v = value("OpBitcast", {t.scalar}, v);
            if (!column.empty()) column += ' ';
            column += v;
        }
        components.push_back(t.lanes == 1 ? column : value("OpCompositeConstruct", {t.scalar, t.lanes}, column));
    }
    if (t.columns == 1) return components[0];
    std::string all;
    for (auto &v : components) all += v + ' ';
    return value("OpCompositeConstruct", t, all);
}

void SpirvGenerator::storage_write(T t, const std::string &buffer, const std::string &index, const std::string &v) {
    for (unsigned c = 0; c < t.columns; ++c) {
        auto col = t.is_matrix() ? extract({t.scalar, t.lanes}, v, c) : v;
        for (unsigned l = 0; l < t.lanes; ++l) {
            auto scalar = t.lanes == 1 ? col : extract({t.scalar}, col, l);
            if (t.is_bool())
                scalar = cast(boolean, u32, scalar);
            else if (t.scalar != S::u32)
                scalar = value("OpBitcast", u32, scalar);
            store(word_pointer(buffer, add(index, c * t.column_stride() + l)), scalar);
        }
    }
}

std::string SpirvGenerator::array_pointer(bool shared, unsigned index, const std::string &element) {
    auto t = (shared ? f.shared_allocations : f.private_allocations).at(index).element_type;
    return result("OpAccessChain", pointer(type(t), shared ? "Workgroup" : "Function"),
                  (shared ? shared_arrays : private_arrays).at(index) + ' ' + element);
}

const SpirvVarying &SpirvGenerator::varying(unsigned index) const {
    const auto it = std::find_if(options.varyings.begin(), options.varyings.end(),
                                 [&](const auto &v) { return v.logical_location == index; });
    if (it == options.varyings.end()) throw std::runtime_error{"missing SPIR-V stage varying"};
    return *it;
}

void SpirvGenerator::trace(const ir::Node &node) {
    const auto packed_origin = expression(node.operands[0]);
    const auto packed_direction = expression(node.operands[1]);
    const auto mask = expression(node.operands[2]);
    const auto origin = value("OpVectorShuffle", {S::f32, 3}, packed_origin + ' ' + packed_origin + " 0 1 2");
    const auto direction = value("OpVectorShuffle", {S::f32, 3}, packed_direction + ' ' + packed_direction + " 0 1 2");
    const auto tmin = extract(f32, packed_origin, 3);
    const auto tmax = extract(f32, packed_direction, 3);
    const auto accel = result("OpLoad", "%accel_type", args[node.index]);
    const auto &query = ray_queries.at(node.id);
    const auto closest = node.kind == ir::NodeKind::trace_closest;
    if (closest)
        store(ray_results.at(node.id)[3], zero(type({S::f32, 2})));
    // Opaque triangles commit natively; procedural curve candidates report
    // their refined distance. Occlusion terminates on either kind of hit.
    body << "OpRayQueryInitializeKHR " << query << ' ' << accel << ' ' << constant(closest ? 1u : 5u) << ' ' << mask
         << ' ' << origin << ' ' << tmin << ' ' << direction << ' ' << tmax << '\n';
    const auto header = id(), enter = id(), cont = id(), merge = id();
    branch(header);
    label(header);
    const auto more = value("OpRayQueryProceedKHR", boolean, query);
    body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional " << more << ' ' << enter << ' '
         << merge << '\n';
    label(enter);
    const auto candidate_kind = value("OpRayQueryGetIntersectionTypeKHR", u32, query + ' ' + constant(0));
    const auto procedural = value("OpIEqual", boolean, candidate_kind + ' ' + constant(1));
    selection(procedural, [&] {
        const auto committed_kind = value("OpRayQueryGetIntersectionTypeKHR", u32, query + ' ' + constant(1));
        const auto no_hit = value("OpIEqual", boolean, committed_kind + ' ' + constant(0));
        const auto empty = id(), committed = id(), joined = id();
        body << "OpSelectionMerge " << joined << " None\nOpBranchConditional " << no_hit << ' ' << empty << ' '
             << committed << '\n';
        label(empty);
        branch(joined);
        label(committed);
        const auto distance = value("OpRayQueryGetIntersectionTKHR", f32, query + ' ' + constant(1));
        branch(joined);
        label(joined);
        const auto maximum = value("OpPhi", f32, tmax + ' ' + empty + ' ' + distance + ' ' + committed);
        const auto candidate = curve_candidate(node.index, query, tmin, maximum);
        const auto accepted = value("OpFOrdNotEqual", boolean, extract(f32, candidate, 3) + ' ' + zero(type(f32)));
        selection(accepted, [&] {
            const auto candidate_distance = extract(f32, candidate, 0);
            body << "OpRayQueryGenerateIntersectionKHR " << query << ' ' << candidate_distance << '\n';
            if (closest)
                store(ray_results.at(node.id)[3],
                      value("OpVectorShuffle", {S::f32, 2}, candidate + ' ' + candidate + " 1 2"));
        });
    });
    branch(cont);
    label(cont);
    branch(header);
    label(merge);
    const auto intersection = value("OpRayQueryGetIntersectionTypeKHR", u32, query + ' ' + constant(1));
    const auto hit = value("OpINotEqual", boolean, intersection + ' ' + constant(0));
    store(locals[node.id], hit);
    if (closest) {
        const auto &fields = ray_results.at(node.id);
        store(fields[0], tmax);
        store(fields[1], constant(0xffffffffu));
        store(fields[2], constant(0xffffffffu));
        const auto yes = id(), done = id();
        body << "OpSelectionMerge " << done << " None\nOpBranchConditional " << hit << ' ' << yes << ' ' << done
             << '\n';
        label(yes);
        const auto committed = query + ' ' + constant(1);
        store(fields[0], value("OpRayQueryGetIntersectionTKHR", f32, committed));
        store(fields[1], value("OpRayQueryGetIntersectionInstanceIdKHR", u32, committed));
        store(fields[2], value("OpRayQueryGetIntersectionPrimitiveIndexKHR", u32, committed));
        const auto triangle = value("OpIEqual", boolean, intersection + ' ' + constant(1));
        selection(triangle,
                  [&] { store(fields[3], value("OpRayQueryGetIntersectionBarycentricsKHR", {S::f32, 2}, committed)); });
        branch(done);
        label(done);
    }
}

void SpirvGenerator::resource(const std::string &n, SpirvResourceKind kind, unsigned binding, bool float_buffer) {
    std::string t = float_buffer ? "%floats_block" : "%words_block", storage = "StorageBuffer";
    if (kind == SpirvResourceKind::sampled_image) {
        t = "%texture_sampled";
        storage = "UniformConstant";
    }
    if (kind == SpirvResourceKind::storage_image) {
        t = "%texture_storage";
        storage = "UniformConstant";
    }
    if (kind == SpirvResourceKind::sampler) {
        t = "%sampler_type";
        storage = "UniformConstant";
    }
    if (kind == SpirvResourceKind::acceleration_structure) {
        t = "%accel_type";
        storage = "UniformConstant";
    }
    global(t, storage, n);
    annotations << "OpDecorate " << n << " DescriptorSet " << artifact.descriptor_set << "\nOpDecorate " << n
                << " Binding " << binding << '\n';
}

} // namespace runes::codegen::detail
