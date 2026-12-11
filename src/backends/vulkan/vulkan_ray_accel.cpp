#include "vulkan_ray_device.hpp"
#include "vulkan_ray_build.hpp"
#include <cmath>
#include <cstring>
#include <limits>
namespace runes::vulkan::detail {
namespace {
constexpr auto build_input_usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
} // namespace

std::expected<std::shared_ptr<AS>, Error> RayTracingDevice::create_accel(std::span<const raytracing::Instance> instances) {
    try {
        if (instances.empty() || instances.size() > _device->native->acceleration_limits.maxInstanceCount ||
            instances.size() > std::numeric_limits<std::uint32_t>::max())
            return std::unexpected(error("instance count must be nonzero and within device limits", ErrorCode::invalid_binding));
        std::vector<VkAccelerationStructureInstanceKHR> packed(instances.size());
        std::vector<std::array<std::uint32_t, 4>> curve_instances(instances.size());
        bool has_curves = false;
        auto command = std::make_shared<BuildCommand>();
        command->target = std::make_shared<VulkanAccelerationStructure>();
        command->target->kind = AS::Kind::instances;
        for (std::size_t index = 0; index != instances.size(); ++index) {
            const auto &instance = instances[index];
            auto mesh = std::dynamic_pointer_cast<VulkanAccelerationStructure>(instance.mesh.state());
            if (!mesh || (mesh->kind != AS::Kind::triangles && mesh->kind != AS::Kind::curves) ||
                mesh->device_id != _device->device_id())
                return std::unexpected(error("instance mesh must belong to the ray tracing device", ErrorCode::invalid_binding));
            if (instance.mask > 255)
                return std::unexpected(error("instance mask must fit eight bits", ErrorCode::invalid_binding));
            const auto &c = instance.object_to_world.columns;
            for (const auto &column : c) for (float value : column.data)
                if (!std::isfinite(value)) return std::unexpected(error("instance transform must be finite", ErrorCode::invalid_binding));
            const double det = static_cast<double>(c[0][0]) * (static_cast<double>(c[1][1]) * c[2][2] - static_cast<double>(c[2][1]) * c[1][2])
                - static_cast<double>(c[1][0]) * (static_cast<double>(c[0][1]) * c[2][2] - static_cast<double>(c[2][1]) * c[0][2])
                + static_cast<double>(c[2][0]) * (static_cast<double>(c[0][1]) * c[1][2] - static_cast<double>(c[1][1]) * c[0][2]);
            if (c[0][3] != 0.f || c[1][3] != 0.f || c[2][3] != 0.f || c[3][3] != 1.f || det == 0. || !std::isfinite(det))
                return std::unexpected(error("instance transform must be affine and invertible", ErrorCode::invalid_binding));
            for (unsigned row = 0; row != 3; ++row) for (unsigned col = 0; col != 4; ++col)
                packed[index].transform.matrix[row][col] = c[col][row];
            packed[index].mask = instance.mask;
            packed[index].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            packed[index].accelerationStructureReference = mesh->address;
            if (mesh->curve_records) {
                const auto pointer = address(*mesh->curve_records);
                curve_instances[index] = {static_cast<std::uint32_t>(pointer),
                                          static_cast<std::uint32_t>(pointer >> 32), mesh->curve_stride_words, 0u};
                has_curves = true;
            }
            command->target->children.push_back(std::move(mesh));
        }
        if (has_curves) {
            auto table = allocate_buffer(_device->native, curve_instances.size() * sizeof(curve_instances[0]), true,
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            table->owner = _device;
            table->device_id = _device->device_id();
            std::memcpy(table->mapped, curve_instances.data(), curve_instances.size() * sizeof(curve_instances[0]));
            check(vmaFlushAllocation(_device->native->allocator, table->allocation, 0, VK_WHOLE_SIZE),
                  "flush curve instance table");
            table->history.writer = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
            command->target->curve_instances = std::move(table);
        }
        auto input = allocate_buffer(_device->native, packed.size() * sizeof(packed[0]), true, build_input_usage);
        input->owner = _device; input->device_id = _device->device_id();
        std::memcpy(input->mapped, packed.data(), packed.size() * sizeof(packed[0]));
        check(vmaFlushAllocation(_device->native->allocator, input->allocation, 0, VK_WHOLE_SIZE), "flush instance input");
        input->history.writer = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
        command->inputs = {input};
        command->geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        auto &geometry = command->geometry.geometry.instances;
        geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        geometry.data.deviceAddress = address(*input);
        command->build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        command->range.primitiveCount = static_cast<std::uint32_t>(instances.size());
        return finish(std::move(command));
    } catch (const Failure &f) { return std::unexpected(f.error); }
      catch (const std::exception &e) { return std::unexpected(error(e.what())); }
}
} // namespace runes::vulkan::detail
