#include "spirv_generator.hpp"
#include <runes/ir/passes/aggregate.hpp>
#include <spirv-tools/libspirv.hpp>

namespace runes::codegen {

std::expected<SpirvArtifact, Error> compile_spirv(const ir::Function &function, const SpirvOptions &options) {
    if (auto valid = ir::validate(function); !valid) return std::unexpected(valid.error());
    if (ir::has_aggregate_values(function))
        return compile_spirv(*ir::lower_aggregates(std::make_shared<const ir::Function>(function)), options);
    SpirvArtifact artifact;
    try {
        artifact = detail::SpirvGenerator{function, options}.generate();
    } catch (const std::exception &e) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed, .message = e.what()});
    }
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_3};
    std::string diagnostic;
    tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &p, const char *message) {
        diagnostic += std::to_string(p.line + 1) + ": " + message + '\n';
    });
    if (!tools.Assemble(artifact.assembly, &artifact.words) || !tools.Validate(artifact.words)) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                     .message = "generated SPIR-V failed validation: " + diagnostic,
                                     .generated_source = artifact.assembly});
    }
    if (options.disassemble)
        tools.Disassemble(artifact.words, &artifact.assembly, SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES);
    return artifact;
}
} // namespace runes::codegen
