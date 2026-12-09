#include <runes/compiler.hpp>
#include <runes/dsl.hpp>
#include <runes/graphics/stage_io.hpp>
#include <iostream>
#include <stdexcept>
using namespace runes;
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
int main() try {
    Kernel1D kernel = [](BufferWrite<float> output) { output.write(0u, 7.f); };
    check(!kernel.build_error(), "recording failed");
    auto description = require(compiler::describe_entry(kernel.ast_ptr()));
    check(description.signature.parameters.size() == 1 && description.diagnostics.expanded.nodes == 0,
          "entry description expanded executable IR");
    auto prepared = require(compiler::prepare_entry({kernel.ast_ptr()}));
    check(prepared.translation.has_value() && prepared.signature.entry == EntryKind::compute,
          "AST preparation lost its source diagnostics");
    auto direct = require(compiler::prepare_entry({prepared.function}));
    check(!direct.translation && ir::stable_hash(*direct.function) == ir::stable_hash(*prepared.function),
          "direct IR preparation changed the entry");
    auto changed = require(compiler::prepare_entry({kernel.ast_ptr(), nullptr, {.max_specializations_per_region = 0}}));
    check(changed.preparation_identity != prepared.preparation_identity, "preparation policy absent from identity");
    check(!compiler::prepare_entry({compiler::EntrySource{}}), "empty source accepted");
    auto invalid = std::make_shared<ir::Function>(*prepared.function);
    invalid->entry_block = 900;
    check(!compiler::prepare_entry({std::shared_ptr<const ir::Function>{invalid}}), "invalid direct IR accepted");
    Kernel1D reads = [](BufferRead<float> input, BufferWrite<float> output) { output.write(0u, input.read(0u)); };
    std::vector facts{ir::ImmutableBufferFacts{0, type_of<float>(), 1, {0x3f800000u}}};
    auto specialized = require(compiler::prepare_entry({reads.ast_ptr(), nullptr, {.immutable_buffers = facts}}));
    facts[0].words[0] = 0;
    check(specialized.immutable_buffers.size() == 1 && specialized.immutable_buffers[0].words[0] == 0x3f800000u,
          "prepared entry did not own its immutable facts");
    auto generic = require(compiler::prepare_entry({reads.ast_ptr(), nullptr, {.enabled = false, .immutable_buffers = facts}}));
    check(generic.immutable_buffers.empty(), "disabled specialization retained binding restrictions");
    facts[0].parameter_index = 1;
    check(!compiler::prepare_entry({reads.ast_ptr(), nullptr, {.immutable_buffers = facts}}), "writable immutable facts accepted");
    facts[0].parameter_index = 0;
    facts[0].words.clear();
    check(!compiler::prepare_entry({reads.ast_ptr(), nullptr, {.immutable_buffers = facts}}), "malformed immutable facts accepted");
    // Source stage contracts remain visible before constant-control-flow cleanup.
    dsl::detail::Recorder vertex{EntryKind::vertex, 0};
    {
        dsl::detail::RecorderScope scope{vertex};
        graphics::VertexOutput<graphics::StageIO<graphics::Position>> out{vertex};
        out.position(float4{0, 0, 0, 1});
    }
    if (auto ok = vertex.finish(); !ok) throw std::runtime_error(ok.error().describe());
    dsl::detail::Recorder fragment{EntryKind::fragment, 0};
    {
        dsl::detail::RecorderScope scope{fragment};
        graphics::FragmentOutput<graphics::StageIO<graphics::Color<>>> out{fragment};
        out.color(float4{1, 0, 0, 1});
    }
    if (auto ok = fragment.finish(); !ok) throw std::runtime_error(ok.error().describe());
    auto vs = require(compiler::describe_entry(vertex.recording().ast));
    auto fs = require(compiler::describe_entry(fragment.recording().ast));
    check(bool(compiler::validate_graphics_pipeline(vs.signature, fs.signature, compiler::VertexLayout{16})),
          "valid stage link rejected");
    fs.signature.inputs.push_back({0, type_of<float4>()});
    check(!compiler::validate_graphics_pipeline(vs.signature, fs.signature, compiler::VertexLayout{16}),
          "missing varying accepted");
    return 0;
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
