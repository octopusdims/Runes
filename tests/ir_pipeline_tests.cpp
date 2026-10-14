#include "artifact_snapshot.hpp"
#include <runes/ir/pipeline.hpp>
#include <runes/ir/recorded_function.hpp>
#include <runes/codegen/msl.hpp>
#include <runes/dsl.hpp>
#include <runes/interpreter.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/codegen/spirv.hpp>
#include <runes/vulkan.hpp>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool condition, const char *message) { if (!condition) throw std::runtime_error{message}; }
template<class T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    runes::tests::snapshot_result(*result);
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
struct Fixture {
    ir::Function f;
    Fixture() { f.blocks.push_back({.id = 0}); }
    ir::NodeId node(ir::Node n) {
        n.id = static_cast<ir::NodeId>(f.nodes.size()); f.nodes.push_back(std::move(n)); return f.nodes.back().id;
    }
    ir::NodeId constant(std::uint32_t value, ir::Type t = ir::type_of<std::uint32_t>()) {
        return node({.kind = ir::NodeKind::constant, .type = t, .immediate = {value}});
    }
    ir::NodeId binary(ir::BinaryOp op, ir::NodeId a, ir::NodeId b, ir::Type type = ir::type_of<std::uint32_t>()) {
        return node({.kind = ir::NodeKind::binary, .type = type, .operands = {a,b,ir::invalid_node,ir::invalid_node}, .binary = op});
    }
    ir::NodeId local(ir::NodeId init, ir::BlockId block = 0) {
        const auto id = node({.kind = ir::NodeKind::local, .type = f.node(init).type});
        statement({.kind = ir::StatementKind::declare_local, .operands = {id,init,ir::invalid_node,ir::invalid_node}}, block);
        return id;
    }
    void statement(ir::Statement s, ir::BlockId block = 0) { f.block(block).statements.push_back(std::move(s)); }
    void write(ir::NodeId index, ir::NodeId value, std::uint32_t parameter = 0, ir::BlockId block = 0) {
        statement({.kind = ir::StatementKind::buffer_write, .operands = {index,value,ir::invalid_node,ir::invalid_node}, .index = parameter}, block);
    }
};
std::size_t count_kind(const ir::Function &f, ir::NodeKind kind) {
    return std::count_if(f.nodes.begin(), f.nodes.end(), [&](const auto &n) { return n.kind == kind; });
}
std::size_t count_statement(const ir::Function &f, ir::StatementKind kind) {
    std::size_t result = 0;
    for (const auto &b : f.blocks) result += std::count_if(b.statements.begin(), b.statements.end(), [&](const auto &s) { return s.kind == kind; });
    return result;
}

void folding_and_modes() {
    Fixture x;
    x.f.parameters.push_back({"out",ir::ParameterKind::buffer,ir::type_of<std::uint32_t>(),ir::Access::write});
    const auto zero=x.constant(0), one=x.constant(1), two=x.constant(2), max=x.constant(0xffffffffu), shift=x.constant(33);
    const auto wrapped=x.local(x.binary(ir::BinaryOp::add,max,two));
    const auto copy=x.local(wrapped);
    const auto shifted=x.binary(ir::BinaryOp::shift_left,copy,shift);
    const auto condition=x.binary(ir::BinaryOp::equal,wrapped,one,ir::type_of<bool>());
    x.f.blocks.push_back({.id=1}); x.f.blocks.push_back({.id=2});
    x.write(zero,shifted,0,1); x.write(zero,max,0,2);
    x.statement({.kind=ir::StatementKind::if_,.operands={condition,ir::invalid_node,ir::invalid_node,ir::invalid_node},.body=1,.else_body=2});
    (void)x.local(x.binary(ir::BinaryOp::multiply,two,two));
    const auto source=std::make_shared<ir::Function>(x.f);
    auto off=require(ir::prepare_function(source,{.enabled=false}));
    auto on=require(ir::prepare_function(source));
    check(off.function==source && ir::stable_hash(*off.function)==ir::stable_hash(x.f),"disabled optimization changed expanded IR");
    check(on.diagnostics.optimizations.constants_folded>=4 && on.diagnostics.optimizations.copies_propagated>=2,"exact integer folding/copy propagation did not run");
    check(on.diagnostics.expanded.locals==3 && on.diagnostics.optimized.locals==0 &&
          on.diagnostics.optimizations.copy_candidates>=on.diagnostics.optimizations.copies_propagated,"local/copy-candidate diagnostics differ from the fixture");
    check(count_statement(*on.function,ir::StatementKind::if_)==0 && count_statement(*on.function,ir::StatementKind::buffer_write)==1,"constant branch was not cleaned");
    const auto &write=on.function->block(0).statements.front();
    check(on.function->node(write.operands[1]).immediate[0]==2,"u32 wrap/masked shift fold differs from IR contract");
    check(on.function->nodes.size()<source->nodes.size() && on.function->blocks.size()==1,"dead values/blocks retained");
    check(ir::preparation_cache_hash(*on.function,true,false)!=ir::preparation_cache_hash(*on.function,false,false),"optimization mode absent from cache identity");
    check(ir::preparation_cache_hash(*on.function,true,false)!=ir::preparation_cache_hash(*on.function,true,true),"fast-math mode absent from cache identity");
    require(codegen::compile_msl(*on.function));
#ifdef RUNES_TEST_VULKAN
    require(codegen::compile_spirv(*on.function));
#endif
}

void long_snapshot_chain() {
    Fixture x;
    const auto type = ir::type_of<std::uint32_t>();
    x.f.parameters.push_back({"out", ir::ParameterKind::buffer, type, ir::Access::write});
    auto value = x.node({.kind = ir::NodeKind::dispatch_id, .type = type});
    const auto one = x.constant(1);
    constexpr unsigned depth = 32'768;
    for (unsigned i = 0; i < depth; ++i)
        value = x.local(x.binary(ir::BinaryOp::add, value, one));
    x.write(x.constant(0), value);

    for (bool reverse_ids : {false, true}) {
        auto source = std::make_shared<ir::Function>(x.f);
        // Node IDs need not follow declaration order in valid ordinary IR.
        if (reverse_ids) {
            const auto remap = [&](ir::NodeId id) {
                return id == ir::invalid_node ? id : static_cast<ir::NodeId>(source->nodes.size() - 1 - id);
            };
            std::reverse(source->nodes.begin(), source->nodes.end());
            for (auto &node : source->nodes) {
                node.id = remap(node.id);
                for (auto &operand : node.operands) operand = remap(operand);
            }
            for (auto &statement : source->block(0).statements)
                for (auto &operand : statement.operands) operand = remap(operand);
        }
        const auto prepared = require(ir::prepare_function(std::move(source)));
        check(prepared.diagnostics.optimized.locals == depth &&
              prepared.diagnostics.optimized.statements == depth + 1,
              "long snapshot chain lost live declarations");
    }
}

void invalid_and_error_preservation() {
    Fixture x;
    const auto min=x.constant(0x80000000u,ir::type_of<std::int32_t>()), minus_one=x.constant(0xffffffffu,ir::type_of<std::int32_t>());
    (void)x.local(x.binary(ir::BinaryOp::divide,min,minus_one,ir::type_of<std::int32_t>()));
    const auto zero=x.constant(0), one=x.constant(1);
    (void)x.local(x.binary(ir::BinaryOp::modulo,one,zero));
    const auto nan=x.constant(0x7fc12345u,ir::type_of<float>());
    const auto cast=x.node({.kind=ir::NodeKind::cast,.type=ir::type_of<std::uint32_t>(),.operands={nan,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
    (void)x.local(cast);
    const auto on=require(ir::prepare_function(std::make_shared<ir::Function>(x.f)));
    check(count_kind(*on.function,ir::NodeKind::binary)==2 && count_kind(*on.function,ir::NodeKind::cast)==1,"optimizer suppressed potentially failing integer operations");
    auto invalid=x.f;invalid.nodes[0].id=7;
    check(!ir::prepare_function(std::make_shared<ir::Function>(invalid)),"optimization hid invalid recorded node IDs");
    Fixture scope;
    scope.f.parameters.push_back({"out",ir::ParameterKind::buffer,ir::type_of<std::uint32_t>(),ir::Access::write});
    const auto no=scope.constant(0,ir::type_of<bool>()), index=scope.constant(0), value=scope.constant(3);
    scope.f.blocks.push_back({.id=1}); const auto escaped=scope.local(value,1);
    scope.statement({.kind=ir::StatementKind::if_,.operands={no,ir::invalid_node,ir::invalid_node,ir::invalid_node},.body=1});
    scope.write(index,escaped);
    check(!ir::prepare_function(std::make_shared<ir::Function>(scope.f)),"constant cleanup hid a branch-local scope escape");
}

void exact_integer_conversions() {
    Fixture x;
    const auto u=ir::type_of<std::uint32_t>(), i=ir::type_of<std::int32_t>();
    x.f.parameters.push_back({"out",ir::ParameterKind::buffer,u,ir::Access::write});
    const auto truth=x.constant(2,ir::type_of<bool>());
    const auto truth_word=x.node({.kind=ir::NodeKind::cast,.type=u,.operands={truth,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
    x.write(x.constant(0),truth_word);
    const auto negative=x.constant(std::bit_cast<std::uint32_t>(-7),i), three=x.constant(3,i);
    for (unsigned field=1; field<=2; ++field) {
        const auto value=x.binary(field==1?ir::BinaryOp::divide:ir::BinaryOp::modulo,negative,three,i);
        const auto word=x.node({.kind=ir::NodeKind::bitcast,.type=u,.operands={value,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
        x.write(x.constant(field),word);
    }
    const auto prepared=require(ir::prepare_function(std::make_shared<ir::Function>(x.f)));
    const std::array expected{1u,std::bit_cast<std::uint32_t>(-2),std::bit_cast<std::uint32_t>(-1)};
    const auto &statements=prepared.function->block(0).statements;
    check(statements.size()==expected.size(),"integer conversion output contract changed");
    for (unsigned field=0; field<expected.size(); ++field) {
        const auto &value=prepared.function->node(statements[field].operands[1]);
        check(value.kind==ir::NodeKind::constant && value.immediate[0]==expected[field],"bool normalization or signed div/rem fold changed exact word semantics");
    }
    require(codegen::compile_msl(*prepared.function));
#ifdef RUNES_TEST_VULKAN
    require(codegen::compile_spirv(*prepared.function));
#endif
}

ir::Function ordered_fixture() {
    Fixture x;
    const auto u=ir::type_of<std::uint32_t>();
    x.f.parameters={{"memory",ir::ParameterKind::buffer,u,ir::Access::read_write},
                    {"out",ir::ParameterKind::buffer,u,ir::Access::write}};
    x.f.private_allocations.push_back({u,1,"unchanged"});
    const auto id=x.node({.kind=ir::NodeKind::dispatch_id,.type=u});
    const auto zero=x.constant(0), one=x.constant(1), four=x.constant(4), six=x.constant(6);
    const auto base=x.binary(ir::BinaryOp::multiply,id,six);
    const auto read=x.node({.kind=ir::NodeKind::buffer_read,.type=u,.operands={id,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
    const auto old=x.local(read), copy=x.local(old);
    x.write(id,x.binary(ir::BinaryOp::add,old,one),0);
    auto out=[&](unsigned channel,ir::NodeId value){x.write(x.binary(ir::BinaryOp::add,base,x.constant(channel)),value,1);};
    out(0,copy);
    const auto wrap=x.local(x.binary(ir::BinaryOp::add,x.constant(0xffffffffu),x.constant(2)));
    out(1,x.binary(ir::BinaryOp::shift_left,wrap,x.constant(33)));
    x.statement({.kind=ir::StatementKind::private_write,.operands={zero,x.constant(13),ir::invalid_node,ir::invalid_node}});
    const auto pr=x.node({.kind=ir::NodeKind::private_read,.type=u,.operands={zero,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
    const auto before=x.local(pr);
    x.statement({.kind=ir::StatementKind::private_write,.operands={zero,x.constant(29),ir::invalid_node,ir::invalid_node}});
    out(2,before);
    const auto atomic=x.node({.kind=ir::NodeKind::atomic_fetch_add,.type=u,.operands={id,four,ir::invalid_node,ir::invalid_node}});
    x.statement({.kind=ir::StatementKind::expression,.operands={atomic,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
    out(3,atomic);
    const auto a=x.constant(std::bit_cast<std::uint32_t>(.7f),ir::type_of<float>()), b=x.constant(std::bit_cast<std::uint32_t>(.2f),ir::type_of<float>());
    const auto fp=x.local(x.binary(ir::BinaryOp::add,a,b,ir::type_of<float>()));
    const auto bits=x.node({.kind=ir::NodeKind::bitcast,.type=u,.operands={fp,ir::invalid_node,ir::invalid_node,ir::invalid_node}});
    out(4,bits);
    const auto mutable_value=x.local(one);
    x.statement({.kind=ir::StatementKind::assign_local,.operands={mutable_value,four,ir::invalid_node,ir::invalid_node}});
    out(5,mutable_value);
    return x.f;
}
void ordered_operations() {
    const auto source=ordered_fixture();
    const auto on=require(ir::prepare_function(std::make_shared<ir::Function>(source)));
    check(count_kind(*on.function,ir::NodeKind::buffer_read)==1 && count_kind(*on.function,ir::NodeKind::private_read)==1 &&
          count_kind(*on.function,ir::NodeKind::atomic_fetch_add)==1,"memory/effect operations were removed or duplicated");
    check(count_statement(*on.function,ir::StatementKind::private_write)==2 && count_statement(*on.function,ir::StatementKind::assign_local)==1,"mutable state writes were removed");
    check(on.function->private_allocations.size()==1 && on.function->private_allocations[0].count==1,"private layout changed");
    check(std::count_if(on.function->nodes.begin(),on.function->nodes.end(),[](const auto &n){return n.kind==ir::NodeKind::binary&&n.type.scalar==ir::ScalarKind::f32;})==1,"FP expression changed");
    require(codegen::compile_msl(*on.function));
#ifdef RUNES_TEST_VULKAN
    require(codegen::compile_spirv(*on.function));
#endif
}

void recorded_stages() {
    Fixture body;
    body.f.name="increment";
    const auto formal=body.node({.kind=ir::NodeKind::local,.type=ir::type_of<std::uint32_t>()});
    const auto result=body.binary(ir::BinaryOp::add,formal,body.constant(1));
    body.statement({.kind=ir::StatementKind::expression});
    auto callee=std::make_shared<ir::RecordedFunction>();
    callee->body=std::make_shared<ir::Function>(body.f);callee->callable=true;
    callee->formals={{ir::PassingMode::value,ir::type_of<std::uint32_t>(),formal}};
    callee->return_types={ir::type_of<std::uint32_t>()};
    callee->returns={{.block=0,.statement=0,.values={result}}};
    Fixture entry;
    entry.f.name="entry";
    entry.f.parameters.push_back({"out",ir::ParameterKind::buffer,ir::type_of<std::uint32_t>(),ir::Access::write});
    const auto input=entry.constant(7), output=entry.node({.kind=ir::NodeKind::local,.type=ir::type_of<std::uint32_t>()});
    entry.statement({.kind=ir::StatementKind::expression});entry.write(entry.constant(0),output);
    auto recorded=std::make_shared<ir::RecordedFunction>();recorded->body=std::make_shared<ir::Function>(entry.f);
    const SourceLocation site{.file="recorded-stage-test",.line=77};
    recorded->calls={{.block=0,.statement=0,.callee=callee,.arguments={{ir::PassingMode::value,input}},.results={output},.location=site}};
    const auto expanded=require(ir::finalize_entry(recorded));
    check(expanded.diagnostics.recorded.functions==2 && expanded.diagnostics.expansion_sources.size()==2,"recorded graph/source contributions missing");
    std::size_t nodes=0,statements=0;
    for(const auto &s:expanded.diagnostics.expansion_sources){nodes+=s.nodes;statements+=s.statements;}
    check(nodes==expanded.function->nodes.size() && statements==ir::measure(*expanded.function).statements,"source expansion counters do not cover expanded IR");
    const auto optimized=require(ir::prepare_function(expanded.function));
    check(optimized.diagnostics.optimized.nodes<expanded.diagnostics.expanded.nodes,"expanded value formal could not be optimized");
    check(ir::dump_diagnostics(expanded.diagnostics).find("recorded-stage-test:77")!=std::string::npos,"call source location absent from diagnostics");
    // Validation must precede expansion/optimization, even for a dead source branch.
    auto bad=std::make_shared<ir::RecordedFunction>(*recorded);bad->calls[0].arguments.clear();
    check(!ir::finalize_entry(bad),"recorded signature mismatch accepted");
}

#ifdef RUNES_TEST_VULKAN
void native_parity() {
    const ir::CompilationDiagnostics unreported;
    check(!unreported.spirv_codegen_and_validation_ms && !unreported.native_pipeline_creation_ms &&
          !unreported.specialization_cache_hit, "unreported stages must not default to zero or cache miss");
    const auto device=require(vulkan::create_device({.validation=std::getenv("RUNES_VULKAN_VALIDATION")!=nullptr}));
    const auto source=std::make_shared<ir::Function>(ordered_fixture());
    std::array<std::shared_ptr<detail::PipelineImpl>,2> pipelines;
    std::array<std::vector<std::uint32_t>,2> output,memory;
    std::array<ir::CompilationDiagnostics,2> reports;
    for(unsigned variant=0;variant<2;++variant) {
        pipelines[variant]=require(device.implementation()->compile(source,{.fast_math=false,.initial_threadgroup={16,1,1},.optimize_ir=variant!=0,.diagnostics=&reports[variant]}));
        const auto &report=reports[variant];
        check(report.backend_cache_lookup && !report.backend_cache_hit &&
              report.specialization_cache_hit == false && report.spirv_codegen_and_validation_ms &&
              report.native_pipeline_creation_ms,
              "cold Vulkan compile lost separate codegen/native specialization timing");
        check(std::isfinite(*report.spirv_codegen_and_validation_ms) && *report.spirv_codegen_and_validation_ms >= 0. &&
              std::isfinite(*report.native_pipeline_creation_ms) && *report.native_pipeline_creation_ms >= 0. &&
              *report.spirv_codegen_and_validation_ms + *report.native_pipeline_creation_ms <= report.backend_lowering_ms + 1e-6,
              "backend stage times are nonfinite or exceed their inclusive parent");
        std::cout<<"Vulkan optimize="<<(variant!=0)<<" nodes="<<report.preparation.expanded.nodes
                 <<"->"<<report.preparation.optimized.nodes<<" locals="<<report.preparation.expanded.locals
                 <<"->"<<report.preparation.optimized.locals<<" copy_candidates="<<report.preparation.optimizations.copy_candidates
                 <<" private_bytes="<<report.preparation.optimized.private_bytes
                 <<" optimization_ms="<<report.preparation.optimization_ms<<" backend_ms="<<report.backend_lowering_ms<<'\n';
        std::array<std::uint32_t,16> initial;
        for(unsigned i=0;i<16;++i)initial[i]=0x80000000u+103u*i;
        auto input=device.create_buffer<std::uint32_t>(16), result=device.create_buffer<std::uint32_t>(96);
        require(input.upload(std::span<const std::uint32_t>{initial}));
        detail::CommandList commands;
        commands.commands.push_back(detail::DispatchCommand{pipelines[variant],{input.binding(),result.binding()},{16,1,1},{16,1,1}});
        auto stream=require(device.implementation()->default_stream());
        require(require(detail::submit_commands(device.implementation(),stream,std::move(commands)))->wait());
        output[variant]=require(result.download());memory[variant]=require(input.download());
        for(unsigned i=0;i<16;++i) {
            check(output[variant][i*6]==initial[i] && output[variant][i*6+1]==2 && output[variant][i*6+2]==13 &&
                  output[variant][i*6+3]==initial[i]+1 && output[variant][i*6+5]==4 && memory[variant][i]==initial[i]+5,"ordered snapshot/effect semantics differ from independent expected values");
        }
    }
    check(output[0]==output[1] && memory[0]==memory[1],"optimized/unoptimized Vulkan raw words differ");
    check(reports[1].preparation.optimized.nodes<reports[1].preparation.expanded.nodes,"native optimization did not reduce IR");
    ir::CompilationDiagnostics hit;
    // Reuse a sink containing earlier completed-call timings. Device::compile
    // must clear it before reporting the cache hit, rather than retain them.
    hit.spirv_codegen_and_validation_ms = 13.;
    hit.native_pipeline_creation_ms = 17.;
    hit.specialization_cache_hit = false;
    const auto cached=require(device.implementation()->compile(source,{.fast_math=false,.initial_threadgroup={16,1,1},.optimize_ir=true,.diagnostics=&hit}));
    check(cached==pipelines[1] && hit.backend_cache_lookup && hit.backend_cache_hit,"optimization cache did not reuse pipeline");
    check(hit.specialization_cache_hit == true && !hit.spirv_codegen_and_validation_ms &&
          !hit.native_pipeline_creation_ms, "cache hit incorrectly reused historical compilation timing");
    // A shader-object hit can still require an unseen threadgroup variant.
    ir::CompilationDiagnostics new_group;
    const auto specialized=require(device.implementation()->compile(source,{.fast_math=false,
        .initial_threadgroup={8,1,1},.optimize_ir=true,.diagnostics=&new_group}));
    check(specialized==pipelines[1] && new_group.backend_cache_hit && new_group.specialization_cache_hit == false &&
          !new_group.spirv_codegen_and_validation_ms && new_group.native_pipeline_creation_ms &&
          std::isfinite(*new_group.native_pipeline_creation_ms) && *new_group.native_pipeline_creation_ms >= 0. &&
          *new_group.native_pipeline_creation_ms <= new_group.backend_lowering_ms + 1e-6,
          "shader-cache hit with a new threadgroup did not report native-only creation");
    ir::CompilationDiagnostics group_hit;
    const auto specialized_again=require(device.implementation()->compile(source,{.fast_math=false,
        .initial_threadgroup={8,1,1},.optimize_ir=true,.diagnostics=&group_hit}));
    check(specialized_again==pipelines[1] && group_hit.backend_cache_hit && group_hit.specialization_cache_hit == true &&
          !group_hit.spirv_codegen_and_validation_ms && !group_hit.native_pipeline_creation_ms,
          "threadgroup cache hit reported native creation that did not execute");
    check(pipelines[0]!=pipelines[1],"optimization cache modes aliased");
}
#endif

void unreferenced_block_operands_stay_unscanned() {
    const auto bad_operand = ir::NodeId{1'000'000u};
    const auto poison = [&](ir::StatementKind kind) {
        return ir::Statement{.kind = kind,
            .operands = {bad_operand, ir::invalid_node, ir::invalid_node, ir::invalid_node}};
    };
    for (const auto entry : {ir::EntryKind::compute, ir::EntryKind::vertex, ir::EntryKind::fragment}) {
        ir::Function function;
        function.entry = entry;
        function.dimensions = entry == ir::EntryKind::compute ? 1u : 0u;
        function.blocks.push_back({.id = 0});
        function.blocks.push_back({.id = 1, .statements = {
            poison(ir::StatementKind::expression),
            poison(ir::StatementKind::declare_local),
            poison(ir::StatementKind::assign_local),
            poison(ir::StatementKind::for_),
            ir::Statement{.kind = ir::StatementKind::expression, .body = bad_operand},
            ir::Statement{.kind = ir::StatementKind::tile_dot, .index = bad_operand},
        }});
        require(ir::validate(function));
        const auto source = std::make_shared<ir::Function>(function);
        const auto disabled = require(ir::prepare_function(source, {.enabled = false}));
        check(disabled.function == source, "disabled optimization rewrote an unreferenced block");
        const auto enabled = require(ir::prepare_function(source, {.enabled = true}));
        check(enabled.function->blocks.size() == 1u && enabled.diagnostics.optimizations.dead_blocks_removed == 1u,
              "optimization kept an unreferenced block");
        // compile_msl is the compute text generator. Vertex and fragment use
        // the same IR preparation path, which is what drops the unreferenced block.
        if (entry == ir::EntryKind::compute) {
            require(codegen::compile_msl(*source));
            require(codegen::compile_msl(*enabled.function));
        }
#ifdef RUNES_TEST_VULKAN
        require(codegen::compile_spirv(*source, {.immutable_locals = false}));
        require(codegen::compile_spirv(*source, {.immutable_locals = true}));
        require(codegen::compile_spirv(*enabled.function, {.immutable_locals = true}));
#endif
        ir::RecordedFunction recorded;
        recorded.body = source;
        const auto recorded_result = ir::validate_recorded(recorded);
        check(!recorded_result && recorded_result.error().message.find("invalid node") != std::string::npos,
              "recorded validation skipped an unreferenced invalid operand");
    }

    ir::Function false_branch;
    false_branch.blocks.push_back({.id = 0});
    false_branch.nodes.push_back({.id = 0, .kind = ir::NodeKind::constant, .type = ir::type_of<bool>(), .immediate = {0}});
    false_branch.blocks.push_back({.id = 1, .statements = {poison(ir::StatementKind::expression)}});
    false_branch.blocks[0].statements.push_back({.kind = ir::StatementKind::if_,
        .operands = {0u, ir::invalid_node, ir::invalid_node, ir::invalid_node}, .else_body = 1});
    check(!ir::validate(false_branch), "constant-false branch hid an invalid operand");

    ir::Function after_return;
    after_return.blocks.push_back({.id = 0, .statements = {
        {.kind = ir::StatementKind::return_},
        poison(ir::StatementKind::expression),
    }});
    check(!ir::validate(after_return), "statement after return hid an invalid operand");

    ir::Function bad_node;
    bad_node.blocks.push_back({.id = 0});
    bad_node.nodes.push_back({.id = 0, .kind = ir::NodeKind::constant, .type = ir::type_of<std::uint32_t>(),
        .operands = {bad_operand, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    check(!ir::validate(bad_node), "global node validation skipped an invalid operand");

    ir::Function propagation;
    propagation.parameters.push_back({"out", ir::ParameterKind::buffer, ir::type_of<std::uint32_t>(), ir::Access::write});
    propagation.blocks.push_back({.id = 0});
    propagation.nodes.push_back({.id = 0, .kind = ir::NodeKind::constant, .type = ir::type_of<std::uint32_t>(),
        .immediate = {0}});
    propagation.nodes.push_back({.id = 1, .kind = ir::NodeKind::constant, .type = ir::type_of<std::uint32_t>(),
        .immediate = {1}});
    propagation.nodes.push_back({.id = 2, .kind = ir::NodeKind::local, .type = ir::type_of<std::uint32_t>()});
    propagation.blocks[0].statements.push_back({.kind = ir::StatementKind::declare_local,
        .operands = {2u, 1u, ir::invalid_node, ir::invalid_node}});
    propagation.blocks[0].statements.push_back({.kind = ir::StatementKind::buffer_write,
        .operands = {0u, 2u, ir::invalid_node, ir::invalid_node}});
    propagation.blocks.push_back({.id = 1, .statements = {{.kind = ir::StatementKind::assign_local,
        .operands = {2u, 1u, ir::invalid_node, ir::invalid_node}}}});
    require(ir::validate(propagation));
    const auto folded = require(ir::prepare_function(std::make_shared<ir::Function>(propagation)));
    check(folded.diagnostics.optimizations.copies_propagated >= 1u && folded.diagnostics.optimized.locals == 0u,
          "unreferenced assign suppressed copy propagation");

    auto device = interpreter::create_device();
    Kernel1D kernel = [] {};
    for (const bool optimize : {false, true}) {
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(), 1u));
        require(require(device.submit(std::move(commands))).wait());
    }
}

} // namespace
int main(int argc,char **argv) {
    try {
        folding_and_modes();long_snapshot_chain();invalid_and_error_preservation();exact_integer_conversions();ordered_operations();recorded_stages();
        unreferenced_block_operands_stay_unscanned();
        if(argc==2 && std::string_view{argv[1]}=="--vulkan") {
#ifdef RUNES_TEST_VULKAN
            native_parity();
#else
            return 77;
#endif
        } else check(argc==1,"expected no argument or --vulkan");
        std::cout<<"IR preparation contracts passed\n";
        return 0;
    } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
