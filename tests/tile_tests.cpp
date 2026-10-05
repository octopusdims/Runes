#include "backend_device.hpp"
#include <runes/compute/recorded_kernel.hpp>
#include <runes/ir/tile.hpp>
#include <runes/runtime/rhi/completion_source.hpp>
#include <iostream>

using namespace runes;
namespace {
template<class T> T require(std::expected<T,Error> result) {
    if(!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void require(std::expected<void,Error> result) { if(!result) throw std::runtime_error(result.error().describe()); }
void check(bool condition,const char *message) { if(!condition) throw std::runtime_error(message); }
using Builder=dsl::detail::FunctionBuilder;
ir::NodeId u32(Builder &b,std::uint32_t value) { return b.literal(ir::type_of<std::uint32_t>(),{value,0,0,0}); }

void dynamic_signature(const Device &device) {
    auto function=std::make_shared<ir::Function>(); function->blocks.push_back({.id=0});
    Builder b{function};
    for(unsigned i=0;i<16;++i) function->parameters.push_back({"input",ir::ParameterKind::buffer,ir::type_of<float>(),ir::Access::read});
    function->parameters.push_back({"output",ir::ParameterKind::buffer,ir::type_of<float>(),ir::Access::write});
    auto index=b.builtin(ir::NodeKind::dispatch_id,0);
    auto block=b.create_block();
    b.append_statement({.kind=ir::StatementKind::if_,.operands={b.binary(ir::BinaryOp::less,index,u32(b,9),ir::type_of<bool>())},.body=block});
    b.push_block(block);
    auto result=b.literal(ir::type_of<float>(),{});
    for(unsigned i=0;i<16;++i) result=b.binary(ir::BinaryOp::add,result,b.buffer_read(i,index,ir::type_of<float>(),{}),ir::type_of<float>());
    b.buffer_write(16,index,result,{}); b.pop_block();
    auto kernel=require(RecordedKernel::create(b.recorded_function()));
    check(kernel.parameter_count()==17,"runtime signature lost parameters");
    auto pipeline=require(device.compile(kernel,{.initial_threadgroup={32,1,1}}));
    auto input=device.create_uninitialized_buffer<float>(9), output=device.create_uninitialized_buffer<float>(9);
    const auto zeros=require(device.create_buffer<float>(3).download());
    check(std::all_of(zeros.begin(),zeros.end(),[](float v){return v==0.f;}),"ordinary buffers lost zero initialization");
    std::vector<detail::ResourceBinding> bindings(16,input.binding()); bindings.push_back(output.binding());
    check(!pipeline.bind(std::span{bindings}.first(16)),"wrong runtime arity was accepted");
    std::vector<float> values(9,2.f);
    CommandEncoder encoder; require(encoder.upload(input,std::span<const float>{values}));
    require(encoder.dispatch(require(pipeline.bind(bindings)),{32,1,1},{32,1,1}));
    auto readback=require(encoder.download(output)); auto submitted=require(device.submit(std::move(encoder)));
    require(submitted.wait()); for(auto value:require(readback.wait())) check(value==32.f,"runtime resources did not bind");
}

void tile_dot(const Device &device) {
    auto function=std::make_shared<ir::Function>(); function->blocks.push_back({.id=0});
    function->parameters={{"a",ir::ParameterKind::buffer,ir::type_of<float>(),ir::Access::read},
        {"b",ir::ParameterKind::buffer,ir::type_of<float>(),ir::Access::read},
        {"out",ir::ParameterKind::buffer,ir::type_of<float>(),ir::Access::write}};
    Builder b{function}; tile::Lowering t{b,32};
    auto mask=t.splat(b.literal(ir::type_of<bool>(),{1,0,0,0}),{});
    auto ai=t.reshape(t.arange(0,12),{3,4}), bi=t.reshape(t.arange(0,20),{4,5});
    auto zero=b.literal(ir::type_of<float>(),{});
    auto av=t.load(ai,mask,zero,ir::type_of<float>(),[&](auto i){return b.buffer_read(0,i,ir::type_of<float>(),{});},0,true);
    auto bv=t.load(bi,mask,zero,ir::type_of<float>(),[&](auto i){return b.buffer_read(1,i,ir::type_of<float>(),{});},1,true);
    auto result=t.local(t.dot(av,bv));
    auto offsets=t.reshape(t.arange(0,15),{3,5});
    t.store(offsets,result,mask,[&](auto i,auto v){b.buffer_write(2,i,v,{});},2);
    const auto native=tile::recognize_native_matmul(t.ir_function(),*function);
    check(native && native->m==3 && native->n==5 && native->k==4,"native tile proof lost complete dot");
    auto modified=t.ir_function();
    for(auto &node:modified.nodes) if(node.op==tile::Op::load) node.fp16_storage=false;
    check(!tile::recognize_native_matmul(modified,*function),"FP32 dot incorrectly selects FP16 native arithmetic");
    modified=t.ir_function(); modified.nodes.front().block=99;
    check(!tile::recognize_native_matmul(modified,*function),"conditional dot bypasses uniformity validation");
    auto kernel=require(RecordedKernel::create(b.recorded_function()));
    auto pipeline=require(device.compile(kernel,{.initial_threadgroup={32,1,1}}));
    auto a=device.create_buffer<float>(12), bb=device.create_buffer<float>(20), output=device.create_buffer<float>(15);
    std::vector<float> aa(12), bvalues(20); for(unsigned i=0;i<12;++i) aa[i]=float(i); for(unsigned i=0;i<20;++i) bvalues[i]=float(i);
    CommandEncoder encoder;
    require(encoder.upload(a,std::span<const float>{aa})); require(encoder.upload(bb,std::span<const float>{bvalues}));
    const std::array bindings{a.binding(),bb.binding(),output.binding()};
    require(encoder.dispatch(require(pipeline.bind(bindings)),{32,1,1},{32,1,1}));
    auto readback=require(encoder.download(output)); require(require(device.submit(std::move(encoder))).wait());
    const auto values=require(readback.wait());
    for(unsigned m=0;m<3;++m) for(unsigned n=0;n<5;++n) {
        float expected=0; for(unsigned k=0;k<4;++k) expected+=aa[m*4+k]*bvalues[k*5+n];
        check(values[m*5+n]==expected,"blocked dot differs from independent reference");
    }
    check(t.ir_function().dump().find("tile.dot")!=std::string::npos,"tile dump omitted dot");
    check(ir::type_of<float4>().lanes==4,"tile lowering changed scalar/vector type contract");
}
void failed_event_dependency(const Device &device) {
    if(device.implementation()->kind()!=detail::BackendKind::interpreter && device.implementation()->kind()!=detail::BackendKind::cpu) return;
    detail::CompletionSource source{device.id()}; auto stream=require(device.create_stream());
    require(stream.wait(source.submission().event()));
    auto data=device.create_buffer<float>(1); const std::array value{1.f};
    CommandEncoder encoder; require(encoder.upload(data,std::span<const float>{value}));
    auto work=require(stream.submit(std::move(encoder)));
    check(!work.ready(),"explicit dependency performed a host wait or was ignored");
    source.finish(std::unexpected(Error{.message="controlled failure"}));
    check(!work.wait(),"event failure did not propagate into the next batch");
    CommandEncoder next; require(next.upload(data,std::span<const float>{value}));
    require(require(stream.submit(std::move(next))).wait());
}
}
int main(int argc,char **argv) {
    try {
        auto device=tests::create_device(argc>1?argv[1]:"");
        if(!device) { std::cerr<<device.error().describe()<<'\n'; return 77; }
        dynamic_signature(*device); tile_dot(*device); failed_event_dependency(*device);
        std::cout<<"recorded signatures, tile lowering and event dependencies passed\n";
    } catch(const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
}
