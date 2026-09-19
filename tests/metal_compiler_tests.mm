#include <runes/metal.hpp>
#include "../src/backends/metal/metal_device.hpp"
#include <iostream>
#include <stdexcept>

using namespace runes;

// Keep real Metal compilation, but model a kernel limit below the device limit
// so both cold and cached rejection are deterministic across GPU models.
@interface LimitedThreads : NSProxy {
    id _target;
}
- (instancetype)initWithTarget:(id)target;
@end

@implementation LimitedThreads
- (instancetype)initWithTarget:(id)target {
    _target = target;
    return self;
}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)selector {
    return [_target methodSignatureForSelector:selector];
}
- (void)forwardInvocation:(NSInvocation *)invocation {
    [invocation invokeWithTarget:_target];
}
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 32; }
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function
                                                           error:(NSError **)error {
    auto state = [_target newComputePipelineStateWithFunction:function error:error];
    return state == nil ? nil : (id<MTLComputePipelineState>)[[LimitedThreads alloc] initWithTarget:state];
}
@end

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}

void initial_workgroup(Device &device) {
    Kernel2D kernel = [](BufferWrite<std::uint32_t> output) {
        const auto i = dispatch_id();
        output.write(i.y * 16u + i.x, i.x + i.y * 16u);
    };
    const auto first = require(device.implementation()->compile(kernel.ir_ptr(), {.initial_threadgroup={8,8,1}}));
    const auto second = require(device.implementation()->compile(kernel.ir_ptr(), {.initial_threadgroup={4,4,1}}));
    check(first == second, "Metal workgroup hints should share one native pipeline");
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup={8,8,1}}));
    auto output = device.create_buffer<std::uint32_t>(256);
    for (auto group : {ThreadgroupSize{8,8,1}, ThreadgroupSize{4,4,1}}) {
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), DispatchSize::two(16,16), group));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < values.size(); ++i)
            check(values[i] == i, "initial Metal workgroup changed dispatch results");
    }
}

void pipeline_limit(Device &device) {
    auto native = (__bridge id<MTLDevice>)device.implementation()->native_handle();
    auto limited = (id<MTLDevice>)[[LimitedThreads alloc] initWithTarget:native];
    Device constrained{std::make_shared<metal::MetalDevice>(limited)};
    Kernel2D kernel = [] {};
    const auto compile = [&](ThreadgroupSize group) {
        return constrained.implementation()->compile(kernel.ir_ptr(), {.initial_threadgroup=group});
    };
    const auto reject = [&] {
        const auto result = compile({8,8,1});
        check(!result && result.error().code == ErrorCode::invalid_binding &&
              result.error().message.find("Metal pipeline") != std::string::npos,
              "Metal did not reject the kernel-specific thread limit during compile");
    };
    reject();
    const auto valid = require(compile({4,4,1}));
    reject();
    check(require(compile({8,4,1})) == valid,
          "rejected hint damaged the cached pipeline or excluded the exact limit");
}
} // namespace

int main() {
    @autoreleasepool {
        auto device = metal::create_device();
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return 77;
        }
        try {
            initial_workgroup(*device);
            pipeline_limit(*device);
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
