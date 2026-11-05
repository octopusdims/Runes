#include <runes/backends/metal.hpp>
#include "backends/metal/metal_device.hpp"
#include <iostream>
#include <stdexcept>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

using namespace runes;

// Keep real Metal compilation, but model a kernel limit below the device limit
// so both cold and cached rejection are deterministic across GPU models.
@interface LimitedThreads : NSProxy {
    id _target;
    MTLCompileOptions *_compileOptions;
}
- (instancetype)initWithTarget:(id)target;
- (MTLCompileOptions *)compileOptions;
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
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return 32;
}
- (MTLCompileOptions *)compileOptions {
    return _compileOptions;
}
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error {
    _compileOptions = [options copy];
    return [_target newLibraryWithSource:source options:options error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError **)error {
    auto state = [_target newComputePipelineStateWithFunction:function error:error];
    return state == nil ? nil : (id<MTLComputePipelineState>)[[LimitedThreads alloc] initWithTarget:state];
}
@end

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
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
    const auto first = require(device.implementation()->compile(kernel.ir_ptr(), {.initial_threadgroup = {8, 8, 1}}));
    const auto second = require(device.implementation()->compile(kernel.ir_ptr(), {.initial_threadgroup = {4, 4, 1}}));
    check(first == second, "Metal workgroup hints should share one native pipeline");
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {8, 8, 1}}));
    auto output = device.create_buffer<std::uint32_t>(256);
    for (auto group : {ThreadgroupSize{8, 8, 1}, ThreadgroupSize{4, 4, 1}}) {
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), DispatchSize::two(16, 16), group));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < values.size(); ++i)
            check(values[i] == i, "initial Metal workgroup changed dispatch results");
    }
}

void pipeline_limit(Device &device) {
    auto native = (__bridge id<MTLDevice>)device.implementation()->native_handle();
    auto limited = (id<MTLDevice>)[[LimitedThreads alloc] initWithTarget:native];
    Device constrained{std::make_shared<metal::detail::MetalDevice>(limited)};
    Kernel2D kernel = [] {};
    const auto compile = [&](ThreadgroupSize group) {
        return constrained.implementation()->compile(kernel.ir_ptr(), {.initial_threadgroup = group});
    };
    const auto reject = [&] {
        const auto result = compile({8, 8, 1});
        check(!result && result.error().code == ErrorCode::invalid_binding &&
                  result.error().message.find("Metal pipeline") != std::string::npos,
              "Metal did not reject the kernel-specific thread limit during compile");
    };
    reject();
    const auto valid = require(compile({4, 4, 1}));
    reject();
    check(require(compile({8, 4, 1})) == valid,
          "rejected hint damaged the cached pipeline or excluded the exact limit");
}

void math_policy(Device &device) {
    auto native = (__bridge id<MTLDevice>)device.implementation()->native_handle();
    auto observed = [[LimitedThreads alloc] initWithTarget:native];
    Device constrained{std::make_shared<metal::detail::MetalDevice>((id<MTLDevice>)observed)};
    Kernel2D kernel = [](BufferRead<float> input, BufferWrite<std::uint32_t> output) {
        output.write(0u, cast<std::uint32_t>(input.read(0u) == 0.f));
    };
    for (const auto fast_math : {false, true}) {
        const auto pipeline = require(constrained.implementation()->compile(
            kernel.ir_ptr(), {.fast_math = fast_math, .initial_threadgroup = {1, 1, 1}}));
        check((pipeline->generated_source.find("0x7fffffffu") != std::string::npos) == !fast_math,
              "Metal predicate lowering did not honor fast_math");
        auto options = [observed compileOptions];
        check(options != nil, "Metal compilation did not provide math options");
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            check(options.mathMode == (fast_math ? MTLMathModeFast : MTLMathModeSafe),
                  "Metal algebra mode did not honor fast_math");
            check(options.mathFloatingPointFunctions == MTLMathFloatingPointFunctionsFast,
                  "Metal function mode changed ordinary finite-function accuracy");
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            check(options.fastMathEnabled == fast_math, "legacy Metal math mode did not honor fast_math");
#pragma clang diagnostic pop
        }
    }
}

void exceptional_functions(Device &device) {
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::bit_cast<float>(0x7fc12345u), negative_nan = std::bit_cast<float>(0xffc23456u);
    const std::array first{float4{0.f, -0.f, 0.f, -0.f}, float4{inf, -inf, nan, negative_nan},
                           float4{1.f, -1.f, 2.f, -2.f}, float4{100.f, -150.f, 2.f, -2.f}};
    const std::array second{float4{0.f, 0.f, -0.f, -0.f}, float4{1.f, 1.f, 1.f, 1.f}, float4{0.f, 0.f, 1.f, -1.f},
                            float4{1.f, 1.f, 2.f, -2.f}};
    auto a = require(device.create_buffer<float4>(first)), b = require(device.create_buffer<float4>(second));
    Kernel1D kernel = [](BufferRead<float4> a, BufferRead<float4> b, BufferWrite<uint4> output) {
        const auto i = dispatch_id().x, base = i * 6u;
        const auto x = a.read(i), y = b.read(i);
        output.write(base, bitcast<uint4>(exp(x)));
        output.write(base + 1u, bitcast<uint4>(exp2(x)));
        output.write(base + 2u, bitcast<uint4>(atan2(x, y)));
        output.write(base + 3u, bitcast<uint4>(make_float4(exp(extract<0>(x)), exp(extract<1>(x)), exp(extract<2>(x)),
                                                           exp(extract<3>(x)))));
        output.write(base + 4u, bitcast<uint4>(make_float4(exp2(extract<0>(x)), exp2(extract<1>(x)),
                                                           exp2(extract<2>(x)), exp2(extract<3>(x)))));
        output.write(base + 5u, bitcast<uint4>(make_float4(
                                    atan2(extract<0>(x), extract<0>(y)), atan2(extract<1>(x), extract<1>(y)),
                                    atan2(extract<2>(x), extract<2>(y)), atan2(extract<3>(x), extract<3>(y)))));
    };
    for (const auto optimize : {false, true})
        for (const auto fast_math : {false, true}) {
            auto output = device.create_buffer<uint4>(24u);
            auto pipeline = require(device.compile(kernel, {.fast_math = fast_math, .optimize_ir = optimize}));
            const auto source = pipeline.generated_source();
            check((source.find("0x40490fdbu") != std::string_view::npos) == !fast_math &&
                      (source.find("0x00400000u") != std::string_view::npos) == !fast_math,
                  "exception guards did not honor fast_math");
            CommandEncoder commands;
            require(commands.dispatch(pipeline(a, b, output), 4u));
            require(require(device.submit(std::move(commands))).wait());
            const auto actual = require(output.download());
            for (unsigned row = 0; row < first.size(); ++row)
                for (unsigned lane = 0; lane < 4u; ++lane)
                    for (unsigned operation = 0; operation < 6u; ++operation) {
                        if (fast_math && row < 2u) continue;
                        const auto kind = operation % 3u;
                        const auto bits = actual[row * 6u + operation][lane];
                        const auto value = std::bit_cast<float>(bits), x = first[row][lane], y = second[row][lane];
                        if (row == 0u && kind == 2u) {
                            constexpr std::array expected{0u, 0x80000000u, 0x40490fdbu, 0xc0490fdbu};
                            check(bits == expected[lane], "atan2 signed-zero result changed bits");
                            continue;
                        }
                        if (std::isnan(x)) {
                            check(std::isnan(value), "exceptional function lost NaN classification");
                            if (kind != 2u)
                                check(bits == std::bit_cast<std::uint32_t>(x), "exponential lost quiet NaN payload");
                            continue;
                        }
                        const auto expected = kind == 0u ? std::exp(x) : kind == 1u ? std::exp2(x) : std::atan2(x, y);
                        if (!std::isfinite(expected) || expected == 0.f)
                            check(bits == std::bit_cast<std::uint32_t>(expected),
                                  "exponential infinity or zero changed");
                        else
                            check(std::isfinite(value) &&
                                      std::abs(value - expected) <= 1e-6f + 1e-5f * std::abs(expected),
                                  "finite native function accuracy changed");
                    }
        }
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
            math_policy(*device);
            exceptional_functions(*device);
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
