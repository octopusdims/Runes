#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#endif
#include <runes/runtime/diagnostics.hpp>
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <runes/core/data_io.hpp>
#ifdef RUNES_TEST_CPU
#include "../common/cpu_test_device.hpp"
#endif
#include <cstring>
#include <iostream>
#include <optional>
#include <chrono>
#include <filesystem>
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/graphics.hpp>
#endif

namespace storage_fixture {
struct Flag {
    bool enabled{true};
    std::uint32_t value{7};
};
struct Record {
    bool active{true};
    runes::float3 direction{1, 2, 3};
    float gain{4};
    std::int32_t code{-3};
    std::array<Flag, 2> flags{};
    runes::bool3 mask{true, false, true};
    runes::float3x3 matrix{{runes::float3{1, 2, 3}, runes::float3{4, 5, 6}, runes::float3{7, 8, 9}}};
    std::uint32_t tag{0};
    float weights[2]{11, 13};
};
struct Different {
    bool active;
    runes::float3 direction;
};
struct Padded {
    bool active;
    runes::float3 direction;
    std::uint32_t tag;
};
struct OtherPadded {
    bool active;
    runes::float3 direction;
    std::uint32_t tag;
};
struct Collision {
    float load;
    float store;
    float get;
};
struct Wide {
    unsigned a0{1}, a1{2}, a2{3}, a3{4}, a4{5}, a5{6}, a6{7}, a7{8}, a8{9}, a9{10};
    unsigned a10{11}, a11{12}, a12{13}, a13{14}, a14{15}, a15{16}, a16{17}, a17{18}, a18{19}, a19{20};
};
struct Range {
    unsigned begin{}, count{};
};
struct Indirect {
    bool enabled{};
    Range range;
    runes::float3 offset{};
    runes::float4x4 frame{};
};
struct Entry {
    unsigned operation{};
    runes::float3 value{};
};
using EmptyMember = std::tuple<unsigned, std::tuple<>>;
} // namespace storage_fixture
RUNES_STRUCT(storage_fixture::Flag, enabled, value);
RUNES_STRUCT(storage_fixture::Record, active, direction, gain, code, flags, mask, matrix, tag, weights);
RUNES_STRUCT(storage_fixture::Different, active, direction);
RUNES_STRUCT(storage_fixture::Padded, active, direction, tag);
RUNES_STRUCT(storage_fixture::OtherPadded, active, direction, tag);
RUNES_STRUCT(storage_fixture::Collision, load, store, get);
RUNES_STRUCT(storage_fixture::Wide, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18,
             a19);
RUNES_STRUCT(storage_fixture::Range, begin, count);
RUNES_STRUCT(storage_fixture::Indirect, enabled, range, offset, frame);
RUNES_STRUCT(storage_fixture::Entry, operation, value);

using namespace runes;
using storage_fixture::Record;
namespace rd = runes::detail;
namespace {
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
void run(Device &device, BoundKernel kernel, std::uint32_t count) {
    CommandEncoder commands;
    require(commands.dispatch(std::move(kernel), count, 1u));
    require(require(device.submit(std::move(commands))).wait());
}
bool same(std::span<const Record> a, std::span<const Record> b) {
    return rd::semantic_words(a) == rd::semantic_words(b);
}
std::vector<Record> initial() {
    std::vector<Record> records(5);
    for (std::size_t i = 0; i < records.size(); ++i) {
        auto &r = records[i];
        r.tag = std::uint32_t(i);
        r.gain += float(i);
        r.active = i % 2 == 0;
        r.flags[1] = {i % 2 != 0, std::uint32_t(17 + i)};
        r.mask = {i % 2 == 0, i % 2 != 0, true};
    }
    return records;
}
void transfers(Device &device) {
    const auto source = initial();
    auto buffer = require(device.create_buffer<Record>(source));
    check(buffer.state()->element_size == data_layout<Record>().size, "allocation used the host record stride");
    check(same(require(buffer.download()), source), "host record upload/download changed fields");
    const auto frozen = require(device.create_immutable_buffer<Record>(source));
    check(same(require(frozen.download()), source), "immutable record round trip failed");
    check(frozen.state()->immutable_words().size() == source.size() * data_layout<Record>().scalar_count,
          "immutable record words include padding");
    auto opaque = require(device.create_immutable_buffer<Record>(source, ImmutableBufferPolicy::opaque));
    check(!opaque.state()->has_immutable_contents() && opaque.state()->immutable_words().empty(),
          "opaque record retained specialization contents");
    auto bytes = require(rhi::download_buffer(frozen.state(), 0, frozen.state()->size_bytes()));
    check(bytes == rd::pack_storage<Record>(source), "device record layout differs from canonical packing");
    Record replacement;
    replacement.gain = 47;
    replacement.flags[0] = {false, 53};
    require(buffer.upload_at(2, replacement));
    const auto one = require(buffer.download_at(2));
    check(same(std::span{&one, 1}, std::span{&replacement, 1}), "host indexed record transfer failed");
    check(!buffer.download_at(source.size()) && !buffer.upload_at(source.size(), replacement),
          "host record bounds accepted");
    auto target = device.create_uninitialized_buffer<Record>(source.size());
    CommandEncoder commands;
    require(commands.copy<Record>(frozen, target, source.size()));
    require(commands.upload(target, std::span{&replacement, 1}, 1));
    auto download = require(commands.download(target));
    require(require(device.submit(std::move(commands))).wait());
    auto expected = source;
    expected[1] = replacement;
    check(same(require(download.wait()), expected), "record copy/partial upload/readback failed");
    auto uniform = device.create_uniform(replacement);
    auto value = require(uniform.read());
    check(same(std::span{&value, 1}, std::span{&replacement, 1}), "record uniform round trip failed");
    require(uniform.update(source[0]));
    CommandEncoder update;
    require(update.update(uniform, source[3]));
    require(require(device.submit(std::move(update))).wait());
    value = require(uniform.read());
    check(same(std::span{&value, 1}, std::span{&source[3], 1}), "queued record uniform update failed");
}

void device_storage(Device &device) {
    Callable<Record(Record, Record)> transform = [](Value<Record> input, Value<Record> settings) {
        Var<Record> result{input};
        result.gain.store(input.gain + settings.gain);
        result.flags[0].enabled.store(!input.flags[0].enabled);
        result.weights[1].store(settings.weights[0]);
        return result.load();
    };
    Kernel1D kernel = [&](BufferRead<Record> input, Uniform<Record> settings, BufferWrite<Record> output) {
        const auto i = dispatch_id().x;
        PrivateArray<Record> scratch{2};
        const auto value = transform(input.read(i), settings.value());
        scratch.write(i % 2u, value);
        output.write(i, scratch.read(i % 2u));
    };
    if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
#ifdef RUNES_TEST_MSL
    for (bool indirect : {false, true}) {
        auto msl = require(codegen::compile_msl(runes::tests::executable(kernel), {.force_argument_buffer = indirect}));
        check(msl.source.find("void *arg") == std::string::npos && msl.source.find("uchar *arg") != std::string::npos,
              "MSL record storage declaration is invalid");
    }
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    auto source = initial();
    auto input = require(device.create_buffer<Record>(source));
    Record settings;
    settings.gain = 17;
    settings.weights[0] = 19;
    auto uniform = device.create_uniform(settings);
    auto output = device.create_buffer<Record>(source.size());
    auto expected = source;
    for (auto &r : expected) {
        r.gain += settings.gain;
        r.flags[0].enabled = !r.flags[0].enabled;
        r.weights[1] = settings.weights[0];
    }
    for (bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        run(device, pipeline(input, uniform, output), std::uint32_t(source.size()));
        check(same(require(output.download()), expected), "device aggregate buffer/uniform/private array differs");
    }
    // No private storage: exercise CPU vectorized record accesses, including
    // aliased bindings and bool vectors whose device elements are words.
    Kernel1D copy = [](BufferRead<Record> source, BufferWrite<Record> target) {
        const auto i = dispatch_id().x;
        auto snapshot = source.read(i);
        target.write(i, snapshot);
    };
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::ir_fixture(copy.ast_function())));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::ir_fixture(copy.ast_function())));
#endif
    auto copied = require(device.compile(copy));
    run(device, copied(input, input), std::uint32_t(source.size()));
    check(same(require(input.download()), source), "aliased whole-record copy changed fields");
}

void immutable_fields(Device &device) {
    auto source = initial();
    for (std::size_t i = 0; i < source.size(); ++i) {
        source[i].tag = i % 2 ? 9u : 4u;
        source[i].gain = i % 2 ? 3.f : 0.f;
        source[i].code = i % 2 ? -7 : 11;
    }
    const auto record = [](ImmutableBuffer<Record> table) {
        return Kernel1D{[table](BufferWrite<float> output) {
            const auto i = dispatch_id().x;
            const auto value = table->read(i);
            const auto result = dispatch(
                value.tag, DispatchCandidates{std::array{4u}}, [&] { return value.gain + cast<float>(value.code); },
                dispatch_case(4u, [&] { return value.gain + 2.f; }));
            output.write(i, result);
        }};
    };
    auto a = require(device.create_immutable_buffer<Record>(source));
    auto same_data = require(device.create_immutable_buffer<Record>(source));
    auto opaque = require(device.create_immutable_buffer<Record>(source, ImmutableBufferPolicy::opaque));
    auto changed = source;
    changed[3].code = -5;
    auto b = require(device.create_immutable_buffer<Record>(changed));
    auto output = device.create_buffer<float>(source.size());
    CompilationDiagnostics first, repeat, different;
    auto pa = require(device.compile(record(a), {.diagnostics = &first}));
    auto again = require(device.compile(record(same_data), {.diagnostics = &repeat}));
    auto pb = require(device.compile(record(b), {.diagnostics = &different}));
    if (repeat.backend_cache_lookup) check(repeat.backend_cache_hit, "equal record contents missed cache");
    if (different.backend_cache_lookup) check(!different.backend_cache_hit, "changed record contents reused cache");
    run(device, pa(output), std::uint32_t(source.size()));
    check(require(output.download()) == std::vector<float>{2, -4, 2, -4, 2},
          "record facts lost field types or row correlation");
    run(device, again(output), std::uint32_t(source.size()));
    check(require(output.download()) == std::vector<float>{2, -4, 2, -4, 2}, "equal capture cache changed output");
    run(device, pb(output), std::uint32_t(source.size()));
    check(require(output.download()) == std::vector<float>{2, -4, 2, -2, 2},
          "changed capture cache retained stale fields");
    for (bool optimize : {false, true}) {
        auto pipeline = require(device.compile(record(opaque), {.optimize_ir = optimize}));
        run(device, pipeline(output), std::uint32_t(source.size()));
        check(require(output.download()) == std::vector<float>{2, -4, 2, -4, 2},
              "opaque/default dispatch semantics changed");
    }
}

void field_access(Device &device) {
    const auto source = initial();
    auto records = require(device.create_buffer<Record>(source));
    Record settings;
    settings.gain = 23;
    settings.weights[1] = 29;
    auto uniform = device.create_uniform(settings);
    Kernel1D fields = [](BufferReadWrite<Record> values, Uniform<Record> config) {
        const auto i = dispatch_id().x;
        auto cell = values[i];
        cell.gain.store(cell.gain.load() + config.ref().gain.load());
        cell.flags[1].enabled.store(!cell.flags[1].enabled.load());
        PrivateArray<Record> local{2};
        local[i % 2u].flags[1].store(cell.flags[0].load());
        cell.flags[0].store(local[i % 2u].flags[1].load());
        cell.weights[1].store(config.ref().weights[1].load());
    };
    auto expected = source;
    for (auto &r : expected) {
        r.gain += settings.gain;
        r.flags[1].enabled = !r.flags[1].enabled;
        r.weights[1] = settings.weights[1];
    }
    for (bool optimize : {false, true}) {
        require(records.upload(std::span<const Record>{source}));
        auto pipeline = require(device.compile(fields, {.optimize_ir = optimize}));
        run(device, pipeline(records, uniform), std::uint32_t(source.size()));
        check(same(require(records.download()), expected), "named field write changed a neighboring field");
    }
    Kernel1D write_only = [records] { records->at(0u).gain.store(71.f); };
    check(runes::tests::bindings(write_only).size() == 1 &&
              runes::tests::bindings(write_only)[0].descriptor.access == runes::ResourceAccess::write,
          "writing a named field acquired read access");
    for (const auto &node : runes::tests::executable(write_only).nodes)
        check(node.kind != ir::NodeKind::buffer_read, "field write read an entire record");
    run(device, require(device.compile(write_only))(), 1);
    expected[0].gain = 71;
    check(same(require(records.download()), expected), "captured field write corrupted other fields");
    Kernel1D read_only = [records](BufferWrite<float> out) { out.write(0u, records->at(0u).gain.load()); };
    check(runes::tests::bindings(read_only).size() == 1 &&
              runes::tests::bindings(read_only)[0].descriptor.access == runes::ResourceAccess::read,
          "reading a named field acquired write access");
    auto malformed = std::make_shared<ir::Function>(runes::tests::executable(read_only));
    for (auto &node : malformed->nodes)
        if (node.kind == ir::NodeKind::buffer_read) {
            ++node.immediate[1];
            break;
        }
    check(!ir::validate(*malformed), "field semantic identity did not match its validated offset");
    Kernel1D invalid = [records] { (void)records->at(0u).weights[2].load(); };
    check(invalid.build_error().has_value(), "fixed-array field accepted a host out-of-bounds index");
    for (const auto kind : {ir::NodeKind::private_read, ir::NodeKind::uniform_read}) {
        auto bad = std::make_shared<ir::Function>(runes::tests::ir_fixture(fields.ast_function()));
        bool changed = false;
        for (auto &node : bad->nodes)
            if (node.kind == kind) {
                ++node.immediate[1];
                changed = true;
                break;
            }
        check(changed && !ir::validate(*bad), "private/uniform field identity bypassed validation");
    }
    using Ref = decltype(std::declval<BufferRead<Record>>().at(0u));
    std::optional<Ref> escaped;
    Kernel1D first = [&](BufferRead<Record> values) { escaped.emplace(values[0u]); };
    check(!first.build_error(), "record field view failed during its own recording");
    Kernel1D second = [&] { (void)escaped->flags[0].enabled.load(); };
    check(second.build_error().has_value(), "record storage view escaped its recording context");
}

void interpreter_bounds(Device &device) {
    auto values = device.create_buffer<Record>(1);
    for (bool optimize : {false, true}) {
        for (bool private_storage : {false, true}) {
            Kernel1D bad = [=] {
                if (private_storage) {
                    PrivateArray<Record> local{1};
                    values->at(0u).gain.store(local[1u].gain.load());
                } else {
                    values->at(0u).gain.store(values->at(1u).gain.load());
                }
            };
            auto pipeline = require(device.compile(bad, {.optimize_ir = optimize}));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(), 1u, 1u));
            auto completion = require(device.submit(std::move(commands)));
            auto result = completion.wait();
            check(!result && result.error().code == ErrorCode::out_of_bounds,
                  "aggregate field read lost the interpreter bounds error");
        }
    }
}

void storage_contracts(Device &device) {
    using namespace storage_fixture;
    Kernel1D empty_buffer = [](BufferRead<std::tuple<>> input) { (void)input.read(1u); };
    Kernel1D empty_field = [](Uniform<EmptyMember> input) { (void)input.value(); };
    Kernel1D empty_private = [] {
        PrivateArray<EmptyMember> input{1};
        (void)input[1u].load();
    };
    check(empty_buffer.build_error() && empty_field.build_error() && empty_private.build_error(),
          "empty storage erased a read and its bounds effect");

    auto wide = device.create_buffer<Wide>(2);
    Kernel1D wide_kernel = [](BufferWrite<Wide> output) {
        PrivateArray<Wide> local{1};
        output[0u].store(local[0u].load());
        local[0u].store(Wide{});
        local[0u].a19.store(local[0u].a0.load() + local[0u].a18.load());
        output[1u].store(local[0u].load());
    };
    run(device, require(device.compile(wide_kernel))(wide), 1);
    const auto wide_values = require(wide.download());
    for (auto word : rd::semantic_words<Wide>(std::span{wide_values}.first(1)))
        check(word == 0, "private record storage used host member defaults instead of zero initialization");
    check(rd::semantic_words<Wide>(std::span{wide_values}.subspan(1)) == rd::semantic_words<Wide>(std::array{Wide{}}),
          "twenty-field storage or host default construction changed fields");
    auto zeroed = device.create_buffer<Record>(1);
    for (auto word : rd::semantic_words<Record>(require(zeroed.download())))
        check(word == 0, "buffer storage used host member defaults instead of zero initialization");

    auto collisions = require(device.create_buffer<Collision>(std::array{Collision{3, 5, 7}}));
    Kernel1D collision = [](BufferReadWrite<Collision> input) {
        auto item = input[0u];
        field<&Collision::load>(item).store(field<&Collision::store>(item).load());
        field<&Collision::get>(item).store(11.f);
    };
    run(device, require(device.compile(collision))(collisions), 1);
    const auto actual = require(collisions.download_at(0));
    check(actual.load == 5 && actual.store == 5 && actual.get == 11, "storage field names collided with operations");

    Kernel1D reader = [](BufferRead<Padded> input, BufferWrite<unsigned> output) {
        output.write(0u, input[0u].tag.load());
    };
    auto pipeline = require(device.compile(require(Kernel::create(runes::tests::executable(reader)))));
    auto wrong = device.create_buffer<OtherPadded>(1);
    auto output = device.create_buffer<unsigned>(1);
    std::array bindings{wrong.binding(), output.binding()};
    CommandEncoder commands;
    auto result = commands.dispatch(require(pipeline.bind(bindings)), 1u, 1u);
    check(!result && result.error().code == ErrorCode::invalid_binding, "equal-size different record type was bound");
    auto different = runes::tests::executable(reader);
    different.parameters[0].element_type = runes::type_of<OtherPadded>();
    check(ir::stable_hash(different) != ir::stable_hash(runes::tests::executable(reader)),
          "record identity was absent from the cache key");

    auto source = initial();
    source[0].gain = std::bit_cast<float>(0x7fc12345u);
    source[1].direction[0] = std::bit_cast<float>(1u);
    source[2].direction[1] = -0.f;
    source[3].matrix(1, 2) = std::bit_cast<float>(0xff800000u);
    auto input = require(device.create_immutable_buffer<Record>(source));
    auto target = device.create_buffer<Record>(source.size());
    Kernel1D copy = [input](BufferWrite<Record> target) {
        const auto i = dispatch_id().x;
        target[i].store(input->read(i));
    };
    for (bool optimize : {false, true}) {
        run(device, require(device.compile(copy, {.optimize_ir = optimize}))(target), unsigned(source.size()));
        check(same(require(target.download()), source), "record storage changed exceptional floating-point bits");
    }
}

void padding_and_policy(Device &device) {
    using storage_fixture::Padded;
    std::array<Padded, 2> a, b;
    std::memset(a.data(), 0x11, sizeof(a));
    std::memset(b.data(), 0x77, sizeof(b));
    for (auto *items : {&a, &b})
        for (unsigned i = 0; i < items->size(); ++i) {
            (*items)[i].active = i != 0;
            (*items)[i].direction = {1.f, 2.f, 3.f};
            (*items)[i].tag = 5u + i;
        }
    check(std::memcmp(a.data(), b.data(), sizeof(a)) != 0, "padding fixture did not contain distinct padding");
    check(rd::pack_storage<Padded>(a) == rd::pack_storage<Padded>(b), "host padding entered uploaded bytes");
    auto first = require(device.create_immutable_buffer<Padded>(a));
    auto same_contents = require(device.create_immutable_buffer<Padded>(b));
    b[1].tag = 23;
    auto changed = require(device.create_immutable_buffer<Padded>(b));
    auto opaque = require(device.create_immutable_buffer<Padded>(b, ImmutableBufferPolicy::opaque));
    auto mutable_input = require(device.create_buffer<Padded>(a));
    const auto record = [](auto input) {
        return Kernel1D{[input](BufferWrite<unsigned> output) {
            const auto i = dispatch_id().x;
            output.write(i, input->at(i).tag.load());
        }};
    };
    CompilationDiagnostics da, db, dc, limited, opaque_diagnostics, mutable_diagnostics;
    auto pa = require(device.compile(record(first), {.diagnostics = &da}));
    auto pb = require(device.compile(record(same_contents), {.diagnostics = &db}));
    auto pc = require(device.compile(record(changed), {.diagnostics = &dc}));
    check(da.preparation.optimizations.fact_bytes == a.size() * data_layout<Padded>().scalar_count * 4,
          "record fact budget counted padding or omitted fields");
    if (db.backend_cache_lookup) check(db.backend_cache_hit, "host padding prevented pipeline cache reuse");
    if (dc.backend_cache_lookup) check(!dc.backend_cache_hit, "changed field reused stale pipeline facts");
    if (db.cpu_object_cache_hit) check(*db.cpu_object_cache_hit, "host padding prevented CPU object cache reuse");
    if (dc.cpu_object_cache_hit) check(!*dc.cpu_object_cache_hit, "changed field reused a stale CPU object");
    auto generic = require(device.compile(record(first), {.immutable_fact_bytes = 0, .diagnostics = &limited}));
    auto hidden = require(device.compile(record(opaque), {.diagnostics = &opaque_diagnostics}));
    auto dynamic = require(device.compile(record(mutable_input), {.diagnostics = &mutable_diagnostics}));
    check(limited.preparation.optimizations.fact_bytes == 0 &&
              opaque_diagnostics.preparation.optimizations.fact_bytes == 0 &&
              mutable_diagnostics.preparation.optimizations.fact_bytes == 0,
          "read-only, opaque or over-budget resources exposed immutable facts");
    auto output = device.create_buffer<unsigned>(2);
    for (auto *pipeline : {&pa, &pb, &generic}) {
        run(device, (*pipeline)(output), 2);
        check(require(output.download()) == std::vector<unsigned>{5, 6}, "padding or budget changed record values");
    }
    for (auto *pipeline : {&pc, &hidden}) {
        run(device, (*pipeline)(output), 2);
        check(require(output.download()) == std::vector<unsigned>{5, 23}, "changed or opaque record was stale");
    }
    require(mutable_input.upload(std::span<const Padded>{b}));
    run(device, dynamic(output), 2);
    check(require(output.download()) == std::vector<unsigned>{5, 23},
          "shader read-only access became content immutability");
}

// An immutable row selects a range in a second typed table. Disabled rows
// deliberately contain invalid indices: facts must retain the row predicate,
// and lowering must not move their reads outside the guard.
void indirect_records(Device &device) {
    using namespace storage_fixture;
    std::array rows{Indirect{true, {1, 2}, {1, 2, 3}}, Indirect{false, {~0u, 7}, {4, 5, 6}},
                    Indirect{true, {0, 1}, {7, 8, 9}}, Indirect{true, {2, 1}, {10, 11, 12}}};
    std::array entries{Entry{7, {2, 3, 4}}, Entry{7, {5, 6, 7}}, Entry{91, {8, 9, 10}}};
    const auto record = [](auto indices, auto values) {
        return Kernel1D{[indices, values](BufferWrite<float3> output) {
            const auto i = dispatch_id().x;
            const auto row = indices->read(i);
            Var<float3> result{row.offset};
            if_(row.enabled, [&] {
                for_(row.range.count, [&](UInt j) {
                    const auto entry = values->read(row.range.begin + j);
                    result = result + dispatch(
                                          entry.operation, DispatchCandidates{std::array{7u}},
                                          [&] { return -entry.value; }, dispatch_case(7u, [&] { return entry.value; }));
                });
            });
            output.write(i, result);
        }};
    };
    const std::vector<float3> expected{{-2, -1, 0}, {4, 5, 6}, {9, 11, 13}, {2, 2, 2}};
    auto output = device.create_buffer<float3>(rows.size());
    const auto verify = [&](auto &pipeline, const auto &reference) {
        run(device, pipeline(output), unsigned(rows.size()));
        check(require(output.download()) == reference, "indirect record facts changed a guarded range or default");
    };
    auto indices = require(device.create_immutable_buffer<Indirect>(rows));
    auto values = require(device.create_immutable_buffer<Entry>(entries));
    auto kernel = record(indices, values);
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::ir_fixture(kernel.ast_function())));
#endif
    for (bool optimize : {false, true}) {
        for (bool facts : {false, true}) {
            CompilationDiagnostics diagnostics;
            auto pipeline =
                require(device.compile(kernel, {.optimize_ir = optimize,
                                                .immutable_fact_bytes = facts ? immutable_buffer_fact_limit : 0u,
                                                .diagnostics = &diagnostics}));
            verify(pipeline, expected);
            if (optimize && !facts)
                check(diagnostics.preparation.optimizations.fact_bytes == 0,
                      "disabled facts admitted indirect records");
        }
    }
    auto equal = require(device.create_immutable_buffer<Entry>(entries));
    // Native pipeline caches may retain weak references. Keep the matching
    // pipeline alive while asking for an equivalent capture.
    auto retained = require(device.compile(kernel));
    verify(retained, expected);
    CompilationDiagnostics repeat, changed;
    auto same = require(device.compile(record(indices, equal), {.diagnostics = &repeat}));
    if (repeat.backend_cache_lookup) check(repeat.backend_cache_hit, "equal indirect table missed the cache");
    verify(same, expected);
    entries[2].value = {4, 5, 6};
    auto revised = expected;
    revised[0] = {2, 3, 4};
    revised[3] = {6, 6, 6};
    auto replacement = require(device.create_immutable_buffer<Entry>(entries));
    auto updated = require(device.compile(record(indices, replacement), {.diagnostics = &changed}));
    if (changed.backend_cache_lookup) check(!changed.backend_cache_hit, "changed indirect field reused stale facts");
    verify(updated, revised);
    auto hidden_indices = require(device.create_immutable_buffer<Indirect>(rows, ImmutableBufferPolicy::opaque));
    auto hidden_values = require(device.create_immutable_buffer<Entry>(entries, ImmutableBufferPolicy::opaque));
    CompilationDiagnostics hidden;
    auto opaque = require(device.compile(record(hidden_indices, hidden_values), {.diagnostics = &hidden}));
    check(hidden.preparation.optimizations.fact_bytes == 0, "opaque indirect records exposed contents");
    verify(opaque, revised);
    auto mutable_values = require(device.create_buffer<Entry>(entries));
    auto dynamic = require(device.compile(record(indices, mutable_values)));
    entries[2].value = {8, 9, 10};
    require(mutable_values.upload(std::span<const Entry>{entries}));
    verify(dynamic, expected);
}

template <class Resource, class T>
concept WritesVariable = requires(Resource &buffer, Var<T> &value) { buffer.write(0u, value); };
static_assert(WritesVariable<BufferWrite<Record>, Record>);
static_assert(!WritesVariable<BufferRead<Record>, Record>);
static_assert(!WritesVariable<BufferWrite<Record>, storage_fixture::Different>);
static_assert(!WritesVariable<BufferWrite<float>, unsigned>);
static_assert(WritesVariable<rd::CapturedBuffer<Record>, Record>);
static_assert(!WritesVariable<rd::CapturedBuffer<Record, false>, Record>);

void variable_writes(Device &device) {
    auto records = device.create_buffer<Record>(2);
    auto count = device.create_buffer<unsigned>(1);
    Kernel1D kernel = [records, count](BufferWrite<Record> out, BufferReadWrite<unsigned> sums) {
        Var<Record> value;
        value.tag = 31u;
        out.write(0u, value);
        value.tag = 37u;
        records->write(1u, value);
        Var<unsigned> delta{3u};
        (void)sums.atomic_fetch_add(0u, delta);
        delta = 5u;
        (void)count->atomic_fetch_add(0u, delta);
    };
    for (bool optimize : {false, true}) {
        require(count.upload_at(0, 0u));
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        run(device, pipeline(records, count), 1);
        const auto actual = require(records.download());
        check(actual[0].tag == 31u && actual[1].tag == 37u && require(count.download_at(0)) == 8u,
              "variable buffer writes did not retain each statement's snapshot");
    }
}

#ifdef RUNES_TEST_MSL_GRAPHICS
void raster_codegen() {
    using namespace runes::graphics;
    using In = StageIO<>;
    using VertexOut = StageIO<Position>;
    using FragmentOut = StageIO<Color<0u, float4>>;
    const auto vertex = make_vertex_shader<In, VertexOut>([](VertexInput<In>, VertexOutput<VertexOut> output) {
        Value<Record> record{Record{}};
        output.position(make_float4(record.gain, 0.f, 0.f, 1.f));
    });
    const auto fragment =
        make_fragment_shader<In, FragmentOut>([](FragmentInput<In>, FragmentOutput<FragmentOut> output) {
            Value<Record> record{Record{}};
            output.color(make_float4(record.gain, 0.f, 0.f, 1.f));
        });
    require(runes::codegen::compile_graphics_msl(runes::tests::ir_fixture(vertex.ast_function()),
                                                 runes::tests::ir_fixture(fragment.ast_function()), VertexLayout{4}));
}
#endif
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
#ifdef RUNES_TEST_CPU
        if (argc > 1 && std::string_view{argv[1]} == "--cpu") {
            const auto cache =
                std::filesystem::current_path() /
                ("struct-storage-cache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            device = cpu::create_device({.worker_threads = 2, .cache_directory = cache});
            if (!device) throw std::runtime_error{device.error().describe()};
        }
#endif
        transfers(*device);
        device_storage(*device);
        immutable_fields(*device);
        field_access(*device);
        storage_contracts(*device);
        padding_and_policy(*device);
        indirect_records(*device);
        variable_writes(*device);
#ifdef RUNES_TEST_MSL_GRAPHICS
        raster_codegen();
#endif
        if (argc == 1) interpreter_bounds(*device);
#ifdef RUNES_TEST_CPU
        if (argc > 1 && std::string_view{argv[1]} == "--cpu") {
            for (unsigned width : {1u, 4u, 8u, 16u}) {
                auto cpu = require(tests::create_cpu_device({.worker_threads = 2}, width));
                device_storage(cpu);
                immutable_fields(cpu);
                field_access(cpu);
            }
        }
#endif
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
