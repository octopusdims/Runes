#include <runes/algorithms.hpp>
#include "../common/backend_device.hpp"
#include <cmath>
#include <iostream>
#include <numeric>

using namespace runes;
using namespace runes::algorithms;
void check(bool b, const char *message) {
    if (!b) throw std::runtime_error(message);
}
template <class T> T take(std::expected<T, Error> x) {
    if (!x) throw std::runtime_error(x.error().describe());
    return std::move(*x);
}
void run(Device d, const Prepared &p) {
    CommandEncoder c;
    auto e = p.encode(c);
    if (!e) throw std::runtime_error(e.error().describe());
    take(d.submit(std::move(c))).wait().value();
}
int main(int argc, char **argv) {
    try {
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) return 77;
        auto d = *selected;
        std::vector<float> data(133);
        std::iota(data.begin(), data.end(), 1.f);
        auto a = take(d.create_buffer<float>(std::span<const float>{data}));
        auto b = d.create_buffer<float>(data.size()), c = d.create_buffer<float>(data.size());
        auto map = take(prepare_map(d, std::tuple{read_view(a)}, std::tuple{write_view(b), write_view(c)},
                                    [](dsl::Float x) { return std::tuple{x * 2.f, x + 1.f}; }));
        run(d, map);
        run(d, map);
        auto values = take(b.download());
        check(values.back() == 266.f, "map tail");
        SoAView<2, Access::read> soa{{b, c}, 0, data.size()};
        auto vectors = d.create_buffer<float2>(data.size());
        run(d, take(prepare_map(d, std::tuple{soa}, std::tuple{write_view(vectors)},
                                [](dsl::Float2 v) { return std::tuple{v}; })));
        check(take(vectors.download_at(132)) == float2{266, 134}, "SoA map");
        auto scratch = d.create_buffer<float>(reduction_workspace_size(data.size()));
        auto total = d.create_buffer<float>(1);
        auto sum = take(prepare_reduce_sum(d, read_view(a), write_view(total), scratch));
        run(d, sum);
        check(take(total.download_at(0)) == 8911.f, "sum tree/tail");
        run(d, take(prepare_reduce_min(d, read_view(a), write_view(total), scratch)));
        check(take(total.download_at(0)) == 1.f, "min");
        run(d, take(prepare_reduce_max(d, read_view(a), write_view(total), scratch)));
        check(take(total.download_at(0)) == 133.f, "max");
        auto ids = take(d.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{std::array{132u, 0u, 133u}}));
        auto dst = d.create_buffer<float>(3);
        auto status = d.create_buffer<std::uint32_t>(3);
        run(d, take(prepare_gather(d, std::tuple{read_view(a)}, read_view(ids), std::tuple{write_view(dst)},
                                   write_view(status))));
        check(take(dst.download_at(0)) == 133.f && take(dst.download_at(1)) == 1.f && take(status.download_at(2)) == 1u,
              "gather bounds");
        auto bad = write_view(b);
        bad.count--;
        check(!prepare_map(d, std::tuple{read_view(a)}, std::tuple{bad}, [](dsl::Float v) { return std::tuple{v}; }),
              "length mismatch");
        auto partial = write_view(a);
        partial.offset = 1;
        partial.count--;
        auto source = read_view(a);
        source.count--;
        check(!prepare_map(d, std::tuple{source}, std::tuple{partial}, [](dsl::Float v) { return std::tuple{v}; }),
              "partial alias");
        run(d, take(prepare_map(d, std::tuple{read_view(a)}, std::tuple{write_view(a)},
                                [](dsl::Float v) { return std::tuple{v + 1.f}; })));
        check(take(a.download_at(132)) == 134.f, "in-place map");
        auto empty = d.create_buffer<float>(0);
        auto nop = take(prepare_map(d, std::tuple{read_view(empty)}, std::tuple{write_view(empty)},
                                    [](dsl::Float v) { return std::tuple{v}; }));
        check(nop.dispatch_count() == 0, "empty map");
        run(d, take(prepare_reduce_sum(d, read_view(empty), write_view(total), empty)));
        check(take(total.download_at(0)) == 0.f, "empty reduction");
        run(d, take(prepare_reduce_min(d, read_view(empty), write_view(total), empty)));
        check(take(total.download_at(0)) == std::numeric_limits<float>::infinity(), "empty min");
        run(d, take(prepare_reduce_max(d, read_view(empty), write_view(total), empty)));
        check(take(total.download_at(0)) == -std::numeric_limits<float>::infinity(), "empty max");
        auto empty_indices = d.create_buffer<std::uint32_t>(0);
        check(take(prepare_gather(d, std::tuple{read_view(empty)}, read_view(empty_indices),
                                 std::tuple{write_view(empty)}, write_view(empty_indices))).dispatch_count() == 0,
              "empty gather");
        auto first_value = take(d.create_buffer<float>(std::span<const float>{std::array{3.f}}));
        auto second_value = take(d.create_buffer<float>(std::span<const float>{std::array{7.f}}));
        auto swap = take(prepare_map(d, std::tuple{read_view(first_value), read_view(second_value)},
                                     std::tuple{write_view(first_value), write_view(second_value)},
                                     [](dsl::Float x, dsl::Float y) { return std::tuple{y, x}; }));
        run(d, swap);
        check(take(first_value.download_at(0)) == 7.f && take(second_value.download_at(0)) == 3.f,
              "single-element multi-output in-place snapshots");
        check(!prepare_map(d, std::tuple{read_view(first_value)},
                           std::tuple{write_view(second_value), write_view(second_value)},
                           [](dsl::Float x) { return std::tuple{x, x}; }), "output alias");
        SoAView<2, Access::write> soa_output{{b, c}, 0, data.size()};
        run(d, take(prepare_map(d, std::tuple{read_view(vectors)}, std::tuple{soa_output},
                                [](dsl::Float2 v) { return std::tuple{v}; })));
        check(take(b.download_at(132)) == 266.f && take(c.download_at(132)) == 134.f, "AoS to SoA");
        const std::array sentinels{-123.f, -123.f, -123.f};
        auto gathered_a = take(d.create_buffer<float>(std::span{sentinels}));
        auto gathered_b = take(d.create_buffer<float>(std::span{sentinels}));
        run(d, take(prepare_gather(d, std::tuple{read_view(b), read_view(c)}, read_view(ids),
                                   std::tuple{write_view(gathered_a), write_view(gathered_b)}, write_view(status))));
        check(take(gathered_a.download_at(0)) == 266.f && take(gathered_b.download_at(0)) == 134.f &&
                  take(gathered_a.download_at(2)) == -123.f && take(gathered_b.download_at(2)) == -123.f &&
                  take(status.download_at(0)) == 0u && take(status.download_at(2)) == 1u,
              "multi-output gather status and preservation");
        std::vector<float> host_a{1, 2}, host_b(2), host_c(2);
        host_map(std::tuple{std::span{host_a}}, std::tuple{std::span{host_b}, std::span{host_c}},
                 [](float v) { return std::tuple{v * 2, v + 3}; });
        check(host_b[1] == 4 && host_c[0] == 4, "host multi-output map");
        bool rejected = false;
        try {
            host_map(std::tuple{std::span{host_a}}, std::tuple{std::span{host_b}.first(1)},
                     [](float v) { return std::tuple{v}; });
        } catch (const std::invalid_argument &) { rejected = true; }
        check(rejected, "host length mismatch");
        rejected = false;
        try {
            host_map(std::tuple{std::span{host_a}.first(1)}, std::tuple{std::span{host_a}.subspan(1)},
                     [](float v) { return std::tuple{v}; });
        } catch (const std::invalid_argument &) { rejected = true; }
        check(!rejected && host_a[1] == host_a[0], "host disjoint subranges");
        auto other = interpreter::create_device();
        auto foreign = other.create_buffer<float>(data.size());
        check(!prepare_map(d, std::tuple{read_view(a)}, std::tuple{write_view(foreign)},
                           [](dsl::Float v) { return std::tuple{v}; }),
              "cross device");
        check(!prepare_reduce_sum(d, read_view(a), write_view(total), empty), "short workspace");
        check(!prepare_gather(d, std::tuple{read_view(a)}, read_view(ids),
                              std::tuple{ArrayView<float, Access::write>{a, 0, 3}}, write_view(status)),
              "gather aliases source");
        std::vector<float> singular{std::numeric_limits<float>::infinity()};
        auto infinity = take(d.create_buffer<float>(std::span<const float>{singular}));
        run(d, take(prepare_reduce_min(d, read_view(infinity), write_view(total), empty)));
        check(std::isinf(take(total.download_at(0))), "min padding changed infinity");
        const std::array ties{-0.f, 0.f};
        auto tied = take(d.create_buffer<float>(std::span{ties}));
        run(d, take(prepare_reduce_min(d, read_view(tied), write_view(total), empty)));
        check(std::bit_cast<std::uint32_t>(take(total.download_at(0))) == 0x80000000u, "min tie changed first zero");
        run(d, take(prepare_reduce_max(d, read_view(tied), write_view(total), empty)));
        check(std::bit_cast<std::uint32_t>(take(total.download_at(0))) == 0x80000000u, "max tie changed first zero");
        const std::array unordered{std::bit_cast<float>(0x7fc01234u), 1.f};
        auto nan = take(d.create_buffer<float>(std::span{unordered}));
        run(d, take(prepare_reduce_min(d, read_view(nan), write_view(total), empty)));
        check(std::bit_cast<std::uint32_t>(take(total.download_at(0))) == 0x7fc01234u, "reduction NaN payload");
        Prepared retained;
        {
            auto local = take(d.create_buffer<float>(std::span<const float>{data}));
            retained = take(prepare_map(d, std::tuple{read_view(local)}, std::tuple{write_view(b)},
                                        [](dsl::Float v) { return std::tuple{v}; }));
        }
        run(d, retained);
        check(take(b.download_at(132)) == 133.f, "prepared captures lost lifetime");
        auto second_total = d.create_buffer<float>(1), second_scratch = d.create_buffer<float>(scratch.size());
        auto second = take(prepare_reduce_sum(d, read_view(a), write_view(second_total), second_scratch));
        CommandEncoder first_commands, second_commands;
        sum.encode(first_commands).value();
        second.encode(second_commands).value();
        auto first = take(d.submit(std::move(first_commands)));
        auto next = take(d.submit(std::move(second_commands)));
        first.wait().value();
        next.wait().value();
        check(take(total.download_at(0)) == take(second_total.download_at(0)), "independent workspaces");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
