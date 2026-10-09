#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#define RUNES_CPU_BVH_SSE2 1
#endif

namespace runes::cpu::internal::bvh {
using Vec = std::array<float, 3>;
struct Bounds {
    Vec lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    void include(const Vec &p) {
        for (unsigned a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], p[a]);
            hi[a] = std::max(hi[a], p[a]);
        }
    }
    void include(const Bounds &b) {
        include(b.lo);
        include(b.hi);
    }
    float area() const {
        const auto x = std::max(0.f, hi[0] - lo[0]), y = std::max(0.f, hi[1] - lo[1]), z = std::max(0.f, hi[2] - lo[2]);
        return 2.f * (x * y + x * z + y * z);
    }
};
struct Item {
    Bounds bounds;
    Vec center;
    std::uint32_t id;
};
struct alignas(64) Node {
    std::array<std::array<float, 4>, 3> lo{}, hi{};
    std::array<std::uint32_t, 4> child{}, count{};
};
struct Tree {
    std::vector<Node> nodes;
    std::vector<std::uint32_t> order;
    static constexpr std::uint32_t leaf = 0x80000000u;
    struct Range {
        std::size_t begin, end;
        Bounds bounds;
    };
    static Bounds bounds(std::span<const Item> items) {
        Bounds b;
        for (const auto &i : items) b.include(i.bounds);
        return b;
    }
    static std::size_t split(std::span<Item> items) {
        constexpr unsigned bins = 32;
        Bounds centers;
        for (const auto &i : items) centers.include(i.center);
        unsigned axis = 0, boundary = 0;
        float best = INFINITY;
        for (unsigned a = 0; a < 3; ++a) {
            const auto extent = centers.hi[a] - centers.lo[a];
            if (!(extent > 0.f) || !std::isfinite(extent)) continue;
            std::array<Bounds, bins> bucket, suffix;
            std::array<std::size_t, bins> counts{}, right_count{};
            const auto bin = [&](const Item &i) {
                return std::min(bins - 1, static_cast<unsigned>((i.center[a] - centers.lo[a]) / extent * bins));
            };
            for (const auto &i : items) {
                const auto b = bin(i);
                bucket[b].include(i.bounds);
                ++counts[b];
            }
            Bounds right;
            std::size_t n = 0;
            for (unsigned b = bins; b-- > 0;) {
                if (counts[b]) right.include(bucket[b]);
                suffix[b] = right;
                right_count[b] = n += counts[b];
            }
            Bounds left;
            n = 0;
            for (unsigned b = 0; b + 1 < bins; ++b) {
                if (counts[b]) left.include(bucket[b]);
                n += counts[b];
                if (!n || !right_count[b + 1]) continue;
                const auto cost = left.area() * n + suffix[b + 1].area() * right_count[b + 1];
                if (cost < best) {
                    best = static_cast<float>(cost);
                    axis = a;
                    boundary = b;
                }
            }
        }
        if (std::isfinite(best)) {
            const auto extent = centers.hi[axis] - centers.lo[axis];
            const auto middle = std::partition(items.begin(), items.end(), [&](const Item &i) {
                const auto b =
                    std::min(bins - 1, static_cast<unsigned>((i.center[axis] - centers.lo[axis]) / extent * bins));
                return b <= boundary;
            });
            const auto n = static_cast<std::size_t>(middle - items.begin());
            if (n && n < items.size()) return n;
        }
        return items.size() / 2;
    }
    std::uint32_t build_node(std::span<Item> items, unsigned depth, std::size_t base) {
        const auto index = static_cast<std::uint32_t>(nodes.size());
        nodes.emplace_back();
        std::vector<Range> ranges{{0, items.size(), bounds(items)}};
        while (ranges.size() < 4 && depth < 32) {
            std::size_t chosen = ranges.size();
            float cost = -1.f;
            for (std::size_t i = 0; i < ranges.size(); ++i) {
                const auto &r = ranges[i];
                const auto value = r.bounds.area() * (r.end - r.begin);
                if (r.end - r.begin > 4 && (chosen == ranges.size() || value > cost)) {
                    chosen = i;
                    cost = value;
                }
            }
            if (chosen == ranges.size()) break;
            const auto r = ranges[chosen];
            const auto middle = r.begin + split(items.subspan(r.begin, r.end - r.begin));
            ranges[chosen] = {r.begin, middle, bounds(items.subspan(r.begin, middle - r.begin))};
            ranges.insert(ranges.begin() + chosen + 1, {middle, r.end, bounds(items.subspan(middle, r.end - middle))});
        }
        for (unsigned lane = 0; lane < 4; ++lane) {
            for (unsigned a = 0; a < 3; ++a) {
                nodes[index].lo[a][lane] = INFINITY;
                nodes[index].hi[a][lane] = -INFINITY;
            }
        }
        for (unsigned lane = 0; lane < ranges.size(); ++lane) {
            const auto r = ranges[lane];
            const auto count = r.end - r.begin;
            const auto child = count > 4 && depth < 32
                                   ? build_node(items.subspan(r.begin, count), depth + 1, base + r.begin)
                                   : leaf | static_cast<std::uint32_t>(base + r.begin);
            nodes[index].child[lane] = child;
            nodes[index].count[lane] = static_cast<std::uint32_t>(count);
            for (unsigned a = 0; a < 3; ++a) {
                nodes[index].lo[a][lane] = std::nextafter(r.bounds.lo[a], -INFINITY);
                nodes[index].hi[a][lane] = std::nextafter(r.bounds.hi[a], INFINITY);
            }
        }
        return index;
    }
    explicit Tree(std::vector<Item> items = {}) {
        if (!items.empty()) build_node(items, 0, 0);
        for (const auto &i : items) order.push_back(i.id);
    }
    template <bool simd = true, typename Visit>
    bool traverse(const Vec &origin, const Vec &direction, float tmin, float &limit, Visit &&visit) const {
        if (nodes.empty()) return false;
#ifdef RUNES_CPU_BVH_SSE2
        std::array<float, 3> reciprocal{};
        std::array<bool, 3> finite_reciprocal{};
        if constexpr (simd)
            for (unsigned a = 0; a < 3; ++a)
                if (direction[a] != 0.f) {
                    reciprocal[a] = 1.f / direction[a];
                    finite_reciprocal[a] = std::isfinite(reciprocal[a]);
                }
#endif
        struct Entry {
            std::uint32_t node;
            std::uint32_t count;
            float near;
        };
        // At most three siblings per level; construction is capped at 32 levels.
        std::array<Entry, 132> stack;
        std::size_t size = 1;
        stack[0] = {0, 0, tmin};
        while (size) {
            const auto entry = stack[--size];
            if (entry.near > limit) continue;
            if (entry.node & leaf) {
                if (visit(entry.node & ~leaf, entry.count)) return true;
                continue;
            }
            const auto &node = nodes[entry.node];
            std::array<float, 4> near{};
            unsigned hits = 0;
#ifdef RUNES_CPU_BVH_SSE2
            if constexpr (simd) {
                auto lo = _mm_set1_ps(tmin), hi = _mm_set1_ps(limit);
                auto valid = _mm_castsi128_ps(_mm_set1_epi32(-1));
                for (unsigned a = 0; a < 3; ++a) {
                    const auto minimum = _mm_loadu_ps(node.lo[a].data()), maximum = _mm_loadu_ps(node.hi[a].data());
                    const auto o = _mm_set1_ps(origin[a]);
                    if (direction[a] == 0.f)
                        valid = _mm_and_ps(valid, _mm_and_ps(_mm_cmple_ps(minimum, o), _mm_cmple_ps(o, maximum)));
                    else {
                        const auto inv = _mm_set1_ps(reciprocal[a]), d = _mm_set1_ps(direction[a]);
                        const auto x = finite_reciprocal[a] ? _mm_mul_ps(_mm_sub_ps(minimum, o), inv)
                                                            : _mm_div_ps(_mm_sub_ps(minimum, o), d);
                        const auto y = finite_reciprocal[a] ? _mm_mul_ps(_mm_sub_ps(maximum, o), inv)
                                                            : _mm_div_ps(_mm_sub_ps(maximum, o), d);
                        lo = _mm_max_ps(lo, _mm_min_ps(x, y));
                        hi = _mm_min_ps(hi, _mm_max_ps(x, y));
                    }
                }
                hits = static_cast<unsigned>(_mm_movemask_ps(_mm_and_ps(valid, _mm_cmple_ps(lo, hi))));
                _mm_storeu_ps(near.data(), lo);
            } else
#endif
            {
                for (unsigned lane = 0; lane < 4; ++lane) {
                    float lo = tmin, hi = limit;
                    bool valid = true;
                    for (unsigned a = 0; a < 3; ++a) {
                        if (direction[a] == 0.f)
                            valid &= origin[a] >= node.lo[a][lane] && origin[a] <= node.hi[a][lane];
                        else {
                            const auto x = (node.lo[a][lane] - origin[a]) / direction[a],
                                       y = (node.hi[a][lane] - origin[a]) / direction[a];
                            lo = std::max(lo, std::min(x, y));
                            hi = std::min(hi, std::max(x, y));
                        }
                    }
                    near[lane] = lo;
                    if (valid && lo <= hi) hits |= 1u << lane;
                }
            }
            std::array<unsigned, 4> lanes{};
            unsigned count = 0;
            for (unsigned lane = 0; lane < 4; ++lane)
                if ((hits & (1u << lane)) && node.count[lane]) lanes[count++] = lane;
            std::sort(lanes.begin(), lanes.begin() + count, [&](unsigned a, unsigned b) { return near[a] > near[b]; });
            for (unsigned i = 0; i < count; ++i) {
                const auto lane = lanes[i], child = node.child[lane];
                stack[size++] = {child, node.count[lane], near[lane]};
            }
        }
        return false;
    }
};
} // namespace runes::cpu::internal::bvh
