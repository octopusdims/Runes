#pragma once

#include <runes/core/dispatch_size.hpp>
#include <runes/error.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>

namespace runes {
struct TraceEvent {
    DispatchSize id;
    SourceLocation location;
    std::string operation;
    std::uint32_t target;
    std::string index, value;
};

// The interpreter and its pipelines retain the sink across asynchronous
// submissions. Read or clear it after waiting for the desired dispatch.
class DebugTrace {
    const DispatchSize _id;
    const std::size_t _limit;
    mutable std::mutex _mutex;
    std::vector<TraceEvent> _events;
    std::size_t _dropped{};

  public:
    explicit DebugTrace(DispatchSize id, std::size_t limit = 4096) : _id{id}, _limit{limit} {}
    [[nodiscard]] DispatchSize id() const noexcept { return _id; }
    void record(TraceEvent event) {
        std::scoped_lock lock{_mutex};
        if (_events.size() < _limit) _events.push_back(std::move(event));
        else ++_dropped;
    }
    void clear() {
        std::scoped_lock lock{_mutex};
        _events.clear();
        _dropped = 0;
    }
    [[nodiscard]] std::vector<TraceEvent> events() const {
        std::scoped_lock lock{_mutex};
        return _events;
    }
    [[nodiscard]] std::string format() const {
        std::scoped_lock lock{_mutex};
        std::ostringstream text;
        for (const auto &e : _events) {
            text << '(' << e.id.x << ',' << e.id.y << ',' << e.id.z << ") "
                 << (e.location.file.empty() ? "<generated>" : e.location.file) << ':' << e.location.line
                 << ':' << e.location.column << ' ' << e.operation << ' ' << e.target;
            if (!e.index.empty()) text << '[' << e.index << ']';
            text << " = " << e.value << '\n';
        }
        if (_dropped) text << "Trace dropped " << _dropped << " events\n";
        return text.str();
    }
};

struct DebugOptions {
    bool ast{}, ir_before{}, ir_after{}, msl{}, spirv{}, timings{}, regions{};
    std::optional<DispatchSize> trace_id;
    std::size_t trace_limit{4096};
    std::uint32_t print_capacity{};
    [[nodiscard]] std::shared_ptr<DebugTrace> make_trace() const {
        return trace_id ? std::make_shared<DebugTrace>(*trace_id, trace_limit) : nullptr;
    }
};
} // namespace runes
