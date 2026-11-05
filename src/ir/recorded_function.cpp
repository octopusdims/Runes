#include <runes/ir/recorded_function.hpp>
#include <runes/ir/aggregate.hpp>
#include <runes/ir/collective.hpp>
#include "validation_detail.hpp"
#include "validation_stages.hpp"
#include "integer_folding.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <functional>
#include <sstream>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "recorded_sites.hpp"

namespace runes::ir {
using recording::Failure;
using recording::fail;
using recording::RecordedSites;
std::expected<PreparedEntry, Error> describe_entry(const std::shared_ptr<const RecordedFunction> &function) {
    if (!function || function->callable)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "expected a recorded entry"});
    PreparedEntry result;
    const auto begin = std::chrono::steady_clock::now();
    if (auto valid = validate_recorded(*function); !valid) return std::unexpected(valid.error());
    if (auto valid = validation::validate_uniformity(*function); !valid) return std::unexpected(valid.error());
    result.diagnostics.record_validation_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    auto signature = std::make_shared<Function>();
    signature->name = function->body->name;
    signature->entry = function->body->entry;
    signature->dimensions = function->body->dimensions;
    signature->parameters = function->body->parameters;
    result.captures = function->captures;
    std::unordered_set<const RecordedFunction *> seen;
    std::function<void(const RecordedFunction &)> visit = [&](const RecordedFunction &source) {
        if (!seen.insert(&source).second) return;
        const auto m = measure(*source.body);
        auto &r = result.diagnostics.recorded;
        r.functions += m.functions;
        r.nodes += m.nodes;
        r.locals += m.locals;
        r.blocks += m.blocks;
        r.statements += m.statements;
        r.parameters += m.parameters;
        r.private_allocations += m.private_allocations;
        r.private_bytes += m.private_bytes;
        r.shared_allocations += m.shared_allocations;
        r.shared_bytes += m.shared_bytes;
        for (const auto &capture : source.captures) {
            auto existing = std::find_if(result.captures.begin(), result.captures.end(), [&](const auto &other) {
                return other.resource == capture.resource && other.descriptor.kind == capture.descriptor.kind &&
                       other.descriptor.element_type == capture.descriptor.element_type;
            });
            if (existing != result.captures.end()) {
                if (existing->device_id != capture.device_id)
                    fail("captured resource has inconsistent device identity");
                if (existing->descriptor.access != capture.descriptor.access) {
                    existing->descriptor.access = ResourceAccess::read_write;
                    signature->parameters[existing->parameter_index].access = ResourceAccess::read_write;
                }
            } else {
                auto entry = capture;
                entry.parameter_index = static_cast<std::uint32_t>(signature->parameters.size());
                entry.descriptor.name = "capture" + std::to_string(result.captures.size());
                signature->parameters.push_back(entry.descriptor);
                result.captures.push_back(std::move(entry));
            }
        }
        // Visit calls in structured execution order, matching ordinary expansion.
        const RecordedSites sites{source};
        std::function<void(BlockId)> block = [&](BlockId id) {
            const auto &statements = source.body->block(id).statements;
            for (std::size_t i = 0; i < statements.size(); ++i) {
                const auto &statement = statements[i];
                const auto site = sites.at(id, i);
                if (site.returned) break;
                if (site.call) visit(*site.call->callee);
                if (statement.body != invalid_block) block(statement.body);
                if (statement.else_body != invalid_block) block(statement.else_body);
            }
        };
        block(source.body->entry_block);
    };
    try {
        visit(*function);
        result.function = std::move(signature);
        return result;
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    }
}

std::string dump_recorded(const RecordedFunction &function) {
    std::ostringstream out;
    std::unordered_set<const RecordedFunction *> seen;
    std::function<void(const RecordedFunction &)> visit = [&](const RecordedFunction &f) {
        if (!seen.insert(&f).second) {
            return;
        }
        out << (f.callable ? "callable " : "entry ") << (f.body ? f.body->name : "<empty>") << '\n';
        if (f.body) {
            out << dump(*f.body);
        }
        for (const auto &c : f.calls) {
            out << "  call ^bb" << c.block << ':' << c.statement << " -> "
                << (c.callee && c.callee->body ? c.callee->body->name : "<empty>") << '\n';
        }
        for (const auto &r : f.returns) {
            out << "  return ^bb" << r.block << ':' << r.statement;
            for (auto value : r.values) {
                out << " %" << value;
            }
            out << '\n';
        }
        for (const auto &candidate : f.dispatch_cases)
            out << "  dispatch ^bb" << candidate.block << ':' << candidate.statement << " selector %"
                << candidate.selector << " case " << candidate.tag << " default retained\n";
        for (const auto &c : f.calls) {
            if (c.callee) {
                visit(*c.callee);
            }
        }
    };
    visit(function);
    return out.str();
}
} // namespace runes::ir
