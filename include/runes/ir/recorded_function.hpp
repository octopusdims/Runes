#pragma once

#include <memory>
#include <vector>
#include <runes/ir.hpp>
#include <runes/ir/pipeline.hpp>

namespace runes::detail {
struct ResourceState;
}

namespace runes::ir {

struct CapturedResource {
    std::shared_ptr<runes::detail::ResourceState> resource;
    Parameter descriptor;
    std::uint64_t device_id{0};
    std::uint32_t parameter_index{0};
};

enum class PassingMode : std::uint8_t { value, reference, resource };

// Frontend provenance only; ordinary backend IR and its cache identity do not
// depend on this metadata. AD rejects derivative sources, including callees.
enum class DerivativeOrigin : std::uint8_t { none, jvp, vjp, grad };

struct FormalParameter {
    PassingMode mode{PassingMode::value};
    Type type;
    NodeId node{invalid_node};
    std::uint32_t resource_parameter{0};
};

struct CallArgument {
    PassingMode mode{PassingMode::value};
    NodeId node{invalid_node};
    std::uint32_t resource_parameter{0};
};

struct RecordedFunction;

// The body contains an invalid expression statement at each call/return anchor.
// Only this typed source graph may contain anchors; finalization removes all of
// them before exposing the ordinary Function to a backend.
struct CallSite {
    BlockId block{invalid_block};
    std::size_t statement{0};
    std::shared_ptr<const RecordedFunction> callee;
    std::vector<CallArgument> arguments;
    std::vector<NodeId> results;
    SourceLocation location;
};

struct ReturnSite {
    BlockId block{invalid_block};
    std::size_t statement{0};
    std::vector<NodeId> values;
    SourceLocation location;
};

// Finite candidate identity survives recording independently of numeric table
// facts. The ordinary if/default shape remains available to all frontends;
// finalization consumes this descriptor before expanding a candidate's calls.
struct DispatchCaseSite {
    BlockId block{invalid_block};
    std::size_t statement{};
    NodeId selector{invalid_node};
    std::uint32_t tag{};
};

struct RecordedFunction {
    std::shared_ptr<const Function> body;
    bool callable{false};
    std::vector<FormalParameter> formals;
    // Empty is void. Source signatures retain aggregate types; shared lowering
    // expands each aggregate into primitive return leaves before inlining.
    std::vector<Type> return_types;
    std::vector<CallSite> calls;
    std::vector<ReturnSite> returns;
    std::vector<CapturedResource> captures;
    DerivativeOrigin derivative_origin{DerivativeOrigin::none};
    std::vector<DispatchCaseSite> dispatch_cases;
};

struct PreparedEntry {
    std::shared_ptr<const Function> function;
    std::vector<CapturedResource> captures;
    PreparationDiagnostics diagnostics;
};

struct EntryPreparationOptions {
    bool specialize_calls{false};
    // Compilation can retain the original expanded signature even when a
    // constant branch removes a transitive capture's only call site.
    std::span<const CapturedResource> capture_layout{};
    std::span<const ImmutableBufferFacts> immutable_buffers{};
};

[[nodiscard]] std::expected<void, Error> validate_recorded(const RecordedFunction &function);
// Validates the recorded graph and collects its stable transitive resource
// layout without expanding calls. The returned Function is a signature only;
// use finalize_entry before passing executable IR to a backend.
[[nodiscard]] std::expected<PreparedEntry, Error>
describe_entry(const std::shared_ptr<const RecordedFunction> &function);
[[nodiscard]] std::expected<PreparedEntry, Error>
finalize_entry(const std::shared_ptr<const RecordedFunction> &function, EntryPreparationOptions options = {});
[[nodiscard]] std::string dump_recorded(const RecordedFunction &function);

} // namespace runes::ir
