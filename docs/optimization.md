# Shared IR preparation

`ir::prepare_function` validates ordinary structured IR, applies shared passes,
and validates the result before any backend lowers it. `optimize_ir = false`
retains the generic program and is the reference mode for parity tests.
This preparation runs for the interpreter, CPU, Vulkan, and Metal backends.
Debug builds also validate the result of aggregate lowering and each pass.
Validation errors name the stage and iteration and store the IR dump in
`Error::generated_source`.

A cheap constant/control-flow and dead-value pass first removes unreachable
work before dataflow analysis. The following passes then repeat until neither
reports a change, with a limit of four iterations:

1. Statement-time value propagation, immutable-table analysis, pure-expression
   CSE, read reuse, bounded specialization, and private-storage simplification.
2. Exact constant folding, constant control-flow pruning, dead-value removal,
   and compaction of nodes, blocks and unused private allocations.

When the module has [retained functions](architecture.md#retained-compute-functions),
the optimizer applies cleanup to each function. The optional private store
elimination pass keeps stores live across calls, and regional expression reuse
starts a fresh region at each call. Structured dataflow reuses dominating
runtime expressions and reads within each function, invalidates writebacks
and clears cached reads across calls with writable resources. The diagnostic
`device-calls-runtime-only-transfer` signals that literal propagation and loop
cloning are disabled in this mode. Compare against `CallPolicy::Inline` to
measure the impact on compilation and execution.

Preparation's expression keys contain all 16 semantic words. With MSVC STL,
their transient hash-table index uses a fixed-size XXH64 calculation over
explicitly packed little-endian words; other standard libraries retain their
existing hasher. Complete key equality still resolves collisions. This index
does not replace IR hashes, serialization or native-cache identities. Scoped
expression/read maps retain their parent lookup and whole-map invalidation
rules; they have no per-key deletion interface or unused deletion markers.

SPIR-V generation keeps its ordered typed-constant interner as the authority
for declaration IDs and order. A separate reverse index looks up the two
operand IDs, filters by exact type, and restores the original typed-key order.
Comparisons and ordered min/max therefore inspect at most two candidates,
without changing literal eligibility, signed-zero/NaN handling or emitted
operations. These are compiler implementation costs, not new rendering or
floating-point transformations.

MSL and SPIR-V share a single texture-usage scan per shader. Parameter-indexed
sample and direct-read flags drive resource declarations and reject conflicting
access modes. Unused nodes still contribute to access validation; size-only and
unused textures retain their existing declarations.

Before call expansion, recorded arguments and immutable integer columns also
propagate through integer arithmetic, masks, casts, and vector components.
This transfer can reject a dispatch candidate or a conditional call without
cloning its body. It shares the exact integer operation rules with the constant
pass and is bounded to 64 alternatives per lane and 256 operand pairs. A
possible division error or an exceeded bound supplies no fact. Floating
conversions remain unknown in this integer transfer. Original read snapshots
and their bounds checks stay at their evaluation points. Argument facts only
select reachable branches; call expansion does not substitute inferred literals
for runtime arguments. Their floating consumers remain visible to the shared
exposure analysis.

Finite dispatch also preserves typed candidate descriptors in the recorded
graph. An explicit `DispatchCandidates` registry determines which implementation
bodies belong to the program, independently of numeric facts or instance count.
Finalization validates each selector/tag/body/default relationship and indexes
these sites directly before call expansion. A singleton keeps its default test
unless the actual selector facts prove it matched. No callback is deferred beyond
the recording scope, and no general recording-time CSE is introduced.

Immutable storage is sealed even when it has no compiler contents. Runtime keeps
only bounded optional content mirrors and never supplies partial tables to this
pass. `ImmutableBufferPolicy::opaque` opts out at creation, including CPU native
object specialization. Numeric fact and code-growth budgets are unchanged.

Values saved in an immutable DSL `Value<T>` remain snapshots. A `Var<T>` store
invalidates facts about its current value. Branch merges preserve a replacement
only when both arms establish the same value, and independently join their
path-refined facts even when the replacement is identical. Loop backedges join
the entry and body facts to a bounded fixed point. Stable constants and finite domains survive;
changing recurrences widen to unknown after sixteen iterations, followed by up
to sixteen iterations to propagate that widening. Ordinary rewriting remains
conservative around intermediate exits and nested recurrences.

Floating-exposure inspection separately tracks normal completion, continue,
break and return. Normal completion and continue join the nearest loop's latch;
break joins its exit state, and return has no continuation. Only surviving
branch arms contribute facts after a conditional. Loop header facts cover all
body entries and remain distinct from facts after the loop. Written locals keep
their complete definition closure when origins have not converged.

Integer comparison edges narrow an existing finite set only for the reaching
version consumed by the predicate. Snapshot aliases retain that version across
loop joins. A later assignment to either comparison operand prevents using the
stale predicate to narrow its new value. This lets bounded counters converge
without reinterpreting a large body until the widening threshold. The statement,
origin, iteration and code-growth limits remain unchanged. Private-slot facts
are invalidated at loop boundaries; native tile fallback keeps conservative
handling. No loop-summary cache or provenance hash table is required.

Atomic, ray-query, and subgroup-reduction results are identified by their
anchored expression node. Uses retain that node identity; only the anchor's
operands are rewritten. This preserves execution count and ordering, including
unused effects.

## Immutable resources

Runtime supplies `ImmutableBufferFacts` only for resources whose storage cannot
be changed. The representation contains semantic 32-bit lanes with no vector ABI
padding, and IR does not read device resources itself.

Analysis propagates constants, finite floating ranges, and bounded integer
alternatives through vector construction/extraction and immutable snapshots.
Integer alternatives are capped at 64 values per lane and 256 operand pairs.
Integer masks, comparisons, and arithmetic can therefore reject impossible
dispatch tags and instruction classes. Indirect immutable table reads use the
possible indices. Bounded `for` induction values are tracked when the unsigned
increment cannot wrap.

A path comparison against a table column refines other columns read with the
same index. Independently computed indices are not assumed to refer to the same
row. Read snapshots recorded before the comparison participate in this
refinement.

Folding a table value preserves its original bounds-checking read. Repeated
dominated immutable reads with the same address may share their first snapshot.
Ordinary read-only buffer reads may also share a snapshot within a conservative
memory epoch; writes, atomics, traces, synchronization, loop boundaries, and
branch merges end that epoch. No contents are downloaded to establish ordinary
read reuse.

## Floating point and guarded value classes

The shared pass does not enable fast math, reassociate arithmetic, or replace
an arbitrary transcendental with a host-library evaluation. Constant arithmetic
is folded only when its finite FP32 result is exact. Interval proofs preserve
the distinction between finite values, infinities, and possible NaNs.

Subnormal literals and immutable lanes do not establish portable arithmetic or
comparison facts. An interval with a subnormal endpoint is also unknown, since
a device may flush that intermediate to zero before the next operation. The
original recorded literal is retained; this policy does not rewrite explicit
source constants.

Before exposing immutable facts as shader literals, a read-only transfer checks
floating consumption chains. A range that can reach a nonzero subnormal, or a
fully known operation without a portable exact result, retains its upstream
runtime expressions. Dependency versions follow the local assignments that
reach each read, so a later store does not become an input to an earlier
snapshot. Branches join the two reaching sources; unresolved loop and private
storage dependencies retain the conservative assignment closure. The transfer
applies the same branch constraints as rewriting, including correlated table rows. Thus an
immutable normal minimum followed by `* .5f` stays a runtime computation: merely retaining
the multiply while literalizing its input would still let the native compiler
fold through the underflow. Independent safe normal-valued uses can still fold.
The transfer also follows static private slots and their branch merges; a
retained private read protects every contributing write. Expanded call results
and reference arguments use the same local-assignment rules. Loop analysis
reuses the bounded backedge fixed point and retains changing floating origins
when widening loses their range. Inspection and rewriting use the same bounded
integer induction domain. Unknown floating casts and bitcasts retain their
integer sources because later propagation or unrolling could otherwise expose
an unsafe constant computation. A bounded inspection work budget falls back
to retaining runtime expressions. Later passes in that same preparation inherit
the conservative policy and skip repeating the exhausted inspection. The policy
applies to all current nodes, including newly scalarized locals; it does not
reuse an earlier node-ID bitmap. Diagnostics distinguish actual exhaustion from
inherited retention. When every runtime expression is retained, rewriting skips numerical
propagation, fixed points and unrolling while preserving expression/read reuse,
memory epochs and static private-storage scalar replacement. Identical
dominating runtime snapshots can still be reused along a protected chain: that reuse never substitutes a newly
inferred literal, and ordinary reads still obey the memory-epoch rules above.
This check is part of the structured pass
timing and covers the fact paths visible to shared preparation; shared or
ordinary buffer storage remains an opaque memory boundary.

These are conservative restrictions on shared constant exposure, not a promise
of full IEEE arithmetic on every device. A GPU without a supported denormal
execution mode can choose different handling for dynamic arithmetic; the shared
pass cannot impose a hardware mode that the device does not support. Backend
strict comparison lowering supplies its own explicit comparison contract, and
runtime parity tests cover both exceptional and subnormal inputs separately.

For example, `exp(x)` becomes one when the complete input expression is proven
to produce positive or negative zero. A zero multiplied by a potentially
infinite value is insufficient proof. The input's zero sign is irrelevant to
this particular replacement; it is not generalized into a multiplication rule.

For a mixed immutable table, the compiler may derive a value-based guard whose
accepted rows all satisfy the same proof. The generic expression remains in
the other arm and is evaluated conditionally. Guards test observed values
rather than enumerate row IDs. A rectangular equality/range guard is accepted
only when it admits no unproven row. Pure single-use dependencies may move into
that arm after use counts are recomputed on the rewritten graph.

## Storage and growth limits

Small static loops of at most eight iterations can be expanded when doing so
exposes private accesses or immutable reads. Nested loops, nonlocal loop exits,
synchronization, atomics, ray queries, and subgroup reductions retain their
generic loop. Proven zero-trip loops can be removed without inspecting their
unexecuted bodies. Nonzero expansion retains floating-exposure protection on
cloned locals and is refused when it would literalize a protected induction
variable. Private allocations whose accesses all have constant valid
indices can become scalar locals. Fully forwarded storage can disappear.
Dynamic or invalid indices and native tile output storage remain explicit.

Integer and Boolean private arrays whose initial value and every structurally
reachable write are literal zero supply a uniform zero fact even at a dynamic
index. A nonzero or unknown write rejects the whole allocation; native tile
outputs are excluded. The original access remains anchored, including its
index evaluation and any bounds failure. Floating exposure inspection follows
these facts and their index expressions even when there are no immutable
buffers. Arrays with no reachable reads do not initiate that inspection.

When only selected components of an immutable vector snapshot are demanded,
pure componentwise operations can be projected into scalar expressions.
Expression order is preserved. Resource snapshots remain at their original
evaluation point, including a read used only by a discarded component. Each
projection is capped at 32 added nodes and shares the entry growth budget.

Default limits are 64 KiB of immutable facts, four specialization bodies per
region, 32,768 added nodes, 32,768 added statements, and 50 percent entry growth.
The current zero-exponent proof emits at most one body plus the generic arm in
each eligible region. Setting `max_specializations_per_region` to zero disables
that proof; independent regions do not consume one another's per-region limit.

The relative and absolute growth limits are applied once to the original entry,
and transformations share the remaining budget across iterations. Specialization
also shares a 1,048,576-unit analysis ledger across the entry's iterations. It
charges candidate visits, value evaluation and row/guard proof work before
committing a transformation. Exhaustion retains the complete generic operation
and stops further specialization attempts. Proof traversal deeper than 256
nodes rejects that region. A known table row scans only the intersection of its
fixed indices, retaining the original read and its bounds behavior. These limits
bound analysis and emitted code; they do not limit immutable resource sizes.

Environment snapshots hold handles to immutable, paged value facts instead of
copying every lane payload. Pages live for one structured pass, trading retained
fact storage for smaller branch and loop snapshots. Integer domains also live in
stable pass-owned storage. Copying an abstract lane does not acquire shared
ownership, and no domain reference survives the pass. The pass is neither
copied nor moved and captures its optimization policy by value.

Floating interval endpoints are stored as FP32 because construction already
rounds them outward to that format. Endpoint arithmetic still promotes to
FP64 before rounding. Overflow, denormal handling, and signed-zero rules are
unchanged; storage compaction does not permit additional algebraic rewrites.

Path refinement follows the definitions reaching each snapshot. A saved value
is re-evaluated only when those definitions can depend on the current table or
numeric constraints. A constraint on an unrelated row or a later assignment
does not change an earlier snapshot. Unknown definitions remain conservative.
Values with no remaining column provenance can borrow their immutable fact
page; literals are evaluated once per pass. These references never escape the
preparation, and each environment change invalidates the transient lookup tags.

Abstract values that need evaluation are filled directly into stable memo
pages. The old tag is invalidated before filling and the new tag is published
only after success. Throwing fills expose neither the old value nor a partial
new value. Recursive evaluation of other IDs can grow the page directory
without moving a borrowed value; re-entering the same ID during a fill is not
allowed. Pure reaching definitions are acyclic. Read access to IR nodes stays
visible to the host optimizer, with the existing checked path for invalid IDs.
No shader operation, floating-point rule or growth limit changes as a result.
The runtime preparation policy version distinguishes the revised analysis in
cache identities.

Materialized numeric facts also record their path-assumption context. Within
that context, a lookup can borrow the already computed fact without re-walking
its reaching definition. A plain local assignment replaces its target entry
and still invalidates transient value and origin memoization. Safe saved
definitions cannot directly reference mutable locals, so unrelated snapshots
retain their facts. Branch constraints and merges, correlated-row trials,
private writes, loop summaries and opaque tile writes invalidate the fact
context too. Clearing loop-header constraints explicitly starts a new context.
Context IDs share the checked non-wrapping epoch allocator; stale or unknown
IDs take the ordinary conservative analysis path. This reuse changes neither
the snapshot's evaluation time nor the memory/effect rules. Two-level immutable
indices, different indices and subsequent index stores are covered by exact
same-backend result and optimized-cost regressions.

Before solving a structured loop, preparation can prove the finite header
domain of an unsigned counter with a single positive constant increment and
an invariant upper-bound guard. The proof includes the failed final test,
checks increment overflow in wider arithmetic and limits the domain to 64
values. Saved bound snapshots retain their original meaning. A mutable bound,
another counter write, an unsupported guard, zero step, wraparound or a larger
domain uses the existing fixed-point path. Continue and break remain explicit
edges, and the ordinary transfer still checks the seeded domain.

This proof changes analysis work, not the number of runtime loop iterations.
It can preserve precision within the work budget without unrolling a body or
substituting runtime floating operands. Integer exit/effect oracles, floating
underflow parity and a non-rendering budget/optimized-cost fixture cover the
contract on each executing backend. The preparation policy distinguishes this
revised budget behavior in cache identities.

The public optimization entry is `runes/ir/passes/pipeline.hpp`. The pipeline
runs `initial-constant-cfg-dce`, then at most four rounds of
`structured-dataflow` followed by `constant-cfg-dce`, and validates the result.
All rounds share the original growth allowance and specialization work budget.
Exhausting floating-exposure inspection retains the conservative runtime policy
for the rest of that preparation. A preparation-local analysis cache invalidates
analyses after a changed pass unless that pass explicitly preserves them.

`OptimizationDiagnostics::optimization_passes` records pass names, iterations,
elapsed time, before/after sizes, elimination/reuse counters, whether IR changed,
budget exhaustion and the pass exit reason. The pipeline reports convergence,
its iteration limit or disabled optimization separately. Runtime also exposes
these values in `PreparationDiagnostics` alongside recording and translation.
`OptimizationStatistics::fallbacks` records aggregated reasons for rejected
proofs and exhausted budgets. `dump_diagnostics` includes both.

## Optional private-store elimination

`OptimizationOptions::eliminate_dead_private_writes` and the corresponding
`CompileOptions` field enable `private-store-dce` after structured dataflow.
It is disabled by default pending qualification on complete rendering workloads.
The pass analyzes mutable locals and statically indexed scalar private storage
backwards. A branch merge retains any location live on either path. Unknown or
out-of-range private indices, incompatible storage views and native Tile outputs
do not receive an alias proof. Loops, synchronization and loop exits conservatively
end overwrite proofs.

A dead write becomes evaluation of its original right-hand side at the same
statement; ordinary cleanup can discard that evaluation only when it is total
and effect-free. This preserves bounds checks and invalid arithmetic. Writes
whose value is an existing atomic, collective or trace anchor are retained.
Analysis shares the preparation work budget and commits no partial edits if
that budget or its traversal depth limit is reached. `private_writes_removed`
counts eliminated assignments and private-array writes.

## Optional region expression reuse

`reuse_region_expressions` enables `region-expression-reuse` after the optional
private-store pass. It is disabled by default pending rendering qualification.
The pass gives pure expressions canonical identities without reassociating
operations or changing their operand order. Repeated statement operands share an
immutable snapshot at their first dominating use. Branch-local computations do
not escape their branch; mutable-local writes and synchronization invalidate
availability, and loops start a fresh region on each iteration.

Memory reads, anchored effects, integer division and float-to-integer conversions
are excluded, including expressions containing them. No potentially failing
computation moves to an earlier statement. New snapshots consume the same node
and statement growth allowance as dataflow specialization, across every fixed
point iteration. Analysis also shares the work budget and applies no edits after
an incomplete proof. `regional_expressions_reused` counts uses served by these
snapshots; `expression_nodes_added` and `expression_statements_added` track their
growth separately from specialization.
