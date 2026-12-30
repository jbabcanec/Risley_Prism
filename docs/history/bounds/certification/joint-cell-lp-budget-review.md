> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/JOINT_CELL_LP_BUDGET_REVIEW_2026_09_27.md)

# Independent review of joint cell LP budgets and source constraints

Date: 2026-09-27. Reviewer: `global_identifiability` agent.

**Verdict: pass for the preserving outer-cell integration.** No correctness
defect was found in the reviewed optional-LP integration of
`risley_lattice/joint_cell_2026_09_27.py`. This review supplements the broader
joint/sign/rotor audit; it concentrates on global budgets, shared variables,
source constraints and stale-source rejection.

The independent control
`experiments/joint_cell_lp_budget_review_2026_09_27.py` passes **14 checks**.
Its source-hashed report is
`experiments/results/constructive_turbo_2026_09_27/joint_cell_lp_budget_review.json`.
All constraints in these executed controls are abstract rational relations.
No optical graph, observation, sampled optical state, forward model or
physical inverse was evaluated.

The preservation argument follows directly through the composition:

1. The base network retains all supplied graph equalities, inequalities and
   constructor extra constraints. A sign child adds only the cuts certified
   for that child. The LP adapter is constructed from that entire current
   network; it does not recover a smaller problem by selecting only rotor or
   hardware equations.
2. Every LP bound is replayed against that actual network's reduced LP.
   Singleton elimination preserves the original index map; the returned box
   still contains every coordinate and all eighteen shared coordinates.
   The reduced LP objective index is mapped back before a bound is used.
3. Both closed sign children cover a zero-crossing amplitude interval.
   Each child's local cuts disappear before sibling hulling. Subsequent
   rotor passes build new cuts on the new box. Closed CID slices cover their
   parent, and every nonexcluded slice enters the final hull. Consequently
   intermediate broadening by a hull cannot accidentally inherit a narrower
   child's proof assumptions.
4. Polynomial visits, rotor calls, cut calls and LP proposals use counters
   shared across all sign branches, rounds and CID children. Limits skip
   further proof attempts; they do not label remaining children infeasible.
   Failed LP proposals still consume their proposal budget and preserve the
   corresponding uncertainty. The round cap is **per CID child**, so total
   round passes are bounded by `cid_children*max_rounds`; it is not a separate
   global-round counter. Per-pass limits are also respected.
5. A source fingerprint binds variable names, physical names, sample/time
   metadata, rational bounds, priors and every supplied polynomial constraint.
   A detected source change before or during contraction discards the
   accumulated old-source result and restores the original input box with
   `source_graph_changed`. No stale contraction or exclusion is claimed.

The controls demonstrate a global LP budget of three calls across four CID
children: two calls in the first child, one in the second, none in the last
two. All four survive and their hull equals the parent. A separate bounded
constraint-visit test retains an exact shared solution on a CID boundary.
Another test puts one equation in the graph and the second in constructor
extra constraints; the actual LP contains both and contracts two shared
unknowns jointly to `1/2`, while leaving the other sixteen ranges intact.
An in-flight source mutation during a proposal restores the original box.
Proposal exceptions consume the global budget without dropping any child.

No nonempty output is called feasible, including a singleton or a hull
unchanged by a bounded pass. A per-pass polynomial limit may leave later
constraints unvisited; the resource-limit result remains unresolved. The
caps are not a hard wall-clock guarantee for arbitrary exact arithmetic or
user-supplied callbacks.

Custom cut maker/checker pairs remain an explicitly trusted proof-extension
boundary: the checker must establish the necessary bound for its exact
inputs. The driver cannot make an unsound checker sound. Native graph
equivalence, correct outward prior/normal bounds, physical branch retention,
full-record compatibility and convergence are separate obligations. This
review proves no full18 recovery capability.
