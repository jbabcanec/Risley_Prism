> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/dreal/README.md)

# Native trigonometric exterior compiler

`native_smt.py` emits the independent-axis optical model directly in native
hertz and degrees on the ideal `k/20` clock. All eighteen physical parameters
retain the original prior. The candidate is used only to define a strict
native exterior at exact tolerance `1/1000`; no candidate neighborhood is
supplied as a prior. A chosen observation subset supplies necessary full-record
constraints. UNSAT may exclude that exterior; delta-SAT is not a compatible
physical endpoint and must not be promoted to a global result.

The unit-direction trace uses flat-entry `B=sqrt(n^2-x^2)`, effective exit
normal components from the rotating wedge, exit root `E=sqrt(1-A^2)`, and
exact tilted-face intersection/next-flat propagation. Every square root has
an explicit positive-radicand and positive-root assertion. Every outgoing
vertical direction is positive; the base encoding retains both nonzero signs
of intersection denominators. The model imposes no extra sequential-travel
condition. V4 uses the established original-prior theorem to derive a positive
intersection bound, rather than assuming that sign.

One shared `pi_aux` lies in a rigorous rational enclosure from the existing
Machin/Taylor `pi_bounds`. `degree_aux` has explicit enclosing bounds and the
exact relation `180*degree_aux=pi_aux`, avoiding rounded constant folding of
`1/180`. Choosing true pi extends every original mathematical competitor.
The resulting pi uncertainty is an outer relaxation, not an exact definition
of pi.

The pinned dReal 4.21.06.2 parser has two material encoding behaviors:

- Large integer tokens are restricted; finite exact decimal literals are
  instead passed through `StringToInterval`. All prior, observation, eta,
  candidate threshold, pi-bound and sample-time constants are serialized as
  exact finite decimals. Nondyadic decimal uncertainty remains an enclosing
  backend constant rather than a silently chosen nearest binary64 value.
- Nullary `define-fun` and `let` introduce equality variables. V2 uses unary
  dummy-argument functions to force substitution. V3 uses nullary definitions
  deliberately, exposing exact equality auxiliaries to test backend scaling.
  These auxiliaries are determined by the optical equations; under a
  delta-weakening they can be approximate, another reason delta-SAT is not a
  mathematical witness.

The original `native_n1_lower.smt2` is a superseded initial encoding with
large rational tokens. Use the explicitly versioned V2/V3 files instead.

`validate_native.py` evaluates the emitted expression DAG at the saved blind
candidate and compares all 400 outputs with independent `decision_clock`
intervals. Every output is inside its interval; maximum difference from the
interval midpoint is `8.53e-14`. Six exact-decimal roundtrips and eight invalid
input controls pass. This is numerical/source validation, not a proof of
global uniqueness. The saved fit is independently proved compatible with the
full record at its declared allowance.

The fixed-candidate SMT files explicitly constrain all eighteen parameters
and remove the exterior. They are compatibility/parser controls only. Their
existence cannot establish global recovery. The free-parameter union queries
use either twelve spread samples or all 200; the six-sample query selects
only the lower `N1` exterior side.

Current files include:

- `native_n1_lower_v2.smt2`: six samples, unary functions, free physical prior.
- `native_union_12_v2.smt2` and `native_union_200_v2.smt2`: union of all 36
  native exterior sides, unary functions.
- `native_union_12_v3.smt2`: same twelve-sample union with equality auxiliaries.
- `native_candidate_1_v2.smt2`, `native_candidate_1_v3.smt2`,
  `native_candidate_6_v2.smt2`, `native_candidate_6_v3.smt2`, and
  `native_candidate_200_v2.smt2`: fixed blind-candidate controls.

Each query has adjacent metadata with its exact input binding, source hashes,
query hash, physical scope and interpretation. Backend executions and their
hard resource limits are recorded by the parent experiment runner. No global
accuracy or impossibility claim follows from compilation, a timeout or the
numerical parity checks here.

V4 (`--encoding equality --margin-bounds`) additionally bounds every expression
node. Exact rational elementary interval operations are rounded outward onto
a 64-bit dyadic grid. The imported original-prior optical margin constants
bound the unit directions, flat-entry roots, intersection factors and slopes.
The actual output bands give second/third exit-root lower bounds; the compiler
converts the established homogeneous root to its unit-direction root by
dividing the lower bound by `211/200`. Tilted-exit and next-flat position caps
follow from the same glass-slope and transfer-gain bounds. These are necessary
consequences for original physical systems, not fitted neighborhoods.

`native_union_12_v4.smt2` bounds all 2,644 nodes finitely. The one- and six-sample
V4 candidate controls bound 268 and 1,348 nodes. An independent 100-decimal-digit
evaluation of the emitted DAG at the saved blind candidate places every node
inside its bound (`node_bound_checks.json`). That point replay is a numerical
diagnostic; the enclosure justification is the exact interval rules and the
original-prior theorems in `OPTICAL_MARGIN_SHARPENING_2026_09_27.md`,
`OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md` and
`OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md` under `paper/`. Those existing
scientific sources were read, not edited.

Final compiler SHA256:
`a15bda3919d094d7fd2946f4f10fae371a686f7fb5053514304112165ec26cda`.
The independent physics/bounds review covered the same formulas before the
final newline-serialization correction. `v4_metadata_revision.json` records
regeneration of all three V4 query texts and repeats the candidate node checks.
Their original SMT files remain byte-for-byte unchanged. V4 metadata binds
the actual file hash as `query_sha256` and separately records the canonical
LF-text hash as `canonical_smt2_sha256`. Older V2/V3 metadata is preserved;
its query hash described canonical LF text even when Windows serialized CRLF.
The backend runner separately hashes actual file bytes. Future compiler writes
explicitly use LF to avoid that mismatch.
