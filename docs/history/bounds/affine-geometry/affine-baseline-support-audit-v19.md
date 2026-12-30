> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_BASELINE_SUPPORT_INDEPENDENT_AUDIT_V19_2026_09_27.md)

# Independent audit of the affine baseline support gate

September 27, 2026. This reviews the v19 support module and its original-source
wrapper. All numerical examples are unrelated generic expressions. Actual
source tests compile and replay symbols with every reachable numerical
optical/rotor/observation entrypoint patched to raise. No original record or
physical point is instantiated. Frozen v1-v18 files are unchanged.

No defect was found in the reviewed theorem or implementation.

## Algebra and complete-corner contract

Positive distance permits max(d*a,d*b)=d*max(a,b), preserving both signed
dual weights and signed features. Beam, plate and unit-distance feature
outputs are checked structurally for independence from all four affine
inputs. The generic compiler therefore proves affinity for its actual
constructed support expression; it does not infer the required factorization
for arbitrary caller-defined features. Nonpositive distance is unresolved
in the certifier. The authenticated optical feature compiler supplies the
specific xi=sin(wedge)*unit_rotor premise.

One fixed row mapping, dual vector, pair of gain arrays and input box is
used for every corner. Max-branch choices are reconstructed from a fresh
enclosure of the complete source on that box. Uncertain signs retain max;
negative duals reverse the weighted-feature sign as required. Symbolic
branch proposals alone are explicitly unverified. Zero products and equal
gain endpoints need no division.

The sixteen corners are complete for each accepted grouped or collected
form, including singleton duplicates. The certifier takes the maximum of
their upper endpoints, then the minimum across independently completed
forms. Insufficient budgets cannot return a partial bound. The original
domain prefix survives sign selection, cancellation and collection. Generic
tests include uncertain and sign-definite branches, a negative distance
coefficient, an adverse corner, zero products and a canceled invalid domain.
One initial audit assertion expected a completed grouped form to exclude;
it was corrected to require its valid bound. Completion does not imply
sharpness. No implementation or theorem change was needed.

## Noise and replay

The two separate axis balls have support
sqrt(N)*eta_x*||lambda_x||+sqrt(N)*eta_y*||lambda_y||.
The source's original N is retained. The exact strict radical comparison
checks signs before squaring and retains equality. The independent test has
both nonzero axis budgets and an exact boundary3+4=7; increasing the gap
excludes, while equality and a negative gap remain unresolved.

Fresh generic replay binds values, source, entire input box, ordered row
IDs/output names, gains, weights, sample count, axis allowances, arithmetic
caps, branch choices and complete corner certificates. Typed hashing rejects
Boolean/integer aliases even when ordinary equality accepts them. Proposed
objectives and status claims do not substitute for a whole-box proof.

## Actual source and physical scope

The actual compiler authenticates the frozen flat-terminal carrier and
retains its entire original and translated domain prefix. It appends the
analytic baseline coefficients and direct unit-distance rotor features.
Free unit-circle identities check the initial phase and exact clock
recurrence; no rotor values are computed. All eighteen inputs, tightened
candidate bounds, native glass endpoints, source fingerprint, physical
order and caller-selected original output indices remain bound.

The numerical source wrapper is reviewed statically and never called. Its
replay, complete input containment and exact target mapping precede the
same-row direct output gate. The gate checks every wedge box inside fifteen
degrees and charges the same original-N axis RMS allowance used by the
support test. It therefore authorizes the fixed direct lower gains
(59/200,6/25,8337/88000) and upper gains(11/2,11/2,6). These are staircase
gains, not arbitrary original-path derivative bounds. Inherited order-hull
qualification is not silently accepted. Candidate restrictions remain
obligations; no flattened reference is claimed to be a feasible candidate.

The independent source controls use a distinct sparse three-sample graph,
check structural q-only dependencies and all source/clock/output bindings,
and reject an in-flight graph mutation. Neither symbolic source association
nor a generic exclusion establishes physical existence, a useful optical
enclosure or full18 reconstruction. That numerical optical path remains
unexecuted.
