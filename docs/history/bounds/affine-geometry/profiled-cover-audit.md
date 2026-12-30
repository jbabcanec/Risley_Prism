> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILED_COVER_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent requirements and audit of profiled cell coverage

Date: 2026-09-27. The source and proof review is complete. The independent
control passes 48 checks against the generic driver, including five static
checks of the optical source adapter's call chain. No remaining correctness
defect was found. No optical record, physical point, optical expression
program or contractor is evaluated in this work; numerical optical adapter
entry points are source-reviewed only.

## Existing theorem and remaining implementation obligation

`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md`, section 5, already proves
conditional finite positive-gap exclusion by fair adaptive subdivision.
It explicitly separates the obligation of classifying cells outside the
closed physical domain. `ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md`
already supplies bounded-output regularity and a compactness/gap argument
under its stated global accuracy hypothesis. Neither fourteen-dimensional
profiling nor fair positive-gap completion is new here.

`PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md`, section 5, specializes the
progress mechanism to the selected clipped extension.
`CENTER_PROFILE_ACCURACY_BRIDGE_2026_09_27.md`, section 2, supplies the
constructive arithmetic and exact LP interface, explicitly freezing one
rational coefficient problem while its solver budgets increase. The v5
implementation now supplies that arithmetic/LP path; v6 supplies selected
correlated cofactor gates. The new obligation is an executable coverage
schedule that preserves these hypotheses and its whole retained set.

## Necessary gate and frozen coefficient work

For one fixed row context, native affine box Z and deterministic allowances
eta_i, define the positive-excess profile at the selected extension's q by

```
V(q)=min_(z in Z) max_i (|beta_i(q)+A_i(q)z-y_i|-eta_i)_+.
```

The four affine coordinates remain unknown and are never added to the
nonlinear subdivision dimensions. A sound coefficient box B covering a
whole q-cell gives a verified interval LP lower L and common-hardware upper
U with `L<=V(q)<=U` for all q in the cell. The exclusion gate is STRICT
`L>t`, where t is the declared profile threshold; equality retains the cell.
The same effective row tolerances eta_i+t must be used throughout.

Let D(B) be the exact coefficient diameter in the bounded-hardware row
metric, and let g=U-L be the actual replayed LP gap. A valid finite-work
gate before a nonexcluding split is

```
g <= D(B)+epsilon(stage),      epsilon(stage)>0.
```

The earlier coefficient theorem proves that completed exact optimistic and
robust LPs have g<=D(B). Thus every fixed rational problem can eventually
meet this gate. Requiring g<=epsilon alone can be impossible on a broad
coefficient family, however accurately the LP is solved. A reported solver
status or a small D alone is not a substitute for the actual verified gap.

Once B is accepted, keep its coefficients, source input box, row mapping,
targets, allowances and affine box fixed while retrying the LP. Restarting
the exact backend on this SAME rational problem with increasing budgets is
valid; keeping a simplex dictionary between retries is unnecessary for the
finite-completion argument. Changing precision and hence B at every capped
solve does not inherit that argument without a separate uniform work bound.

Every relevant LP resource limit must eventually admit the fixed problem:
the row limit must reach at least twice the observation row count, the
closed affine sign count can be as large as 16, and the total pivot and
rational-size limits must grow without bound. The total pivot allowance is
shared across optimistic and robust branch solves. There are finitely many
branches and each complete rational solve has finite pivot and retained-bit
requirements. Escalation must also grow from an initial cap of zero; merely
doubling zero does not do so.

## Arithmetic, spatial refinement and fair service

The intended schedule keeps a FIFO queue of active closed leaves. Each
visit performs only bounded optional cofactor work plus one bounded mandatory
fallback step, then excludes with a replayed strict certificate, splits, or
requeues the same pending leaf. A failed support proposal, invalid optional
certificate or cofactor budget limit cannot stand in for the fallback or
discard the leaf. Completeness does not follow from midpoint cofactor
proposal completeness, which is neither supplied nor needed.

For an arithmetic attempt, precision and every relevant arithmetic cap must
advance as depth or retry level increases. The retained-bit cap must admit
at least the precision scale and all accepted endpoints; node and operation
caps must admit the complete finite source DAG. Source-domain failures at
a broad generic interval may prompt subdivision. On a singleton, precision
must still grow independently of depth: a tiny positive denominator can
require more precision even though no further spatial split is possible.
An undefined generic expression at a boundary stays unresolved.

Every split must preserve the exact identity

```
[lo,hi] = [lo,mid] union [mid,hi],
```

with exact rational midpoint and overlapping closed children. No open
boundary, zero-wedge, sign or singleton stratum can be removed for
convenience. Construct BOTH children before replacing the parent. The current
driver limits new service quanta, not total stored nodes or queue size; an
additional bounded-memory implementation would have to retain the parent
when it cannot store both children. Normalized longest-side
bisection, skipping zero-width coordinates, forces mesh diameter to zero
along any infinite branch. It needs no geometry/source subdivision.

FIFO requeue is fair on the finite queue at each moment: new children enter
behind already pending leaves. Thus a stubborn LP or critical boundary cell
does not prevent another leaf from receiving its next bounded step. Fixed
maximum visit, depth, node or retry limits remain explicit unresolved
limitations. They do not prove termination of an unlimited schedule.

## Conditional positive-gap argument

Assume the selected generic DAG is a finite continuous extension on the
compact root box, with reciprocals uniformly separated from zero and
structurally nonnegative interval operands at zero roots. Assume its natural
outward coefficient enclosures converge as input boxes shrink and precision
increases. These are source hypotheses, not consequences of a filename or
of a successful low-precision sample. The v5 optical compiler's guarded
extension was designed for these conditions; an arbitrary generic DAG need
not satisfy them.

Suppose the exact EXTENSION profile obeys `V(q)>=t+gamma` on the entire
queried compact region for some gamma>0. Along a shrinking branch the
coefficient diameter D tends to zero, and epsilon(stage) tends to zero.
The frozen LP retries eventually pass the gap gate, so g tends to zero at
successful fallback stages. Since V(q)<=U=L+g, any such stage with g<gamma
has L>t and excludes. An infinite retained branch is impossible under these
assumptions. Finite branching and fair work then give finite completion
when resource ceilings are removed. This recovers the earlier conditional
theorem with an explicit executable scheduling obligation; it supplies no
useful runtime estimate.

A gap only on the physical subset is not automatically a gap of the clipped
extension on the whole outer box. Wholly nonphysical cells may contain
extension fits and need a separate proved domain-exclusion path. Likewise,
data-mode agreement is assured only at source-compatible points satisfying
its checked amplitude premise. Cofactor acceleration does not remove these
quantifiers. The schedule cannot turn a nonexistent physical candidate
into one by profiling the four affine coordinates.

If a compatible point lies exactly on a shared subdivision boundary or the
threshold, every sound exclusion retains a covering leaf containing it.
Positive-gap completion says nothing about deciding such cells in finite
time. A returned extension upper witness does not establish physical branch,
native-angle or extra source constraints; original-physics acceptance is a
separate gate.

## Completed implementation review

The audited module is `risley_lattice/profiled_cover_2026_09_27.py`.
`_transition` verifies the actual FIFO head and phase before changing the
tree. Arithmetic is freshly replayed on that node's complete input box at
the scheduled precision and resource settings. The resulting row problem is
stored once; every LP retry uses that identical object and its caller-owned
targets, allowances and affine box. The direct exclusion gate consumes a
verified lower bound, never a status string or upper witness. Cofactor
exclusion separately replays the whole-cell correlated certificate.

Verified arithmetic resource refusals retain the same cell and increase its
precision round. Domain refusals split, or increase precision on a singleton.
Caught failures retain the affected mandatory phase, while optional cofactor
failures move to arithmetic. Children inherit the parent's learned precision
round. This avoids repeatedly discovering the same source-size requirement
after every split. Every numerical cap grows from zero where zero is a valid
initial setting; precision and positive bit caps have separately checked
minimum values. The step budget is checked before removing a pending task.

Replay reconstructs all transitions from the actual source/data/settings
context and compares the complete resulting tree, frontier, counters and
scope flags. Checkpoint decoding alone is not proof. During this review the
initial codec did not handle the immutable compiled DAG carried inside a
successful cofactor certificate. The author added an explicit normalized
DAG encoding. An independent successful cofactor checkpoint now round-trips
and replays; the omission is resolved.

The unchanged LP backend verifies mathematical primal/dual witnesses, not
their historical pivot accounting. Accordingly the cover proof does not
assert that a certificate proves the reported past resource use. Ordinary
execution passes the scheduled caps to the backend. Similarly, an arbitrary
failure message can retain work but never establish exclusion. Fairness and
termination concern genuine continued successful execution, not an
adversarial log consisting forever of fabricated failures.

`max_steps` counts new accepted service quanta. Replaying the existing log,
integer operations, serialization, allocation and parsing are outside that
count. There is no demonstrated practical time or memory bound. Calls do
not mutate the caller's saved state, so a failed or interrupted attempt does
not destroy that checkpoint.

## Independent controls

`experiments/profiled_cover_independent_audit_2026_09_27.py` supplies a
separate recursive checker of closed split unions and tree topology. The
report is
`experiments/results/universal_attack_2026_09_27/profiled_cover_independent_audit.json`.
Its 48 checks include the following substantive cases.

* A fourteen-coordinate abstract DAG with beta=q0^2-q0+1 requires a split
  before the two children exclude. The four full native affine intervals
  remain free. Chunked and uninterrupted execution have exactly the same
  six-event result, and the independent tree checker covers every checkpoint.
* An equality-threshold point survives in both adjacent closed children.
  An undefined reciprocal boundary also survives while its nonsingular
  siblings receive service and exclude. An internal axis-policy check visits
  every one of fourteen coordinates under normalized longest-side splitting.
* A singleton containing an exact tiny positive reciprocal denominator
  recovers from zero node/operation caps and insufficient precision without
  creating a fictitious spatial split. A five-row, fully four-variable
  Chebyshev problem of exact optimum 2 escapes zero LP row/sign/pivot caps
  and a small bit cap through repeated solves of one frozen coefficient
  problem, with only one arithmetic event.
* A forced optional cofactor exception retains the root and proceeds to the
  mandatory fallback. The actual generic September 17 correlated fixture
  excludes in one cofactor quantum and its nested compiled DAG survives
  exact checkpoint transport.
* Replays reject changed frontiers, child boxes, frozen rows, existence flags,
  targets, allowances, affine boxes, thresholds, settings and source tags.
  The codec rejects duplicate keys and noncanonical rational encodings.

All optical graph constructors and numerical entry points are patched to
raise during the abstract controls. The source adapter checks below parse
and inspect its code; they do not construct an optical graph or instantiate
an optical target vector.

## Optical source adapter review

The separately reviewed wrapper is
`risley_lattice/profiled_cover_source_2026_09_27.py`, with specification
`paper/PROFILED_COVER_SOURCE_2026_09_27.md`. Its symbolic compiler reconstructs
the recognized clipped coefficient source and binds its complete fingerprint,
ordered rows, exact grid, fourteen input intervals, extension mode and four
native affine intervals. Any narrower source affine restrictions remain an
outer-relaxation obligation; the full native Z is valid for exclusion.

For later numerical use, `_bound_context` first replays the actual source
declaration, checks the initial box is within its declared bounds, and binds
actual targets and allowances. The same caller threshold is used in the
data-mode premise `max_i(|y_i|+eta_i+t)<=R<165063/3125`, the generic profile
context, resume replay and strict exclusion gate. Noise and threshold are
therefore not charged twice. Whole-cell coefficient intervals already
include spatial variation, so zero additional spatial error is correct.

`_wrap` freshly verifies the generic cover before reading its all-excluded
flag, then checks the actual optical source fingerprint again. The stronger
full-declared-source flag additionally requires the initial box to equal the
original declared nonlinear box. Advance and verify require the caller's
actual source, data, row selection, bounds, threshold and settings again.
No saved declaration hash can substitute for that replay. Selected-row
exclusion is a necessary-condition exclusion; surviving selected rows proves
no full-record or physical fit.

This source review found no remaining binding defect. Numerical optical
start/advance/verify paths, including a start that binds data without yet
evaluating a DAG, remain unexecuted. The audit establishes no optical
positive gap, full18 recovery, uniqueness, wider angle range or useful
all-case runtime bound.
