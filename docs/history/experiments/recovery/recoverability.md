> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/recoverability_2026_11_02/README.md)

# Observation-only full-prior accuracy decision

The requested practical advance decision is **not yet finished**. The saved
200-sample record has not received a certified YES or NO. Earlier bounded
runs returned UNKNOWN; this is neither evidence of ambiguity nor evidence
that recovery is possible. No paper files are part of this work.

## The question implemented

Let C contain every physical parameter vector in the original broad prior
whose predicted observations are within the declared hard error `eta` of
every supplied observation. All eighteen native parameters remain unknown.
The model here is the **independent-axis** scanner on the exact clock
`t=k/20`. This implementation does not decide the separate coupled-vector
model in `research/full18`.

For a nonempty C, an unrestricted native estimate with coordinatewise error
at most `.001` exists exactly when every coordinate diameter of C is at most
`.002`. The decision therefore asks two existential questions:

1. Does at least one physical system fit the whole record?
2. Do two physical systems fit that same record and differ by **more than**
   `.002` in at least one native coordinate?

A pair answering question 2 proves that guaranteed `.001` recovery is
impossible for these observations. If no such pair exists and C is nonempty,
its coordinate-envelope midpoint meets the requested error bound. Equality
at `.002` is permitted; it is not an impossibility certificate.

The midpoint is inside the original rectangular native prior, but need not
be physically admissible or itself fit the observations. Consequently
`RECOVERABLE` is an information-level accuracy decision, **not** the earlier
candidate-based `SOLVED` contract or a returned compatible hardware vector.
Reconstruction and physical compatibility of an output remain separate.
`NOT_RECOVERABLE` obstructs both output contracts.

## Interface and verdicts

```python
from fractions import Fraction
from risley_lattice.recoverability import can_recover18

decision = can_recover18(positions, eta=hard_error,
                        tolerance=Fraction(1, 1000), seconds_per_query=60)
```

```powershell
python -m risley_lattice.recoverability RECORD.json --output NEW_DIRECTORY --seconds-per-query 60
```

Inputs are observations, hard error and native accuracy. No fitted candidate,
known hardware coordinate, generation truth or local parameter box is an
input. Every supplied sample is retained. Binary64 measurements are converted
exactly; the CLI accuracy literal `.001` means the exact rational `1/1000`.

| Verdict | What has been established |
| --- | --- |
| `NOT_RECOVERABLE` | Two compatible systems are too far apart for any estimate to guarantee the target accuracy. |
| `RECOVERABLE` | At least one compatible system exists and every coordinate diameter meets twice the target accuracy. |
| `INCONSISTENT` | No original-prior physical system fits the declared observation error. |
| `UNRESOLVED` | The computation has not proved an answer. |
| `EVIDENCE_CONFLICT` | Supposedly conclusive evidence contradicts itself and is rejected. |

The bounded interface makes at most four exact-backend calls. A timeout,
memory limit or failed arithmetic check never becomes NO. There is no useful
worst-case wall-time bound established for these full-prior optical queries.

## Proof construction

`recoverability_query.py` builds either one complete compatibility copy or
two complete copies plus the separation condition. Exact rational tangent
enclosures give two optional simpler questions: inner SAT proves ambiguity;
outer UNSAT proves absence of ambiguity. The converse inferences are invalid.
Every pair SAT, including outer SAT, independently proves nonemptiness.
Exact algebraic tangent constants handle the unresolved boundary case.

Whole-system exchange allows the closed constraint `left_h1 <= right_h1`.
Every unordered pair still has a representative, including equal speeds.
This never permutes the physically significant prism ordering within a system.

`recoverability_prior_cuts.py` can reuse the completed global exclusion proof
when the exact condition `max_abs(y-y_reference)+eta <= reference_eta` holds.
It authenticates the replay receipt and all 433 dependencies and projects all
432,554 retained labels. The resulting six joint speed/sign assignments are
necessary consequences of the data. They add no prior assumptions and retain
every physical ordering present in the proof. Other records receive no cuts.

`recoverability_backend.py` uses exact rational/algebraic NLSAT with
`zero_accuracy=0`. It retains polynomial helpers instead of expanding the
entire optical circuit. A typed syntax validator rejects non-polynomial
operations and quantifiers. Every SAT assertion is evaluated to exact True
before its model is accepted. UNSAT still trusts the exact Z3 backend;
there is no separately replayed UNSAT proof object.

The default graph now uses the exactly equivalent rotor recurrence, shared
positive roots and invariant radial norms in `recoverability_recurrence.py`.
`recoverability_circuit.py` then substitutes small acyclic definitions under
a fixed local degree-2 / 32-node policy. These transformations retain the
physical feasible set. On the same full record, the combination reduces
lifted Real variables from 120,702 to 29,796 and the SMT text to about 4.14 MB.
The original optical graph and earlier source versions remain unchanged.

## Evidence and limitations

The `frozen_full_record` directory preserves the original four full-record
queries and their UNKNOWN results. The initial 12-second calls did not reach
the solver. Removing an unused nested-let construction reduced compilation
from about 35 seconds to under one second without changing any emitted query.
Typed validation reduced the solver startup from about 24 to 8.5 seconds;
the subsequent 45-second proof attempt remained UNKNOWN.

The final strengthened outer query is preserved under
`strengthened_full_record_outer/`. It includes the six certified speed/sign
assignments, whole-copy exchange order, exact recurrence and circuit
substitution. Compilation took 9.75 seconds including proof authentication
and reduction. The backend entered its solving phase after 4.031 seconds,
but the 300-second external wall limit expired without a conclusive answer.
Its logical query SHA is
`92f404c74b1b671b641aa6512a6c77ceac4d3594c1ff2c896ca528d71065b2f4`.
This establishes a smaller exact query, not a completed practical decision.

The current public wall-budget ceiling is 3600 seconds per query; defaults
remain bounded. Increasing this ceiling does not provide a runtime theorem.

Control receipts separately cover exact separation boundaries, truth tables,
input authentication, polynomial syntax, exact SAT/UNSAT handling, exchange
symmetry, complete speed-cut projection and driver integration. Mock replies
exercise protocol logic only. The exact flat-record negative control is a
special analytic obstruction, not a demonstrated general optical decision.
Passing these controls does not discharge the outstanding full-record proof.

Old source snapshots and receipts are retained instead of rewriting the
evidence behind earlier runs.
