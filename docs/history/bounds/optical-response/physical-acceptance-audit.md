> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_ACCEPTANCE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of original-physics acceptance

The reviewed module is `risley_lattice/physical_acceptance_2026_09_27.py`.
No mathematical or source-binding defect was found. Its numerical optical
acceptance and replay entry points remain unexecuted. This audit establishes
the source/proof interface and abstract predicates, not a successful optical
witness, useful numerical precision, or general inverse recovery.

The decisive scope distinction is correct. Satisfying the closed original
source produces `closed_source_witness_proved`. Strict physical existence
additionally requires a strictly positive lower enclosure for every ORIGINAL
exit radicand. This extra test is applied even if the requested program was
compiled in closed mode. A zero or uncertain exit root cannot earn the strict
physical flag, full declared-record physical-fit flag, or full200 flag.
Merely defining a closed graph does not prove it is the closure of the strict
physical domain; the implementation does not need or claim that equivalence.

The source compiler reconstructs canonical operations from a fresh reduced
graph; it does not trust the caller's diagnostic operation list. It checks
the actual source identities, names, exact clock, priors and output ports
through the existing source recognizer. The acceptance DAG uses unmodified
radicals and divisions. It contains no min/max clipping or repaired root
diagnostic. All canonical variable bounds and actual source guards remain
explicit obligations. Additional variables require exact supplied witnesses,
and additional equalities require exactly `[0,0]`, rather than an interval
merely overlapping zero. This is sufficient acceptance and may be incomplete
when a true equality is obscured by interval dependence.

The raw exit formulas were independently checked after denominator clearing:
with R2=Q^2+V^2, L=Q*x+V*B, Nu=Q*L-V*E and Nt=V*L+Q*E,

    Q*(Nu-R2*x) = V*(R2*B-Nt),
    Q*Nt-V*Nu = R2*E,
    Nu^2+Nt^2-R2^2 = R2*(L^2+E^2-R2).

The compiler takes E=sqrt(R2-L^2), checks R2>0, and checks the forward
direction t=Nt/R2>0. Thus these are the matched tangential, unit and
transmitted-branch relations. The shared-energy and gain identities, and
the rotor norm/dot/cross identities, were also checked as free polynomials.
These checks assign no physical ray or optical state.

Native membership is separate from rational outer-box membership. Each
rational transformed angular coordinate is compared against the appropriate
algebraic tangent endpoint by exact Sturm root isolation; all rational
geometry/source endpoints and the original stored binary64 glass endpoints
are retained. Rational transformed candidates denote exact inverse-tangent
native parameters. They do not certify a rounded exported degree vector.
The audit independently compares interior isolator probes against positive
root rank from zero, and checks both signs and rational prior boundaries.

Fit predicates use reconstructed original physical outputs, with the actual
selected target, allowance and threshold exactly once. Data-mode amplitude
checks include that same threshold. Formal data remain uninstantiated in
symbolic compilation. A subset of output rows can prove only its declared
selected fit; full-record scope requires every distinct sample/axis row, and
full200 additionally requires the exact 200-sample graph. Measurement/storage
error interpretation and RMS conversion remain caller obligations.

`experiments/physical_acceptance_independent_audit_2026_09_27.py` patches every
optical numerical path used by these modules to raise. It runs only scalar
membership comparisons, generic relation tests, free polynomial identities
and symbolic source compilation. It tests removed/changed source equations
and guards, broadened bounds, wrong output ports and clock, duplicate labels,
extra exact-zero/strict/nonzero obligations, narrowed affine bounds, partial
row selection, changed mode/threshold, forged scope and resource refusal.
Read-only inspection separately checks the unexecuted numerical return flags
and original-output fit construction. Its source-bound report is
`experiments/results/universal_attack_2026_09_27/physical_acceptance_independent_audit.json`.
