> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_FORCED_MARGIN_INDEPENDENT_AUDIT_V16_2026_09_27.md)

# Independent audit: output-forced fifteen-degree margins

September 27, 2026. The v16 proof and its distance refinement were reviewed
independently. No substantive defect was found. This audit executes free
identities, rational envelope arithmetic and generic signed products only;
it imports no optical model or source evaluator and instantiates no optical
observations. The author control is bound by hash, not imported or rerun.

The critical argument is the *first* failed half-margin in one row. Earlier
stages propagate the incoming direction bound. After reflecting lateral
signs, that stage has q>1/sqrt(2), s>0 and M<=1. Exact inverse rotation gives
incoming a>1/4 and outgoing b>1/2. Two subsequent monotone direction
comparisons retain b>2/7 and then b>1/14. Those comparison segments remain
on the strict transmitted branch: q is monotone along each segment and its
lower bounding endpoint remains above -1. T>0 on the whole native face
rectangle; v>0 is established before invoking direction monotonicity.

This ordering proof is necessary. Merely evaluating the two displayed
envelope corners would not prove the claimed whole-domain implications.
The audit performs no such optical evaluations. It independently checks
the scalar inequalities and derives the direction derivatives by a formal
derivation operator on the free q,T,R,c,s variables.

The sign in the position recurrence is also essential. For a negative lower
bound L and 0<M<=U, M Q>=U L follows from Q>=L. It does not require Q to be
negative. We verify this on 72 unrelated rational products including Q=0
and Q>0. The formal transfer matrix product independently verifies the
shared-gap and distance coefficients. In the third-failure case, the
possibly adverse first slope is retained until its combined gap coefficient
is proved positive. The negative contact lower bounds are verified before
the special M<=1 bound is applied.

The independently reconstructed three affine floors, written at d=50+x,
are

    10757/3712 + x/14,
    3214377/519680 + 2*x/7,
    23972029/2078720 + 4*x/7.

The first is smallest for every x>=0. Thus failure of any half-margin forces
|F|>d/14-17501/25984. Contraposition includes the equality boundary and
proves all three R_i²>=1/2 for an output inside that band. At a candidate
distance lower bound, monotonicity permits its substitution in the
sufficient output threshold. Equivalently, an error-adjusted output cap r
gives the necessary disjunction: half-margins hold OR
d<14r+17501/1856. It does not identify d or remove the low-distance branch.

The audit also verifies the free incoming-contact identity in section6
and its positive floor. That auxiliary identity does not establish all-three
response positivity outside the proved output band.

Scope checks: F is an original, uncentered compatible model coordinate.
Measurement/model error must be included in its cap. A per-axis RMS bound
on N samples implies the coordinate allowance sqrt(N)*eta, retaining the
original N even when only selected rows are used. The selected small-output
rows must separately satisfy rotor sign coverage at the candidate thirteen
outer coordinates. Same-outer inner uniqueness and deterministic diameter
bounds then follow from v15. Neither selection nor this audit guarantees
that such witness rows exist. Larger outputs, arbitrary transmitted15-degree
systems and full18 recovery remain unresolved.

Companion control:
`experiments/output_forced_margin_independent_audit_v16_2026_09_27.py`.
Its report binds this note, the reviewed author note/control/report, and
the frozen v15 response theorem.
