> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILED_DATA_MARGIN_INDEPENDENT_REVIEW_2026_09_27.md)

# Independent review of the physical-fiber progress bridge

Root review, September27,2026. The two new profile notes are sound within
their stated domains. This review checks the quantitative constants, domain
distinctions and profile argument, rather than accepting finite scalar
controls as proof of a whole-domain theorem. No optical values are evaluated.

The fourteen-dimensional search with a full four-variable affine fiber,
quarter-power global regularity, and bounded-scan linear regularity were
already proved in ATTACK_GLOBAL_EXCLUSION_2026_09_17.md and
ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md. The new work supplies explicit
clipped-center formulas, stronger source-checked margin cuts and a separately
implemented exact interval minimax backend. This review makes no first-result
claim for the earlier qualitative theorems.

## Uniform and data-dependent profile proofs

In the universal construction, all optical coefficients depend only on the
fourteen nonlinear coordinates. The four-variable box Z is fixed and compact.
The common-z output modulus implies the same modulus for the minimum residual
by taking a minimizer at the other parameter point. This requires no rank,
positive source gain, differentiability or continuous choice of a minimizer.
The constant112960000033 correctly removes affine-coordinate variations from
the earlier eighteen-coordinate coefficient calculation.

The data-dependent map uses the new global output-to-root inequalities to
deduce margins at every compatible point. It then clips later tangents away
from the critical endpoints, with fixed algebraic cutoffs determined by the
record's proved absolute cap. This preserves all compatible points while
remaining defined at unphysical centers. It does not agree with every
transmitted point outside that margin subset. Consequently ordinary
transmission alone is insufficient to accept a small extension residual.
The original residual, or both transmission and required margins, must be
checked before claiming a physical candidate. Both notes state this.

No observed extent is supplied or presumed here. The refined condition
R<165063/3125 (52.82016 in screen-position units) is an
optional gate in the original absolute coordinate system, not a new physical
prior or permission to translate an arbitrary scan. For larger records the
universal quarter-power argument remains necessary. The sharpness family in
CRITICAL_HOLDER_SHARPNESS has very large absolute coordinates and therefore
does not contradict this data-dependent improvement.

## Independent transfer-coefficient calculation

For an arbitrary pair of raw unit directions in either clipped construction,
the source normal identities still give |E|<=211/200 and |V|<=1/3. The rotor
bounds are |Delta Q|<=45 rho, |Delta V|<=135 rho. With
|Delta B|<=3 rho+2|Delta x|, direct product differences give

    |Delta(B E)| <= (211/100)|Delta t|+(2/3)|Delta u|
                     +(211/100)|Delta x|+(72633/200)rho,
    |Delta(t_clipped D_clipped)|
                  <= (19/10)|Delta t|+(733/300)|Delta x|
                     +(45633/200)rho.

These are componentwise below the note's integer envelopes
3 Delta t+Delta u+3 Delta x+364 rho and
2 Delta t+3 Delta x+230 rho. Clipping the denominator copies is
nonexpansive. The quotient remains bounded by the all-prism gain cap11/8,
so the note's LA recurrence follows from the positive stagewise denominator
floor. The incoming ratio estimate is independently bounded by

    |Delta(x/B)| <= (35/8)|Delta x|+(75/16)rho
                 <= 5|Delta x|+5 rho.

The LBG recurrence therefore follows as well. Air slopes use their stagewise
caps and the positive t floors. The K,H,J recurrences then follow by ordinary
product differences, retaining the same affine z in both comparisons. The
coefficient8 in front of LK is |source+6beam|<=8; the additional beam term
is6(11/8)^3 rho. No affine-coordinate change is accidentally counted as zero
when comparing different fitted z: the minimizer argument compares at the
same z, then changes which minimizer is chosen only in the symmetric bound.

All normalized margins lie in(0,1) for0<=R<165063/3125. The fixed square-root cutoff
endpoints are consequently real algebraic numbers. Their future numerical
enclosure is an implementation obligation. No such evaluator is asserted.

## Oracle and termination scope

An exact physical-graph coefficient enclosure is not automatically an
enclosure of either clipped map at an unphysical center. A physical-fiber
LP and an extension-center LP have different coefficient obligations. Both
profile notes now make that distinction explicit. An interval-family LP can
give a physical lower bound directly on a source cell without evaluating
any extension; its upper bound is an output-formula bound until membership
and any extra physical constraints are checked.

The LP implementation profiles the nonnegative excess over its supplied
row allowances. For the notes' raw residual profile, use zero row allowances
and compare to eta. With eta already included inside the LP rows, compare
the excess lower bound to zero. The same noise allowance must not be charged
twice. RMS and coordinatewise contracts are likewise kept distinct.

The mesh exponents56 and14 follow from fourteen nonlinear dimensions and
respectively quarter-power and linear moduli. They are conditional covering
scales once a positive separation gap and sufficient oracle accuracy are
proved. The large constants, unresolved/critical branches and physical
candidate obligations prevent interpreting these counts as a practical
universal recovery theorem. No such interpretation is made here.
