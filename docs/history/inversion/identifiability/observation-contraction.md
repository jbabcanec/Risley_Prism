> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md)

# Observed position bounds restore linear interval contraction

September 17, 2026. Exact scalar interval-width calculus; no optical evaluations,
inverse decisions, new observations or archive analysis.

## The observation condition changes the relevant domain

Suppose every measured coordinate satisfies

    |y[k,axis]| + eta <= 50.

For the original full18 prior, the theorem in
[the optical separator note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md)
then places every compatible sampled ray inside

    chi_1 >= 1/5,  chi_2 >= 3/3250,  chi_3 >= 1/25.          (1)

The actual inequalities are strict; these closed weaker bounds preserve
every compatible system. The condition concerns every retained axis/sample
separately. A condition at one axis and one time gives only that ray's bounds.
No unsampled-time margin is inferred.

Let D_y denote the nonlinear physical domain restricted by (1) at the retained
times. All four affine coordinates (workpiece distance, gap and both source
positions) keep their complete original prior rectangle C. All compatible
full18 systems lie in D_y x C, although this product also contains incompatible
systems. The restriction is a consequence of the data and prior, not a
calibration of any unknown.

## A sound interval operator with O(rho) coefficient widths

Use the anchor-free operator and exact affine fibers of
[the global exclusion theorem](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md).
At exit i, intersect the computed radicand 1-h_i^2 with [kappa_i^2,1],
where kappa is the vector in (1), before taking its positive square root.
An empty intersection excludes the cell from D_y. This does not assert that
every parameter in a nonempty interval branch is physically admissible.

For two values R,R' in that radicand interval,

    |sqrt(R)-sqrt(R')| = |R-R'|/(sqrt(R)+sqrt(R'))
                     <= |R-R'|/(2 kappa_i).

The exact interval range of 1-h^2 has width at most 2 w_h when |h|<=1.
Intersection cannot increase width. Consequently the computed root interval
obeys

    w_chi_i <= w_h_i / kappa_i.                            (2)

This controls the actual interval calculation, including independent repeated
products; it does not assume that interval endpoints are physical trajectories
or that a straight parameter segment remains physical.

Replace only the two square-root width terms in equations (16)-(18) of the
global exclusion note by (2). Its first-root term is already 5 w_h. All
remaining operations have the proved fixed value and denominator bounds.
If the fourteen nonlinear native widths, normalized by their full prior
widths, are at most rho, every initial width is linear in rho, and so is every
unclipped positive recurrence term. Thus

    2 epsilon_Q <= C_50(T) rho,                            (3)

where epsilon_Q is the uniform error between the true affine model and the
midpoint of its coefficient enclosures. C_50(T) is obtained by evaluating
that modified recurrence at rho=1 and combining

    C_50(T) = W_beta + 200 w_T3 + 15 W_J + 5 W_K.           (4)

The original normalization widths remain 7 for speeds, 36 for wedges/phases,
1/2 for indices, and 50 for beam angles. Use pi<=22/7 in computing constants.
Full18 output intervals also contract linearly when all four affine widths
shrink; retaining a broad affine fiber does not require its position interval
to become a point.

This does not contradict the sharp fourth-root counterexample on the full
prior. The data condition has rigorously removed its critical regimes. The
older fourth-root bound remains the fallback outside this observation class.

## Quantified consequence and remaining computational limit

The exact scalar recurrence gives

    C_50(10) approximately 9.44439348241222e14,
    C_50(80) approximately 7.49656975685422e15.

The constants are large because we retained the old conservative vertical,
transfer and quotient bounds. No practical inverse condition number follows.

On a forbidden coordinate region retaining its complete affine rectangle,
suppose the minimum residual over its compact closed D_y domain exceeds eta
by a positive gap Delta. The old LP proof with (3) excludes cells intersecting
that domain once

    2^L >= 2 C_50(T) / Delta.                              (5)

The full normalized fourteen-dimensional uniform partition has 2^(14L) cells.
At T=10, an illustrative gap Delta=1 yields L=51 and 2^714 cells; Delta=1e-5
yields L=68 and 2^952. At T=80 the corresponding levels are 54 and 71.
These are sufficient partition calculations, not actual runtimes or lower
bounds. The illustrative gaps are not inferred from any observation. As in
the original theorem, separately classifying physically empty cells may incur
additional cost not bounded by Delta and C_50 alone.

For comparison, the older unrestricted T=10 fourth-root calculation gave
L=147 and 214 for those illustrative gaps. The new observation theorem
therefore removes that particular exponent barrier on the declared class.
Even this improved sufficient bound remains unusably large. T7 is still open:
further large-region exclusions or a sharper computation are necessary.

## Critical-closure ghosts disappear on this observation class

The prior bounds already keep all other sampled physical guards strictly
positive. With (1), D_y x C is compact and consists of strictly transmitted
sampled systems. One way to see closedness is to keep the bounded auxiliary
rays, impose the finite closed optical equations and root lower bounds, and
project that compact set onto the physical coordinates. Its exact compatible
set is the same as for the original strict sampled model.

Consequently, suppose a proposed output a has every compatible full18 system
inside its open native 0.001 box. For any closed coordinate-violation region
E in D_y x C, the continuous residual reaches its minimum. No point of E is
compatible, so its minimum is strictly greater than eta; if E is empty it
needs no residual search. Thus the positive-gap premise of (5) follows from
that global accuracy property on this class. It no longer fails because of
an unattained critical physical explanation on the closure.

This is a qualitative existence result for the gap, not a way to discover
the candidate, prove its global accuracy in advance, or compute a useful gap.
Disconnected compatible fibers and exact equality at the accuracy threshold
remain possible. The statement concerns sampled physical validity, not any
additional requirement of strict validity between samples.

## Evidence and scope

`experiments/attack_observation_contraction_controls.py` uses exact rational
arithmetic to calculate every recurrence coefficient and minimal dyadic level.
Rational unit-circle controls check the scalar root inequality, and exact
rescaling checks verify the stated homogeneous recurrence. The report binds
this note, the control and its mathematical dependencies by source hash.

No optical solver was run. The result is an observation-conditioned contraction
theorem and a conservative cost calculation, not recovery, uniqueness or
historical archive closure.
