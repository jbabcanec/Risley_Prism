> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md)

# Quantified progress after profiling all four affine physical coordinates

Date: 2026-09-27. This extends the critical-safe modulus to the complete
unknown affine fiber. No optical observations, states, forward values,
clipped-extension values or graph contractions were evaluated. Existing
frozen proofs, reports and modules are unchanged.

## 1. What is already known and what is new

`OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md` already derives the exact bounded
geometry/source fiber and its deterministic minimax residual. Its positive-K
source formulas require separate zero-K handling, supplied explicitly by
`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md`. That September 17 note already
proves continuity of the affine profile at K=0, fourteen-coordinate
subdivision, finite-gap regional exclusion, and quarter-power coefficient
error bounds. `ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md` already improves
the rate to linear under data-required exit margins. Thus neither profiling,
fourteen-dimensional reduction nor linear-versus-quarter covering is new.
`affine_exclusion.py` already retains all four affine unknowns in regional exclusion;
`affine_compatibility_lp.py` already verifies fixed rational minimax
primal/dual bounds without trusting a numerical LP status. `separable.py`
is a bounded least-squares candidate finder and is not this deterministic
minimax certificate. None of those facts is claimed as new here.

This note specializes that established progress framework to the new
prior-wide constants and an explicitly defined clipped extension at arbitrary
outer-prior centers, and states the arithmetic interface to the exact affine
LP backend. The backend's source binding and whole-cell coefficient treatment
are developed separately in `AFFINE_FIBER_PROFILE_2026_09_27.md`.
The value-function comparison and gate algebra below restate consequences
needed by that interface; they are not a first profile theorem.
The fiber minimizer need not be unique, continuous or full rank.
Only those fourteen physical coordinates need subdivision for this fallback;
the four affine coordinates remain free in their complete native box.

## 2. Exact full-box profile, including zero source gain

Let q comprise the transformed coordinates

```
(h1,h2,h3,a1,a2,a3,p1,p2,p3,n1,n2,n3,b_x,b_y),
```

and let z=(d,g,s_x,s_y) range over

```
Z=[50,200] x [2,15] x [-5,5] x [-5,5].
```

The exact coordinate row at axis a and sample k is

```
F_ak(q,z) = beta_ak(q)+A_ak(q)*z,
beta_ak = 6*b_a*K_ak+3*H_ak,
A_ak = (T3_ak,J_ak,K_ak*1_{a=x},K_ak*1_{a=y}).
```

There are all 400 rows on the exact rational grid. In this canonical model,
transmission and forward/intersection branch conditions depend on q, not z.
Signed propagation is allowed; no added aperture or positive-leg constraint
is being assumed. Adding such geometry-dependent conditions would require
revisiting the fixed-box profiling theorem.

For a supplied record Y define the exact deterministic profile

```
V(q)=min_{z in Z} ||F(q,z)-Y||_infinity
```

where the physical branch exists. On a physical q, `V(q)<=eta` is exactly
the existence of at least one full native z fitting all 400 coordinates to
eta. The minimum is attained because Z is compact. The fiber at a residual
cap is the original four-variable box intersected with all signed residual
halfspaces. This definition never divides by K or assumes a matrix rank.

The critical-safe extension in
`COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md` clamps only optical
coefficients and their division inputs, which depend on q alone. Therefore
it retains the same exact affine representation in z. Denote that extension
by Fbar and define Vbar on the entire rational outer q prior by minimizing
the corresponding affine residual over the SAME Z. On transmitted points,
including the retained closed critical limits, Vbar=V. A small Vbar at an
untransmitted q is only a relaxed fit.

## 3. The profile value has a uniform critical-safe modulus

For q,q' in the rational outer prior with rho=||q-q'||_infinity<=1, the
previous coefficient bounds, compared at the same arbitrary z in Z, give

```
sup_{z in Z} ||Fbar(q,z)-Fbar(q',z)||_infinity
 <= C14*rho^(1/4),
C14 = 8*(300000000)+6*(11/2)+3*(520000000)
      +15*(2600000000)+200*(350000000)
    = 112960000033.                                      (1)
```

The only unpowered term is the beam change multiplied by 6K; it is bounded
by the same quarter power because rho<=1. Geometry and source differences
are zero in this comparison. The constants are conservative, inherited from
the source-checked rational-outer margin theorem, and not practical global
accuracy scales by themselves.

**Profile theorem.** For every record Y, including a record with no compatible
physical system,

```
|Vbar(q)-Vbar(q')| <= C14*||q-q'||_infinity^(1/4).          (2)
```

Proof: choose any minimizer z' at q'. The norm triangle inequality and (1)
give `Vbar(q)<=||Fbar(q,z')-Y||<=Vbar(q')+C14*rho^(1/4)`.
Exchange q and q'. The same feasible z' is used in the comparison; no
derivative of a fitted geometry, rank condition, source-gain lower bound or
continuity of an argmin is required. Nonuniqueness and active-set changes
do not weaken (2). The profile is also 1-Lipschitz in Y in the declared norm.

The proof works for the deterministic per-axis RMS norm as well, since
that norm of a record difference is bounded by its coordinate maximum.
However, its exact center fiber is then a convex quadratic-cone problem,
not the minimax LP used below. An RMS-only allowance cannot silently be
used as the same numerical coordinatewise allowance.

## 4. Verified center coefficients and whole-cell profile gates

Let Q be a fourteen-coordinate box inside the rational outer prior, centered
at c in that prior, with infinity radius r<=1. Select a rational Omega with
`Omega>=C14*r^(1/4)`. No physical branch at c is presupposed.

Suppose rational coefficient enclosures supply an affine map Fhat(c,z) such
that `sup_{z in Z} ||Fhat(c,z)-Fbar(c,z)||_infinity<=alpha`.
This must be a proved arithmetic allowance. For coefficient errors,

```
alpha = max_row [epsilon_beta
            +200*epsilon_d+15*epsilon_g+5*epsilon_sx+5*epsilon_sy]
```

is a sufficient choice when the coefficient allowances bound the actual
errors; a larger proved alpha is also valid.
Equivalently normalize Z with center `(125,17/2,0,0)` and radii
`(75,13/2,5,5)` and enclose the resulting affine constant and columns;
the row error is then constant error plus the four normalized column errors.
Every row, including both axes, must be retained.
For a rational LP certificate, stored finite observation entries are treated
as exact rationals, or their representation error is additionally charged
to alpha. The measurement-noise tolerance eta is a separate allowance.

Let an exact rational minimax certificate give

```
L <= min_{z in Z} ||Fhat(c,z)-Y||_infinity <= U,
```

where U is attained by a certified box-feasible proposal z_c. The existing
support-function dual supplies L for arbitrary signed, zero or dependent
columns. Then **for every q in Q**,

```
max(0,L-alpha-Omega) <= Vbar(q) <= U+alpha+Omega.           (3)
```

Moreover the SAME z_c has extended residual at most U+alpha+Omega at every
q in Q. This is stronger than an upper bound with an independently refitted
geometry at every q; it follows from the fixed-z comparison (1).

Consequences with exact boundary conventions:

- If `L-alpha-Omega>eta`, the entire Q x Z contains no transmitted
  eta-compatible full18 system. This remains valid for an untransmitted
  center. Equality at the threshold is not an exclusion.
- If c is independently certified transmitted and native, `U+alpha<=eta`
  supplies the physical candidate (c,z_c). Without that membership proof,
  it supplies only an extended candidate.
- If `U+alpha+Omega<=eta`, the same z_c fits at every independently
  admissible/native q in Q. This is conditional on such q existing;
  a nonempty coordinate box does not establish physical existence.

The old pointwise polygon/Farkas geometry results are not being repeated.
Equation (3) specializes the earlier quantitative connection from an exact
convex fiber certificate to a nonlinear hardware cell, using the current
explicit center extension and constants.
A source-bound whole-cell coefficient oracle may replace or strengthen
these conservative center bounds, provided its sound interval brackets
and witness semantics are independently checked.
An oracle whose coefficient intervals cover only exact physical graph
solutions does not automatically enclose Fbar at an untransmitted center.
Its physical-fiber certificate keeps that domain; it must not be relabeled
as a center-extension certificate without a separate enclosure proof.

## 5. Finite progress and its actual limits

For a region whose extended profile satisfies `Vbar(q)>=eta+gamma`, gamma>0,
take a center c in that region. If a center LP certificate has gap
`U-L<=delta`, then L is at least `Vbar(c)-alpha-delta`. Thus its cell is
excluded whenever

```
Omega+2*alpha+delta < gamma.                              (4)
```

This states the arithmetic and spatial errors explicitly. It assumes an
actual positive residual separation on the queried region; it does not
manufacture that gap from a generic identifiability statement.

Conversely, if Q contains an eta-compatible transmitted point, the same
finite-gap certificate satisfies

```
||Fbar(c,z_c)-Y|| <= eta+Omega+2*alpha+delta.              (5)
```

If c is certified physically admissible/native, (5) is a physical candidate
at that widened tolerance. If a different q0 in Q is independently certified
admissible/native, the bound there is `eta+2*Omega+2*alpha+delta`. Existence
of the compatible point does not itself certify a feasible center or provide
a computable q0. Critical-boundary cells must not be treated as having an
interior feasible grid point merely because the extension is continuous.

The algebraic extension at a rational center uses rational operations,
square roots, and clipping with fixed positive denominator floors. Hence
arbitrarily small outward rational coefficient errors exist constructively,
including at a clipped critical root. The bounded rational minimax LP admits
finite exact primal/dual solution without a rank assumption. These facts
justify a finite-precision mathematical fallback. The optical extension
evaluator remains unimplemented. The separate new
`AFFINE_FIBER_PROFILE_2026_09_27.md` supplies a finite exact LP backend with
abstract coefficient-family controls; it has not been run on optical data.

For any chosen spatial radius, a finite fourteen-dimensional grid covers the
outer prior. Its cell count is bounded by
`product_j ceil(width_j/(2r))`; using width_j<=4/3 gives
`(1+2/(3r))^14`. The affine fiber is solved inside each cell, so no four
additional geometry/source subdivisions appear. At the coarse uniform
quarter-power radius, the dependence on an error budget behaves as its
inverse to power 56 rather than power 72 for an eighteen-coordinate grid.
This is the previously established dimension reduction with the present
constants, not a new dimension-reduction theorem or useful claimed runtime.

An arbitrarily accurate relaxed candidate-or-exclusion procedure can therefore
be formulated with fourteen-dimensional covers and certified affine fibers.
Turning its relaxed candidate into a physical one still requires native-prior
and original branch validation. On strict physical branches, dense rational
centers eventually enter any relative open feasible neighborhood, but no
uniform size for that neighborhood is supplied. Failure of strict feasibility
can remain undecidable by finite exclusion when a compatible critical limit
survives the closed outer problem. No boundary point may be discarded to
avoid that issue.

The remaining inverse obligation is still observed-data confinement and
physical completion of the fourteen nonlinear coordinates. Neither the
profile theorem nor convexity of the four-variable fiber gives uniqueness,
inverse parameter accuracy, or unconditional successful reconstruction.

## Source and validation scope

The source commitments are the canonical axiswise output formula, the full
native Z box above, branch independence from Z, all 400 exact-grid rows,
and the audited critical-safe coefficient extension. The native angular
prior is contained in the rational outer prior; a center in the latter is
not automatically in the former. Additional optical graph cuts preserve
the exact equations but do not establish physical existence.

`experiments/profiled_physical_fiber_progress_2026_09_27_control.py` checks
the constants and scalar gate algebra, exact affine primal/dual certificates
with zero and rank-deficient columns, and an abstract discontinuous argmin
example. No values are assigned to optical equations. Its report is
`experiments/results/constructive_turbo_2026_09_27/profiled_physical_fiber_progress.json`.
