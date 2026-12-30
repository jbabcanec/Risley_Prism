> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md)

# Exact mixed-sign finite-lag supports with a shared response factor

September 27, 2026. This new continuation leaves frozen v1–v10 unchanged.
It contains no optical evaluation and instantiates no observations, including
zero observations. The implemented object is an exact rational support
calculation on a small abstract response polytope. Optical validity of its
input bounds is a separate hypothesis, never inferred by its verifier.

The September 17 observation separators already give finite-lag necessary
inequalities, deterministic error accounting and exact source elimination.
The September 18 T5 rotor-ordering verdict already proposes gain-times-tilt
increments and identifies synchronized mixed-sign rotors as an ordering
blind family. The new part here is retaining one common response factor
through integration, intersecting it with direct column bounds, computing
its exact support with at most eight rational candidates, and preserving
a common synchronized-rotor increment before interval relaxation. This is
not a first finite-lag theorem or a complete rotor-confinement result.

## 1. The physical premise keeps all hardware unknown

For one axis, write F(s;h) for the original screen coordinate, where the
three effective face sines s vary in the proved seven-degree cube, and h
contains the other fixed physical quantities. The glass, beam, geometry,
source, wedges and rotor parameters can all remain unknown within their
retained prior intervals. For a temporal pair of the SAME system, h is
constant along the straight segment between its two effective-sine vectors.
The intermediate segment need not itself be a rotor trajectory: it lies
in the effective-sine cube on which the derivative theorem holds.

Suppose throughout that cube, or throughout a rigorously enclosing cell,

    b_j(s,h) = F_sj(s,h)/d,
    H_minus <= H(s,h) <= H_plus,  H_minus>0,
    L_j <= b_j <= U_j,
    ell_j H <= b_j <= u_j H,      0<=ell_j<=u_j.       (1)

Direct bounds are nonnegative and d is positive. Integrating gives

    Delta F = d sum_j bbar_j Delta s_j,
    bbar_j = integral_0^1 b_j(s0+t Delta s,h) dt,
    Hbar = integral_0^1 H(s0+t Delta s,h) dt.           (2)

All inequalities (1) are affine in (b,H), so (bbar,Hbar) satisfies them.
Equivalently bbar_j=Hbar*wbar_j with ell_j<=wbar_j<=u_j,
but wbar_j is weighted by the SAME positive H. Replacing that H by three
independent copies loses information for mixed signs.

The newly proved canonical specialization is from
[SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md):

    H=Phi=1/(G*v3^3),  G=F_p,
    H_minus=512/1331,
    H_plus=446192623331875/11132555231232,
    ell=(32/175,294912/3129875,2717908992/43470833875),
    u=(3168/721,3740/707,16940/3609),
    L_j=3/400, U=(49,44,56), d in [50,200].            (3)

The physical inequalities are strict; replacing them by closed intervals
is conservative and preserves equality branches. The source-gain choice
H=G with the earlier r_j=F_sj/(dG) intervals is another valid specialization.
The implementation is independent of the chosen normalization. It does not
assume independent physical attainability of the extremizing b,H,d values.

This premise holds with native glass endpoints, arbitrary rotor speeds,
phases, exact collisions and zero wedges, and native geometry/source/beam
uncertainty. It restricts wedge angles to the established seven-degree
region, not the full native eighteen-degree wedge prior. Unknown affine
coordinates are bounded, not fixed or fitted. Different lags and axes can
have different averaged b,H; no common averaged vector across lags is asserted.

## 2. Exact finite support of the relaxation

For supplied rational closed intervals define

    P={(H,b): H in [H_minus,H_plus],
              max(L_j,ell_j H)<=b_j<=min(U_j,u_j H)}. (4)

Its feasible H interval is obtained by additionally imposing H>=L_j/u_j
when u_j>0 and H<=U_j/ell_j when ell_j>0. If u_j=0 and L_j>0, P is empty.
Other zero coefficients impose no division. An empty P reports inconsistent
generic hypotheses; it is not an optical feasibility verdict.

For fixed delta, the lower support at H is

    sum_(delta_j>=0) delta_j max(L_j,ell_j H)
      +sum_(delta_j<0) delta_j min(U_j,u_j H).          (5)

The upper support interchanges max and min. These functions are continuous
piecewise affine. Every extremum occurs at a feasible H endpoint or at one
of the crossovers L_j/ell_j and U_j/u_j with nonzero denominator, when that
crossover lies in the feasible interval. There are at most eight candidates.
This includes an interior support extremum; testing only H endpoints fails.

For interval increments [delta_j^-,delta_j^+], b_j>=0 makes the exact lower
use delta^- and the exact upper use delta^+. After finding the normalized
range [a,b], multiply by [d_minus,d_plus] using all signed interval product
cases. In particular a negative lower support must use d_plus, not d_minus.

These are exact extrema over the stated independent relaxation (4) and the
increment/distance boxes, hence outer bounds for any correlated physical
subfamily. Returned extremizers certify the abstract support and are not
physical witnesses. Exact support does not imply sharpness of the optical
enclosure or completeness of exclusion.

Without direct bounds the familiar mixed-sign dominance test is

    sum_(delta_j>=0) ell_j delta_j
      +sum_(delta_j<0) u_j delta_j >0.                 (6)

It proves a positive finite-lag margin even if the signs disagree. The
envelope note supplies an exact free increment comparison where its new
Phi weights pass (6), while the independent source-relative windows fail.
This is an algebraic possibility, not a computed optical pair.

## 3. Synchronized and nearly synchronized mixed signs

Keep a common rotor difference c before enclosing individual coordinates:

    Delta s_j=A_j c+e_j,
    A_j in [A_j^-,A_j^+], c in [c^-,c^+],
    e_j in [e_j^-,e_j^+].                             (7)

For exact synchrony e=0 and c is the shared cosine or sine increment;
signed A_j are wedge sines. For near synchrony e encloses the mismatch.
For fixed b,A,e,d the objective d sum b_j(A_j c+e_j) is affine in c.
Therefore the exact independent-relaxation extrema need only c^- and c^+.
At either endpoint enclose each A_j c+e_j exactly and apply Section 2;
then take the hull of the two results. This proof does not require c or
the A_j to have a fixed sign. Exact c=0 returns and all zero wedges survive.

The distinction matters even with exact abstract response ratios. Take
ratios all one, factor and distance both one, A=(2,-1,0), c in [1/4,1/2]
and e=0. The correlated range is [1/4,1/2]. Independent increment intervals
give a lower endpoint zero. This free example has mixed signs at every
nonzero c, so a same-sign ordering test is inactive. Conversely A=(1,-1,0)
has exactly zero response under these abstract equal ratios and is retained.
This last example is not a canonical optical compensation construction.

A useful analytic mismatch premise follows from sine/cosine being
1-Lipschitz and bounded by one. If a reference phase is theta(t) and
rotor j has phase theta(t)+epsilon_j(t), then

    |e_j| <= |A_j| min(4, |epsilon_j(t1)|+|epsilon_j(t2)|),
    epsilon_j(t)=(phi_j-phi)+2*pi*(N_j-N)*t.           (8)

A tighter wrapped-phase enclosure may replace this bound. For a whole
unknown-rotor cell, all c,A,e intervals must be proved outward over that
cell. This module does not generate or verify trigonometric enclosures.
No division by wedge amplitude, speed separation or distinct phase occurs.

## 4. Deterministic observations and stopping semantics

If a future measured lag is y2-y1 with per-coordinate error allowances
eta1,eta2, compatibility requires intersection of the certified physical
lag enclosure with [y2-y1-eta1-eta2,y2-y1+eta1+eta2]. Only strict disjointness
excludes. Boundary contact survives. If the only assumption is per-axis
RMS error <=eta across n rows, Cauchy–Schwarz gives pair error
sqrt(2n)*eta, equal to20*eta for n=200; two eta is not valid in that model.
No observations are instantiated here and no exclusion gate is executed.

This supplies a necessary inequality for all eighteen unknown coordinates
within the seven-degree wedge restriction. It proves no broad full18
confinement, rotor-cover termination, recovery, covariance positivity or
general inverse uniqueness. Synchronized cancellation regions can remain.
The separate sign-design inner inverse fixes outer hardware and rotors and
has different quantifiers; this cone result must not be used to enlarge it.

## 5. Implementation and evidence

`risley_lattice/finite_lag_response_cones_2026_09_27.py` exposes
`response_cone_enclosure`, `shared_rotor_enclosure`, and their replay
verifiers. Inputs are exact integer/Fraction interval pairs. Three column
coordinates are retained, including singletons and zero columns. Floats,
Booleans masquerading as numbers, negative response bounds and nonpositive
factor/distance bounds are rejected. Replay rebuilds all supports from
caller-owned context; an embedded hash alone is not trusted. Successful
results explicitly set `source_binding_verified=False`.

The separate abstract control independently enumerates four-dimensional
polytope vertices by exact linear elimination and compares support values,
then enumerates all free shared-factor corners on another fixture. It also
checks an interior crossover optimum, common-factor improvement, exact
returns/cancellations, mismatch bounds, zero columns and corrupted replay.
It makes no numerical optical or observation calls. The source-hashed
report is `experiments/results/universal_attack_2026_09_27/finite_lag_response_cones.json`.
