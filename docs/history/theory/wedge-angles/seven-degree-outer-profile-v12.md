> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_OUTER_PROFILE_V12_2026_09_27.md)

# Transporting a seven-degree inner inverse into an outer-cell residual test

September 27, 2026. This v12 note preserves frozen v1-v11. It proves a
conditional localization and residual-cut rule; its code executes only
free rational examples. No optical observations, states, expressions,
derivatives, contractors or inverse trials are instantiated or evaluated.

## What is already known

September17 `ATTACK_GLOBAL_EXCLUSION` already proves the exact bounded
four-affine-coordinate profile, continuity at zero source gain, signed
regional exclusions and positive-gap covering. `ATTACK_OBSERVATION_CONTRACTION`
already supplies observation-required linear coefficient-width contraction.
The current exact affine backend and profiled cover implement parts of that
route. Four affine variables do not become known when profiled out.

September22 `PROFILE_AFFINE_COMPATIBILITY` already localizes every compatible
point in a fixed source/wedge fiber and uses a full-record affine correction
and exact dual to exclude that entire fiber. `FEATURE_PROFILE_RESIDUAL`
already shows why fitting five noisy features can lose a factor two in the
full-record residual. `NATIVE_OUTER_PROFILE` already derives the compensated
outer Schur derivative and proves a leading-order hardware/wedge continuum.
Neither profiling nor a localization-then-residual gate is new here.

The addition is an explicit transfer of the v11 full-record inverse modulus
between different candidate outer fibers, retaining its coupled five-variable
ball as32 exact linear constraints. That coupling can supply a residual cut
lost by its coordinate hull. The accompanying countermodel isolates why this
necessary-condition construction still provides no outer inverse theorem.

## 1. Anchor comparison without a truth or exact-fit premise

Let h denote the thirteen outer coordinates: six rotor settings, three
glasses, distance, gap and both beam angles. Let x=(A1,A2,A3,pX,pY), where
A_j=sin(ax_j), belong to the complete allowed seven-degree inner domain X.
Let F_S(h,x) be a selected record block sufficient for both-axis sign coverage.
Use the coordinate maximum norm. The complete record may contain additional
rows; S need not contain those rows used by a subsequent exclusion.

Choose ANY certified anchor outer fiber h0 satisfying the v11 sign condition
with margin tau>0, and any native anchor x0 in X. The anchor need not generate
the data, fit the data, or belong to the candidate outer cell H. Write d0 for
its actual distance and

    N0(x-x0)=||p-p0||_infinity+w*||A-A0||_1,
    w=d0*tau/50.

The v11 theorem gives, for every x in X,

    N0(x-x0) <= (8/3)||F_S(h0,x)-F_S(h0,x0)||_infinity.       (1)

Suppose three independently certified bounds are available:

    ||F_S(h0,x0)-Y_S||_infinity <= rho,
    ||F_S(h,x)-F_S(h0,x)||_infinity <= E,  h in H, x in X,
    ||F_S(h,x)-Y_S||_infinity <= eta                         (2)

where the last line is the tested compatibility condition. Triangle
inequality in (1) proves

    N0(x-x0) <= R=(8/3)(rho+eta+E).                         (3)

This is an implication for EVERY compatible system, including all minimizers
and boundary points; it needs no unique or continuous fitted inner point.
If there is no compatible system the implication remains valid. No data
feasibility follows from a nonempty localization set.

Only h0 requires sign coverage. The candidate cell H may include native
speed collisions, arbitrary phases, and systems whose rotor rows do not
meet that condition. Zero wedges are retained. Such a cell still needs the
uniform forward comparison in (2) over the SAME x, with all its unknown
hardware retained. Rotor-only transport supplies only a rotor-variable cell
unless a separate seven-hardware envelope is also proved. Adding the two
valid envelopes by a common intermediate fiber supplies a full13 bound.
The proof restricts wedges to the established seven-degree region; the rest
of the original wedge prior is not excluded by omission.

The bound must use d0, not an arbitrarily favorable distance from H. All
measurement, representation and evaluation errors belong in their respective
rho, eta or E. A per-axis RMS assumption is not a coordinatewise eta premise;
an RMS version must instead use the matching v11 inverse modulus and forward
transport norm. The present kernel implements the coordinate maximum case.

## 2. Preserve the coupled localization before taking intervals

Let K=X intersect {N0(x-x0)<=R}. For every sigma in {+1,-1}^3, both source
axes a and both signs epsilon, its ball inequalities are

    w*sum_j sigma_j(A_j-A0_j)+epsilon*(p_a-p0_a) <= R.       (4)

All32 are needed for an exact halfspace description. They are closed, so zero
radius, zero wedges, native endpoints and equality remain admissible. The
coordinate hull only retains |A_j-A0_j|<=R/w and |p_a-p0_a|<=R; it discards
shared error budget. The full thirteen-coordinate box H remains unchanged.

For an arbitrary linear functional a_A.A+a_p.p, the dual norm of N0 is

    N0*(a)=max(max_j |a_Aj|/w, |a_px|+|a_py|).              (5)

Indeed, the budget splits between the wedge l1 ball and the source infinity
ball, whose respective support coefficients are those two quantities.
Allocating all budget to the larger one attains the support. Thus

    a.x >= a.x0-R*N0*(a)                                  (6)

on K. The native coordinate hull independently gives the usual exact box
support; the maximum of these two lower bounds is sound. It is not asserted
to equal the exact support of the intersection. Existing LP machinery may
instead use all32 inequalities for a sharper joint support.

Suppose a source-bound signed residual (a row, or a rigorously normalized
row combination) throughout H x K has the certified affine minorant

    residual(h,x) >= c+a.x-epsilon_model.                  (7)

If the maximum lower bound from (6) and box support, plus c-epsilon_model,
is STRICTLY larger than that residual's allowed noise, no compatible system
exists anywhere in H x X. The conclusion excludes the entire original inner
fiber because (3) was a necessary condition for every compatible point.
Equality and unsuccessful lower bounds return unresolved, never feasible.
The covariance, affine dual and correlated Taylor kernels may propose (7),
but this new module neither executes them on optics nor manufactures their
source binding. Unnormalized combinations cannot reuse one row's allowance.

## 3. A joint free example that coordinate intervals miss

The control uses thirteen abstract outer variables in[-1,1], five abstract
inner variables, and400 rational affine output rows. It is not an optical
model or a synthetic optical record. In399 block rows use both-axis full
sign patterns with responses

    (1/2)[p_axis+2w*sum_j sigma_j A_j]+e(h),
    w=1/8, |e(h)|<=E=3/2048,

where e(h)=(E/13)sum h_i, so every outer coordinate affects the map. Both
axes retain every sign pattern. The anchor is zero, rho=0 and eta=3/2048.
The block inverse exceeds the lower modulus required by (1). Formula (3)
gives R=1/128. The remaining signed residual is

    3R-2w*(A1+A2+A3)-pX.

Its coupled-ball lower bound is R>eta. The coordinate hull lower bound is
-4R and misses exclusion. A point with A1=R/w, pX=R satisfies each coordinate
bound and makes that last residual zero, but violates the coupled budget.
Each original row separately can also attain its target with a different
inner point. Shared-variable localization supplies the missing exclusion.
No hardware variable was supplied from a generating truth in this example.

## 4. What cannot be inferred from inner stability

Let T be the400-row both-axis sign map whose rows are

    pX+sum sigma_j A_j  or  pY+sum sigma_j A_j.

Each axis repeats all eight sign patterns25 times. It satisfies exactly

    ||T(x)-T(x')||_infinity
      =||p-p'||_infinity+||A-A'||_1.

Choose a fixed5-by13 rational matrix B with every column nonzero and small
row sums. Define the free18-variable family

    F(h,x)=T(x+B h).                                      (8)

Every outer coordinate affects some output row. Every fixed-h inner map is
globally injective with the SAME inverse modulus. Nevertheless x=-B h stays
inside the declared inner box for every h in the outer cube and gives the
same complete400-row output. The outer profile is identically zero there.
The exact compensated derivative F_h-F_x B is zero. This is an explicit
shared-variable countermodel, not dimension subtraction and not a claimed
optical ambiguity beyond those already known in the canonical model.

Even uniqueness of a best inner residual minimizer does not follow from
inner injectivity: x mapped to(x,1), against target(0,0), has sup residual1
for every x in[-1,1], although output differences determine x exactly.
One must retain compatible fibers or certify a particular optimizing rule;
an unspecified minimizer cannot serve as a unique outer coordinate chart.

For the actual optical problem, flat-plate/zero-wedge ambiguities and the old
leading-order compensation already make a universal outer rank assumption
invalid. More generally, no positive profiled residual gap, outer Jacobian
lower bound, global uniqueness, finite200 confinement, or useful work bound
follows from the v11 inner result alone. The ideal infinite-record theorem
in `IDENTIFIABILITY_THEORY_2026_09_18.md` does not supply those finite200
constants either, and its exceptional-set hypotheses cannot be dropped.

## 4a. A genuine profile lower bound needs a global minorant

The lower bound in Section2 is only a residual bound on the eta-localized
set. It must not be reported as a lower bound on the full profile: points
outside that set can have residual between eta and that local lower bound.
A small separate helper gives a valid stronger statement when its extra
hypothesis is available.

Suppose (7) holds on the ENTIRE H x X, not just K. Write

    b=c+a.x0-epsilon_model,
    D=N0*(a),  k=(8/3)D.

For any candidate let t be its own full coordinate maximum residual. The
same proof as (3), replacing eta by t, gives N0(x-x0)<=(8/3)(rho+E+t).
Its signed residual minorant is bounded by t, so

    t >= b-k*(rho+E+t),
    t >= [b-k*(rho+E)]/(1+k).                              (9)

The denominator is strictly positive without a smallness hypothesis.
Taking the maximum with zero and the original-X box minorant lower bound
gives a lower bound for the full residual infimum over H x X. It does not
assume any unique minimizing fiber. This is an algebraic consequence of the
new anchor modulus, not a replacement for the older general affine-profile
duals or a first global residual-profile theorem.

For the free399-plus-one example, (9) gives profile lower bound3/1216,
strictly above eta=3/2048, although the original box minorant is negative.
The localized bound1/128 is larger but is NOT itself a global profile lower
bound. The separate module `seven_degree_profile_feedback_v12_2026_09_27.py`
labels the required global domain explicitly. It cannot verify that premise
from a supplied number, and it retains the same false source-binding and
existence flags. A normalized residual combination must be bounded by t;
arbitrary unnormalized combinations do not satisfy this hypothesis.

## 5. Kernel contract and remaining physical obligations

`seven_degree_outer_profile_v12_2026_09_27.py` accepts exact integer/Fraction
inputs for13 outer intervals, five inner intervals and both anchors, plus
d0,tau,rho,eta,E. Floats, Boolean numerals, reversed boxes, nonpositive
distance/sign margins, negative error budgets and infeasible inner anchors
are rejected. It constructs (3)-(4) and the signed residual gate (5)-(7).
Replay reconstructs from caller-owned context and checks tagged canonical
digests; changing reported provenance flags, numbers or input associations
does not pass. All successful certificates retain
`source_binding_verified=False` and `physical_existence_proved=False`.

Before an optical exclusion one still needs: a certified native sign-design
anchor and its actual distance; an anchor residual against actual observations;
whole-cell transport over all retained inner/hardware coordinates; a correctly
normalized, source-bound full-record residual minorant; and strict comparison
with the declared allowance. The new seven-degree rotor/hardware transport
proofs can provide the second-fiber comparison, but none of these numerical
optical premises is evaluated here. Large E may leave K essentially equal to
X, and source verification alone does not make its bound computationally useful.
Outer covering, exceptional branches, original-prior coverage, strict physical
membership and useful global cost remain separate obligations.

The source-hashed controls exercise the coupled exclusion, exact dual supports,
all18 retained coordinates, positive-gap/equality distinctions, corrupted
replay, global-minorant feedback, the compensated400-row family and nonunique
minimax inner fits.
