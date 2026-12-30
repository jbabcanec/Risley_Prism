> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILE_AFFINE_COMPATIBILITY_2026_09_22.md)

# Full-record affine correction after source-first localization

This is a fixed-fiber construction. Fix the seven remaining hardware
coordinates `(n1,n2,n3,d,g,sigma_x,sigma_y)` and all rotor speeds/phases.
The inner unknowns are the three wedge sines and the two source positions,
`x=(A1,A2,A3,px,py)`. The construction either excludes this whole physical
fiber at the input tolerance or returns a physical inner candidate at a
slightly larger, explicit full-record tolerance. It does not select the
remaining hardware or rotors, prove global uniqueness, or report an
executed optical inversion.

At input error `eta=1e-5`, the bound below is

```
maximum of all 400 coordinate residuals < 1.046e-5.
```

It removes the exact factor-two obstruction to fixing five noisy features
by permitting an additional full-record correction. It does not claim an
output residual at most the original `eta`.

## 1. Uniform localization, including physical boundaries

Use the source-first rectangle-projected contraction at the fixed fiber.
Its three coordinates are `v_i=Gxi(0) A_i`; the two source positions are
clipped affine readouts. The feasible set is the entire wedge rectangle,
not a neighborhood of a known solution. The existing full-hardware cover,
128 feasible updates with error at most `1e-12` per update, and source
readout error at most `1e-12` supply a physical center `c` such that

```
|A_i-c_i| < 7e-6,       |p_axis-c_axis| < 7e-5                 (1)
```

for **every** physical point in this fiber satisfying
`max_k,axis |F_axis(x,t_k)-y_axis,k| <= eta`. No generating point is needed
to formulate this implication. For any such point independently, apply the
same uniform data-perturbation contraction comparison and the same clipped
source readout bounds. The center depends on the observations and fixed
fiber, and is the same in every comparison.

The norm implication is essential: the assumed error is coordinatewise
`l_infinity` over the complete record. It implies RMS error at most `eta`
on each axis, as used by the source-first proof. An RMS-only input bound
would not imply minimax LP feasibility at this `eta`.

The saved bounds used here are in `native_source_first_chart.json` and
`source_first_readout.json`. They cover the full native glass, distance,
gap and source ranges, both native beam-angle ranges `[-25,25]` degrees,
and `|A_i|<=1/80`. The separate Taylor and arithmetic calculations enclose
those beam sines in `[-.43,.43]`; the localization cover itself is for the
native beam range. The sampling proof uses 200 ideal samples `t_k=k/20`,
absolute speeds between `.2995` and `3.5005`, and distinct absolute-speed
separation at least `.499 Hz`, with arbitrary phases. Final native rotor
membership is a separate gate: speeds at most `3.5` in magnitude and the
native phase sector, with exact full-turn equivalence allowed. The wider
sampling box is an analysis enclosure, not a widened native prior.

Let `K0=[-1/80,1/80]^3 x [-5,5]^2`. Every profile output must belong to
`K0`, including approximate updates and clipped source readouts. Define

```
B = { d : c+d in K0, |d_Ai|<=7e-6, |d_px|,|d_py|<=7e-5 }.
```

This is a nonempty rational box for a feasible rational center; zero is in
it. All compatible fiber points lie in `c+B` by (1). Every segment from
`c` to `c+d`, `d in B`, stays in the certified physical box. The LP must
use this intersection, including asymmetric clipping at native endpoints.

## 2. A uniform affine remainder with physical correlations

Write `f=F(c)` and let `J` contain the five physical inner derivatives at
the same center and fixed hardware/rotors. `profile_affine_remainder.py`
uses an interval formal series with coefficients

```
x_j(s) = base_j + direction_j*s,
```

where the base ranges over the full physical box and each direction ranges
over its localization radius. Its degree-two output coefficient is
`D^2 F(base)[direction,direction]/2`. It therefore gives the integral
first-order Taylor bound directly, without another factorial:

```
||F(c+d)-f-Jd||_infinity <= R,        d in B,
R <= 2.241659172045633e-7.                                  (2)
```

All rotor states are enclosed simultaneously in `[-1,1]` and held fixed
along each correction segment. The minimum named physical branch margin
is greater than `.7697`. Every non-inner direction is zero. The exact
source-only directional remainder is zero, as required by source
affinity. Mixed wedge/source effects are retained in (2).

The independent audit checked the factorial and intermediate-point
argument. The control verifies nonoptical polynomial, reciprocal and
radical coefficients, the exact zero-direction and source-only results,
and the broad interval bound. No optical record is generated or read.

Let rational enclosures produce `fhat,Jhat`. Throughout `B`, charge

```
||(fhat+Jhat d)-(f+Jd)||_infinity <= alpha
alpha <= epsilon_f + sum_j epsilon_Jj * radius_j.           (3)
```

`profile_affine_arithmetic.json` gives the uniform bound
`alpha < 5.684695e-54` at 192 fractional bits for these radii. This is an
arithmetic width certificate; using its kernels on a future record must
still satisfy their input and branch gates. The source-first update
arithmetic gates in Section 1 are separate.

## 3. The complete record LP and its exact certificate

Set `b=y-fhat`, `A=Jhat`, retaining **all 400 coordinate rows**. Solve

```
minimize ||b-A d||_infinity,     d in B.                    (4)
```

Only five original physical coordinates are adjusted. Thus (4) permits
the noisy feature coordinates to move while preserving their physical
correlations. There is no feature-noise grid, assumed interior solution,
or unconstrained polynomial coefficient fit.

The optimizer only proposes. `certify_affine_minimax` clips its rational
step exactly to `B`, computes the exact primal residual `U`, normalizes a
dual proposal `lambda` to `||lambda||_1<=1`, and computes

```
h=A^T lambda,
L=max(0, lambda^T b - sum_j max(B_j.lower*h_j,B_j.upper*h_j)).
```

Then `L <= optimum(4) <= U`, independent of the optimizer's status,
conditioning, rank, or feasibility tolerance. The acceptance gate is
`U-L<=delta`, here `delta=1e-8`. A failed proposal remains unresolved;
it is not evidence of physical impossibility. Exact rational LP solution
also gives a finite mathematical fallback: the feasible wedge/source box
is compact, a finite cap is obtained from any feasible step, and the
resulting rational bounded LP admits finite basis enumeration. This is
an existence/termination observation, not a practical runtime bound or
an implemented exhaustive physical search.

## 4. Candidate-or-exclusion theorem without a truth premise

Put `epsilon=R+alpha` and `T=eta+epsilon`. Every eta-compatible point in
the fiber lies in the localized box. By (2)-(3), its affine residual is at
most `T`. Consequently:

* If `L>T`, the **whole physical inner fiber** contains no eta-compatible
  point. This conclusion uses the uniform localization implication; the
  local affine lower bound alone would exclude only the small box.
* Otherwise, if `U-L<=delta`, then `U<=T+delta`. The certified candidate
  has true full-record residual at most `eta+2R+2alpha+delta`.

The alternatives hold even when the chosen free hardware and rotors are
wrong. They require no presumption that the observed record has a
compatible point. A stronger primal proposal may certify the candidate
without passing the gap gate; a useful dual may exclude without it.
The generic gate reports unresolved if neither succeeds.

Final rational native-angle conversion must preserve native membership
and change the full record by at most `rho_out`. The independent
full-prior output certificate has

```
rho_out < 1.893599e-26.
```

The clipped inverse-sine interval outputs remain in the native angle
prior, including endpoints; the complete rotor and non-angle membership
checks still apply. Subsequent unvalidated binary64 conversion is outside
this bound. The exact sine-coordinate LP candidate belongs to the queried
fiber. Rounding the beam angles may move the final native output slightly
outside that exact fiber; it remains physically native and the complete
record change is charged in `rho_out`. With the actual rational certificate values,

```
eta + 2R + 2alpha + delta + rho_out
  = 1.045833183440913e-5   (display rounded)
  < 1.04584e-5 < 1.046e-5.                                (5)
```

The returned candidate may differ from the profile center by the whole
localization radius, so (1) is not its error to a compatible truth. A
triangle comparison would use up to twice those radii. Neither (5) nor
the exclusion alternative is a native-hardware uniqueness statement.

## 5. Exact elimination of the two sources from the affine LP

For a fixed wedge step `u in R^3`, one axis of the affine residual has
rows `w_i(u)-s_i v`, where `w_i=b_i-a_i dot u`, the source step belongs to
`[lo,hi]`, and the fixed affine source slopes satisfy `s_i>0`. Positivity
holds for the exact physical source derivative: at each prism,

```
(1-face_slope*outgoing_tangent)/(1-face_slope*glass_tangent)
  = R*B/(outgoing_vertical*T) > 0,
```

where `B` is the positive glass vertical component, `T` the positive
internal normal component, and `R` the positive exit normal component.
The total source derivative is the product of these positive factors.
A rational affine enclosure used for this optional reduction must retain
positive chosen source slopes and the exact own-axis block structure;
its coefficient error remains charged in (3).

Feasibility at a residual cap `t` is exactly the nonempty intersection

```
[lo,hi] intersect_i [(w_i-t)/s_i,(w_i+t)/s_i].
```

Comparison of every lower endpoint with every upper endpoint proves

```
min_{v in [lo,hi]} max_i |w_i-s_i v|
 = max(0,
       max_i (w_i-s_i hi),
       max_i (s_i lo-w_i),
       max_{i<j} |s_j w_i-s_i w_j|/(s_i+s_j)).              (6)
```

The maximum over the two axes is a maximum of affine functions of `u`.
Thus (4) is exactly a **four-variable LP**: three wedge corrections and
the common residual cap. The two sources are recovered by intersecting
the displayed intervals and choosing any point in each intersection.
This statement uses fixed affine slopes. Wedge-dependent source slopes
in the full nonlinear model do not themselves give a convex objective.

The endpoint planes have original residual duals `+e_i` and `-e_i`.
A pair plane has dual entries
`lambda_i=s_j/(s_i+s_j)`, `lambda_j=-s_i/(s_i+s_j)`; the opposite plane
negates both. Each has l1 norm one and exactly accounts for source-box
support. The reduced LP's dual proposal therefore maps to an original
400-row dual, which is certified again using the original five-variable
primal and support-function formula. Numerical dual correctness is never
assumed.

For two axes of 200 samples, (6) has 80,401 planes, versus 800 residual
inequalities in the original LP. The reduction removes source variables
and proves no source grid is needed; it is not a claim of lower runtime.
Either formulation gives the same physical gate.

The source-elimination proof received an independent algebra audit by
`harmonic_physical_init`. The parent and `practical_bound_route` separately
audited the module and control: localization implication, exact box
clipping, source planes and sparse duals, gap dichotomy, and the shared
physical/arithmetic domains passed. The control asserts equality of the
localization radii and both saved affine radius vectors, equality of the
two axis noise caps, and reuse of the same finite wedge-error certificate
in the source readout.
Nonoptical controls cover exact pairwise optima, native source boundaries,
collapsed source intervals, infeasible caps, a coupled rational example,
the separate four- and five-variable exact primal/dual certificates, and
every reduced plane's original source-support dual. A 400-row affine
control checks candidate, exclusion and unresolved outcomes, clipping,
and rejection of an infeasible center.

## Files and remaining work

* `risley_lattice/profile_affine_compatibility.py`: exact physical-box and
  affine certificate gates; optional exact source elimination and numerical
  reduced LP proposals checked by the original exact certificate.
* `experiments/profile_affine_compatibility_control.py` and
  `experiments/results/constructive_turbo_2026_09_22/profile_affine_compatibility.json`:
  nonoptical controls and a hash-checked composition of localization,
  Taylor, affine arithmetic and native-output certificates.
* `profile_affine_remainder.py` and `profile_affine_arithmetic.py` supply
  the independently checked uniform physical and arithmetic obligations.

The remaining outer seven-hardware-plus-rotor search is open. Feasible
source-first execution, valid full-record affine inputs, an accepted exact
LP certificate, and final native output gates must be executed for a real
record before reporting a physical candidate. No optical arrays, fitting
campaigns, or recovery timings were used to establish this result.
