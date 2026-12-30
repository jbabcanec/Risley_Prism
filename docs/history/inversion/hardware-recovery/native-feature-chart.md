> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NATIVE_FEATURE_CHART_2026_09_22.md)

# A global direct-data feature chart for the physical model

The five quantities used here are computed directly from the200 native
samples. They are **not** assumed to be the flat Taylor coefficients.
Higher-order optical terms remain functions of the same physical hardware.

For each fixed choice of the seven free hardware coordinates

`h=(n1,n2,n3,d,g,tx,ty)`,

this constructs a unique feasible five-feature candidate from arbitrary
observed features. The proof covers the full original glass, distance,
gap, source, and beam-angle ranges, with signed wedge sines
`|Ai|<=1/80` (about0.716 degrees), including zero wedges. It uses a broad
absolute-speed separation condition stated below. The seven free hardware
coordinates are not themselves found by this theorem, and a full-record
match is not claimed.

Implementation and checks:

- `risley_lattice/native_feature_chart.py` gives exact sampling, noise,
  diameter and finite-iteration constants.
- `risley_lattice/direct_feature_contraction.py` and its saved complete
  parameter-box covers prove the physical remainder derivative bounds.
- `risley_lattice/projected_feature_chart.py` gives the finite exact
  projection and an enclosed-coefficient physical projection with a
  certified per-input error.
- `experiments/native_feature_chart_control.py` composes the stable
  `direct_feature_a160_final.json` and `direct_feature_a80_final.json`
  reports. Output is
  `experiments/results/constructive_turbo_2026_09_22/native_feature_chart.json`.

No optical record or inverse iteration was generated, read, fitted or
executed by these controls. The exact physical-map theorem and finite
execution error obligations are distinguished below.

## 1. Five direct native features

Fix a candidate rotor tuple, including its phases, and let `u_i(j)` and
`v_i(j)` be its cosine and sine coordinates at `t_j=j/20`. Independently
fit the real four-column designs

`X: [1,u1,u2,u3]`, and `Y: [1,v1,v2,v3]`

to the two native record axes. Retain

`b=(fitted_constant_X,fitted_constant_Y,fitted_linear_X1,...,fitted_linear_X3)`.

This defines a linear feature operator `P` on the actual data. It does not
claim that the fitted constants or linears equal Taylor coefficients.
They contain physical higher-order corrections, which the iteration below
computes from the candidate hardware.

Use normalized real columns `1,sqrt(2)u_i` or `1,sqrt(2)v_i` and the native
RMS norm. Suppose the candidate speeds satisfy

`min |N_i| >= .2995`, `max |N_i| <=3.5005`,
`||N_i|-|N_j|| >= .499 Hz`.

All phases are allowed. This contains component errors at most `.0005 Hz`
about the broad class with corresponding bounds `.3`, `3.5`, and `.5`.
Ordinary signed-speed separation alone is insufficient, because `N1=-N2`
can make their cosine columns coincide.

### Exact sampling lower bound .72

Sort absolute speeds `a1<a2<a3`. For the normalized complex design with
columns at `0,-a1,-a2,-a3,+a1,+a2,+a3`, finite Dirichlet sums bound all
off-diagonal Gram entries. The reciprocal-sine integer caps are:

- DC to `a1,a2,a3`: `22,8,5`;
- same-sign adjacent pairs:13; same-sign outer pair:7;
- opposite-sign sums: the symmetric three-by-three cap matrix with rows
  `(11,6,5)`, `(6,5,4)`, `(5,4,3)`.

Divide these caps by200. Exact interval trigonometry verifies all ten
separation inequalities. Every relevant difference is below10Hz, where
the sine lower-bound argument is monotone. For the resulting nonnegative
comparison matrix H, exact rational LDL verifies `.28 I-H>0`. The
smallest LDL pivot is `1355116727/233512770400>0`.

For any complex vector z, the absolute Gram error quadratic form is at
most `|z|^T H |z|`. Thus the complex normalized Gram is greater than `.72I`.
The normalized cosine/sine designs are restrictions through isometries
that combine disjoint positive/negative pairs, with arbitrary phases.
Both real four-column normalized Grams therefore exceed `.72I`.

Consequently a fitted constant row has RMS operator norm at most
`1/sqrt(.72)`, and a fitted linear row at most `sqrt(2/.72)`. Crucially,
the **entire X four-feature vector** has norm at most `sqrt(2/.72)`;
the three linear-row bounds need not be added separately. Y contributes
only its constant row. For per-axis native error at most eta, the retained
five-feature error has norm at most

\[
 E=\sqrt{3/.72}\,\eta<2.041242\,\eta.
\]

## 2. Exact flat-feature coordinates for the physical family

Let `z=(Cx,Cy,lx1,lx2,lx3)` denote the actual flat Taylor constants and
linears of a physical system. These are internal coordinates, not measured
inputs. The global formulas in `OBSERVABLE_HARDWARE_ROUTE_2026_09_22.md`
give, at fixed h,

\[
 p_a=C_a-o_a(h),\qquad
 A_i=l_{xi}/G_{xi}(C_x;h),\qquad G_{xi}\ge160/13.
\]

Each `Gxi` is affine in `Cx`. The exact physical feature domain is

\[
 K_h=\{C_a\in[o_a-5,o_a+5],\quad
 |l_{xi}|\le a\,G_{xi}(C_x;h)\},\qquad a=1/80
\]

(or `a=1/160` in the stronger smaller-wedge certificate). This is a compact
convex polytope, including all source/wedge endpoints and zero wedges.
For every point in this polytope the inverse chart is well-defined and
returns native source/wedge values. The fixed free h must itself satisfy
its glass, geometry and exact native beam constraints.

Let `P1_h(z)` be the constant-plus-linear physical Taylor polynomial,
evaluated at the same candidate rotors. Then

\[
 \boxed{P P1_h(z)=z}.
\]

This identity holds because both four-column regressions exactly recover
their own constant/linear model. The Y linears are allowed to differ from
the X linears and are not silently discarded from the physical model.

Write the exact remainder as `R_h(z)=F_h(z)-P1_h(z)` and define

\[
 \delta_h(z)=P R_h(z),\qquad \Phi_h(z)=P F_h(z)=z+\delta_h(z).
\]

The fitted data features are thus compared with a fully physical nonlinear
map. No unrestricted degree6/8 coefficient fit appears in this definition.

## 3. Full-prior physical contraction

The exact feature-coordinate chain rule is

\[
 R_{l_{xi}}=R_{A_i}/G_{xi},\quad R_{C_y}=R_{p_y},
\]

\[
 R_{C_x}=R_{p_x}+\sum_i R_{A_i}
 \frac{A_i(k_{xi}-1)t_x}{k_{xi}G_{xi}}.
\]

In particular a change of X source coordinate also changes the common
wedges, and hence the Y remainder. This coupling is included.

If `r_xj,r_yj` bound the remainder's native RMS derivatives in the five
feature directions, the collective extraction estimate gives

\[
 \|D\delta_h\|_2^2\le
 \frac{2\sum_j r_{xj}^2+\sum_j r_{yj}^2}{.72}.
\]

The linked physical-box certificate bounds these derivatives using exact
dyadic interval AD and the degree-one Taylor remainder of the full optical
formula. It covers every rotor state in `[-1,1]^3`, every signed wedge in
the declared wedge box, sources in `[-5,5]`, both beam angles independently
through `[-25,25] degrees`, and the full original glass/distance/gap ranges.
Geometry subdivisions and beam partitions are interval covers, not
physical observation trials or a search over unknown hardware values.

The stable complete covers prove

- `a=1/160`: `Lip(delta_h)<=.652224270142`;
- `a=1/80`: `Lip(delta_h)<=.948900192137`.

These bounds hold for **every** fixed h in the declared free-hardware
domain. Since `K_h` is convex, the derivative bounds imply the stated
global Lipschitz constants. They also prove

\[
 \|\Phi_h(z)-\Phi_h(z')\|_2\ge(1-q)\|z-z'\|_2,
\]

so the five-feature map is injective at fixed h throughout its physical
domain. This is not a global uniqueness result for the full hardware.

## 4. Data-derived projected inverse, without an initializer

For the actual fitted data vector b, iterate

\[
 z_{j+1}=\Pi_{K_h}\{b-\delta_h(z_j)\}.
\]

Start at any explicitly computed feasible point, for example
`z0=Proj_Kh(b)`. Projection onto a closed convex set is nonexpansive in its
Hilbert norm. Hence this is a contraction with constant q and maps `K_h`
into itself. It has exactly one projected fixed point for **every** data
vector b and every admissible fixed h. No true feature values or nearby
initial guess for the five recovered coordinates are supplied to this inner
iteration. The seven free coordinates, including both beams, remain inputs.

If b is exactly in `Phi_h(K_h)`, the fixed point is its unique physical
feature inverse. Otherwise the projected fixed point still exists but
need not satisfy `Phi_h(z)=b`. Projection is not an existence certificate
for arbitrary noisy feature equations.

The projection is concrete and finite. At fixed `Cx=c`, `Cy` and all
three linears clip explicitly to their intervals. The remaining scalar
objective has at most three hinge breakpoints and at most four quadratic
pieces. Each constrained stationary candidate is an explicit field
formula. The rational kernel checks its final variational inequality on
all32 polytope vertices independently of the candidate calculation.

For real physical gains, `physical_feature_domain_enclosures` gives
outward dyadic enclosures. `project_enclosed_five_features` projects onto a
rational inner polytope, returns a point that is physical for every
enclosed gain/domain, and bounds the distance to the exact projection.
That **per-input** bound must meet the update error allowance; no generic
QP convergence or silently exact floating projection is assumed.

For weighted use, the scales w in `native_feature_chart.py` mean
`||z||_w=||z/w||_2`. The projection kernel's quadratic weights must then be
`1/w_j^2`. The current composed certificate uses all weights equal to one.

## 5. Finite error, source affinity, and execution scope

If every approximate update remains in `K_h` and is within mu of the exact
projected update, then after J steps

\[
 \|\widehat z_J-\bar z\|\le q^J D+
 \frac{1-q^J}{1-q}\,\mu,
\]

where D is the diameter of `K_h` and `bar z` its exact projected fixed
point. The global gain bound `G_i<300` gives
`D<=sqrt(200+3(600a)^2)`. Starting at an arbitrary feasible point is enough.

At J=512 and accepted per-step error `mu<=1e-12`, the composed bounds are
below `2.876e-12` for `a=1/160` and `6.129e-11` for `a=1/80`. These are
finite **conditional execution bounds**, not claims that the optical
updates have run. The physical remainder evaluator still needs to be
called and its feature/evaluation error certified on each implementation
path. The enclosed-gain/projection portion is implemented separately.

If data at the same fixed rotors satisfy `y=F_h(z*)+e`, `z* in K_h`, and
the extracted error is bounded by E, nonexpansiveness gives

\[
 \|\bar z-z^*\|\le E/(1-q).
\]

At per-axis input error `eta=1e-5`, the finite feature-coordinate bounds
including the preceding512-step error are `.000058694193` and `.000399461731`
for `a=1/160` and `a=1/80`, respectively. These are **not** errors in the
remaining glass/distance/gap/beam variables and are not full-scan residuals.

Source affinity can additionally be retained exactly: each axis's full
physical output is affine in its own source position. Its fitted-DC source
coefficient is `1+P_DC dR/dp`, because `P_DC` annihilates the rotor-linear
source terms of P1. The linked interval derivative bounds certify that this
coefficient remains positive, so each source can be eliminated by one
scalar affine division when the other variables are fixed. Source prior
membership still has to be enforced. The projected five-coordinate proof
above already includes it without requiring a separate three-variable
contraction assertion.

If an update uses the degree8 physical polynomial instead of the exact
optical remainder, its Taylor tail must be counted in mu. A supplied
per-axis tail `5.817e-8` contributes at most
`sqrt(3/.72)*5.817e-8` per update. The control reports this separate surrogate
iteration bound. The `1e-12` execution allowance does not silently absorb
a much larger polynomial truncation error.

## 6. What is still required

This is a genuine seven-free-hardware-variable profile built from native
data. It does not choose those seven variables or prove that the resulting
full optical record matches the observation. Fixing least-squares features
also does not preserve the exact noisy minimax optimum automatically.
For eta-optimal feasibility one may retain bounded feature slack
`s=-P e` in the inner problem, or directly certify the returned full-record
residual; neither step is supplied by this theorem.

The candidate rotors in P and F must agree. Certified uncertainty in the
unknown rotors must remain in an outer candidate search or enter an
explicit record-error budget. The feature theorem does not grant knowledge
of the true rotors and does not transplant a fixed-rotor certificate to
them without a bound. It likewise does not extend the absolute-speed
separation condition to collision cases.

The separate exact flat-coefficient five/four-variable inverses remain
useful algebra, but they are not silently substituted for this native
seven-variable profile. Global uniqueness remains deferred; the remaining
objective is to find and certify one compatible physical explanation.
