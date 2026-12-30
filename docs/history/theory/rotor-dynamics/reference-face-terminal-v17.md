> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REFERENCE_FACE_TERMINAL_V17_2026_09_27.md)

# Whole-cell terminal reference comparisons with shared affine hardware

This is a new composition of the output-conditioned terminal derivative with
the original four-coordinate affine fiber. It gives a **threshold-only**
necessary condition for a complete nonlinear cell. It never freezes the
upstream state, substitutes a midpoint inverse, or treats a fixed-fiber
diameter as a whole-cell diameter. The generic executable kernel checks
exact rational algebra; optical source and enclosure provenance remain
unverified. No optical value, target, state, rotor, or expression was evaluated.

## 1. Prior results and the new step

`REGULAR_OPTICAL_BOUNDS_2026_09_17.md` and
`T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md` already give the scalar terminal
inverse, its guarded quartic, interval fibers and rotor consequences.
`T5_ROTOR_ORDERING_VERDICT_2026_09_18.md` already discusses finite sample
ordering and quantitative differences. The v14 corner construction and
`JOINT_CORNER_WEIGHTS_V15_2026_09_27.md` already retain the common four affine
unknowns at all sixteen corners. `MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md`
already charges one deterministic RMS budget to an aggregate row functional.

The new step here is a one-sided **original-output residual** comparison to
a reference terminal face. Its derivative floor can remain affine in the
unknown distance, so the full reference minorant retains the original affine
fiber. Collecting the weighted row expressions before enclosure retains
cross-row nonlinear cancellations too. Unlike inversion to a reference root,
this construction requires no root existence or inverse-center approximation.
It also provides a guard-only order test when the reference lies outside the
output band. Neither step proves optical realizability of the relaxation.

## 2. A reference-face lemma, including references outside the band

Fix one row's upstream state and the geometry as unknown arguments. The
terminal response \(F(s)\) is continuously differentiable on a connected
strictly admissible face interval \(J\). Candidate \(s\) and reference
\(s_0\) must both belong to this same interval. On the full native terminal
eighteen-degree prior, the frozen v16 theorem states

\[
 F_s\ge a d-b|F|>0\quad\hbox{if }|F|<(a/b)d,
 \qquad (a,b)=(3/11,2/11).                                      \tag{1}
\]

For terminal fifteen degrees the valid pair is
\((a,b)=(3057/11000,1791/11000)\). There is no assumption that all upstream
coordinates are known or that they have a uniform positive critical margin.
All original strict guards and the selected terminal prior are obligations.

Let \(W(d)\ge0\) be either a constant or \(w d\), and suppose
\(\mu(d)=ad-bW(d)>0\). The clipped function
\(\max(-W,\min(W,F(s)))\) is nondecreasing on \(J\): on every compact
subinterval it is absolutely continuous, with nonnegative derivative almost
everywhere. The derivative is positive wherever the unclipped output is in
the band. Consequently:

* If \(F(s_0),F(s)\in[-W,W]\), their connecting segment stays in that band,
  and with \(\delta=s-s_0\), \(\sigma\delta\ge0\),
  \[
   \sigma(F(s)-y)\ge\sigma(F(s_0)-y)+\mu(d)\sigma\delta.          \tag{2}
  \]
  Both closed sign branches contain \(\delta=0\); no division is used.
* Let \([\ell,h]\subset[-W,W]\). If \(F(s_0)>h\) and \(\delta\ge0\),
  no candidate can have \(F(s)\in[\ell,h]\). The reflected statement is
  \(F(s_0)<\ell,\delta\le0\). These tests do **not** require the reference
  to lie in \([-W,W]\).
* Equality \(F(s_0)=h\) also excludes when \(\delta>0\), and similarly
  \(F(s_0)=\ell,\delta<0\). If both equalities hold, the candidate survives.
  A strict derivative at the in-band level rules out an interval of equality.

This is an upward-crossing statement. It does not assert that the original
response is globally monotone outside the band. A reference on the opposite
side of the allowed interval, moving inward, gives no guard-only exclusion.
Missing connected-domain or reference-admissibility proofs return unresolved.

## 3. Whole-cell affine and noise formulation

Keep every nonlinear coordinate \(q\) in a box \(Q\), and the four common
affine coordinates
\(Z=(d,g,p_x,p_y)\in\mathcal Z\), with \(d_->0\). For each selected
distinct original row \(r=(\mathrm{axis},k)\), suppose

\[
 F_{0r}(q,Z)=\beta_r(q)+\sum_{j=0}^3 A_{rj}(q)Z_j,
 \qquad \delta_r=\delta_r(q).                                  \tag{3}
\]

This exact affinity is an original-model identity, not an assertion that its
coefficient functions are polynomials. The executable representation uses
polynomial approximants plus uniform rational remainder intervals for these
five coefficient functions and \(\delta_r\), all on the same \(Q\).
In particular \(\delta_r\) is one shared function of \(q\), independent of
\(Z\); its remainder encloses that same function at every affine corner.
Choosing a different face increment separately at each corner would not
establish the affinity asserted in (5). Coefficient remainders likewise
enclose shared coefficient functions of \(q\), not arbitrary functions of
\(Z\).
Remainders and the source identities must be independently proved by a future
source adapter. They must hold pointwise throughout the cell, not just at a
center. Actual coefficient errors may be correlated; replacing them by
independent intervals only weakens this necessary bound.

Let the separate per-axis deterministic RMS allowances be \(\eta_x,\eta_y\)
over the **original** \(N\) samples. Compatibility implies the coordinate
allowance \(|F_r-y_r|\le\sqrt N\eta_{\mathrm{axis}(r)}\). Require

\[
 |y_r|+\sqrt N\eta_{\mathrm{axis}(r)}\le W_r(d_-),
 \qquad \mu_r(d_-)>0.                                         \tag{4}
\]

The code checks (4) exactly by signed squaring. An arbitrary rational row
allowance is not silently substituted for the shared RMS allowance.
Reference in-band membership may be proved on all \(Q\times\mathcal Z\)
by corner enclosures, **or only on its compatible subset** by a separately
declared source theorem. The latter does not produce an unconditional bound.
The anticipated automatic flat-reference theorem with \(W=13d/8\) fits this
interface; the arithmetic identity for its fifteen-degree derivative floor is
\(\mu(d)=1173d/88000\). This note does not prove that automatic premise.

For fixed nonnegative rational weights \(t_r\) and certified closed branches
\(\sigma_r\delta_r\ge0\), define

\[
 B(q,Z)=\sum_r t_r\{\sigma_r(F_{0r}-y_r)
                   +\mu_r(d)\sigma_r\delta_r\}.                \tag{5}
\]

It is affine in the **same** four coordinates \(Z\). At every compatible
point, (2) and the two separate Cauchy--Schwarz inequalities give

\[
 B(q,Z)\le
 \sqrt{B_x}+\sqrt{B_y},\qquad
 B_a=N\eta_a^2\sum_{r:\mathrm{axis}(r)=a}t_r^2.                 \tag{6}
\]

Rows cannot be duplicated: doing so and charging their weights separately
would understate noise. Zero weights are harmless; a row without the needed
minorant guards cannot carry a positive weight. Coordinates not occurring in
an expression remain in the source cell. Collisions, zero wedges, zero face
increments, singleton affine coordinates and boundary equality are retained.

For every fixed \(q\), the minimum of (5) over \(\mathcal Z\) is attained
at one of its sixteen corners, including repeated corners at singleton
coordinates. The kernel first combines the exact polynomial parts of all
rows at a corner, then encloses the collected polynomial over \(Q\), and
adds each remainder once with its signed coefficient. A lower bound \(L\)
valid at all sixteen corners is thus valid on the **whole cell**, even when
the reference-band premise was needed only at compatible points.

The strict gate is \(L>\sqrt{B_x}+\sqrt{B_y}\). Exactly, it requires
\(L>0\), \(T=L^2-B_x-B_y>0\), and \(T^2>4B_xB_y\). Equality survives.
Pooling the two budgets as if both axes shared a single RMS budget is not
used. The signs, weights, row ordering, original sample count, boxes,
approximants, remainders, thresholds, caps and caller context are all replay
bound. A foreign or modified certificate is rejected.

## 4. What the executable result proves

`reference_face_terminal_v17_2026_09_27.py` exposes
`reference_face_certificate` and its reconstruction verifier. Its hypotheses
are explicit Boolean declarations, not optical proof objects. Missing or
false domain/enclosure declarations prevent every affected gate. Outputs
always state `source_binding_verified=False`,
`enclosure_provenance_verified=False`, and
`physical_guard_provenance_verified=False`. The only successful status is
`conditional_threshold_exclusion`; it is never physical feasibility,
unconditional residual control or full18 recovery.

The whole-cell polynomial range uses rational monomial intervals with exact
even powers and collection of repeated terms. It imports no optical graph or
evaluator. Resource failures preserve the cell as unresolved. Degree/term/row
caps limit accepted representations; they are not claimed to bound all replay
CPU work. This generic checker is not integrated into the frozen cover driver.

Threshold-only matters. Consider a free continuously differentiable scalar
response equal to \(s\) for \(|s|\le1\) and \(2-1/s\) for \(s\ge1\),
with its odd reflection for \(s\le-1\). Its derivative is at least one
inside the output band \([-1,1]\). Yet between reference zero and \(s=3\),
the output change is \(5/3<3\). Thus the in-band minorant cannot be reused
as a global lower residual or fed unconditionally to profile feedback.

## 5. A concrete generic strengthening and remaining work

The control retains all fourteen free nonlinear variables and the native-size
four-coordinate box \([50,200]\times[2,15]\times[-5,5]^2\), as a **free
nonoptical fixture**. Its two rows have common reference

\[
 F_0=p_x+p_y/5+gq_0^2+dq_0/100,\qquad q_0\in[-1,1],
\]

and face increments \(\pm1/10\), signs \(\pm1\), equal generic target
values 2, \(W=25\), weights one, \(N=200\), and \(\eta_x=1/20\).
Reference values lie in \([-8,23]\); both individual row minima are
nonpositive. Combining their expressions cancels **all** reference hardware
and nonlinear terms, giving

\[
 B=\frac{3d-50}{55}\ge\frac{20}{11}>1
       =\sqrt{200(1/20)^2(1^2+1^2)}.                            \tag{7}
\]

Reference-only aggregation gives zero. Independent row minimization gives no
positive lower bound. The response slope information and shared-row
cancellation together exclude the generic fixture. It does not instantiate an
optical scan. A free response \(F(s)=F_0+(3d/11)s\) provides an independent
family obeying the derivative premise, for checking the comparison where its
endpoint outputs are in-band.

The missing physical step is whole-cell, source-checked reference coefficient
and increment enclosures, or an equivalent collected-expression enclosure.
The flat reference removes terminal-rotor dependence from \(F_0\) and keeps
the last rotor in \(\delta\), but it does not remove unknown upstream
hardware or prove that these enclosures will be narrow enough. The two-sector
paired-axis energy specialization is a separate v17 theorem, not a conclusion
of this generic kernel. No actual optical cell has been excluded here.
