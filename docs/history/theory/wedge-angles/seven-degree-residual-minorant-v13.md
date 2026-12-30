> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESIDUAL_MINORANT_V13_2026_09_27.md)

# A source-bound whole-cell residual minorant in five physical coordinates

This component supplies the missing **actual-equation provenance** for a
candidate affine residual minorant used by the v12 feedback inequality. It
does not demonstrate a useful optical minorant, exclude an actual optical
cell, or solve the thirteen-outer-coordinate search. All actual optical work
in the controls is symbolic compilation. No observation values, optical
states, optical arithmetic/derivative boxes or inverse trials are evaluated.

The old fourteen-nonlinear/four-affine profiling split is credited to
`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md`,
`ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md`, the native outer/profile notes,
and the existing affine compatibility machinery. The v12 localization and
feedback inequality are also reused without modification. The new step is
an original-equation signed residual program in **physical sine coordinates**,
followed by a Taylor expansion that fixes only its five inner coordinates
and leaves all thirteen outer coordinates as intervals.

## 1. Actual source and coordinates

`seven_degree_residual_minorant_v13_2026_09_27.py` freshly invokes the frozen
`compile_seven_degree_coefficients` on the caller's actual
`ReducedTransferGraph`. That compiler checks the recognized canonical source,
all eighteen transformed priors, actual output indices, sample grid, original
physical prism order, all original constraints and declared additional
restrictions. Its exact output identity is

\[
 F_{k,a}=\beta_{k,a}+T_{k,a}d_W+J_{k,a}\,gap
                   +K_{k,a,x}\,p_x+K_{k,a,y}\,p_y.
\]

The new compiler translates **every** node of that original coefficient DAG.
Only the three wedge input nodes are replaced by

\[
 a_j=\frac{A_j}{\sqrt{1-A_j^2}},\qquad A_j=\sin(\alpha_j).
\]

The map from each old node to its translated node is recorded. Original
square roots and reciprocals remain present even if they do not contribute
to the selected residual. They cannot lose their value-domain requirements
through cancellation. The source DAG is unclipped; no reciprocal or root
identity is canceled using unproved nonzero assumptions. Zero wedges and
speed collisions are retained.

The rational sine cap is `31/250`, not `1/8`. Indeed

\[
 \sin 7^\circ<7\pi/180<11/90<31/250,
 \qquad 65(31/250)^2=62465/62500<1.
\]

Consequently this cap contains every physical wedge of magnitude at most
seven degrees and maps strictly into the frozen tangent cap `1/8`.
Its chart radicand is at least `61539/62500`. An original narrowed tangent
prior remains an additional exact chart condition. The numerical gate tests
the mapped sine interval against that original tangent interval by signed
squaring, without evaluating a square root. Empty chart intersections return
unresolved with no DAG. The physical native angular prior is still a
restriction; rational outer caps are not silently identified with exact
degree membership. Domains outside this source intersection remain open.

The five inner coordinates, in their required order, are

\[
 x=(A_1,A_2,A_3,p_x,p_y).
\]

The thirteen outer coordinates are

\[
 h=(h_1,h_2,h_3,p_1,p_2,p_3,n_1,n_2,n_3,b_x,b_y,d_W,gap).
\]

Here `h_j=tan(pi*dt*N_j)`, `p_j=tan(phase_j/2)`, and `b_x,b_y`
are beam-angle tangents. In particular the outer tuple is **not** a tuple of
Hz and degrees. Glass and geometry retain their native units; the native
glass endpoints are the exact stored binary64 rationals. `p_x,p_y` are the
native source positions and are unrelated to the rotor phase half-tangents
`p1,p2,p3`. All thirteen outer inputs are retained even if a caller narrows
some intervals to singletons.

## 2. One signed residual, with formal data

The caller supplies distinct actual `(sample,axis)` keys and fixed rational
weights `lambda_r` satisfying `sum(abs(lambda_r))<=1`. The compiler accepts
no observation argument. It creates one formal target input per selected
actual row, reconstructs that row's actual affine output, then forms

\[
 f(h,x;Y)=\sum_r\lambda_r(F_r(h,x)-Y_r).
\]

The **combined scalar** is differentiated; the code does not subtract
separately certified rowwise derivative intervals. This preserves sharing
represented in the DAG, although ordinary interval dependency can still
make the bound weak. No claim of complete algebraic cancellation is made.

For every full record, including a sparse selected combination,

\[
 f(h,x;Y)\leq \max_{\text{all rows}}|F_r(h,x)-Y_r|.
\]

Undeclared rows simply carry zero weight. Formal source compilation of all
200 samples retains 18 physical input symbols and all 400 formal target
symbols. It does not bind a zero record or any other numerical data.

The separate numerical adapter requires caller-owned exact target and
nonnegative allowance mappings keyed by exactly the selected actual row
tuples. A rowwise compatible point must satisfy

\[
 f(h,x;Y)\leq\eta_\lambda
 :=\sum_r|\lambda_r|\eta_r.
\]

This weighted allowance is used only for the selected-row incompatibility
gate. The raw residual minorant and the full-record profile bound do not
subtract noise. The v12 full-sup threshold is a separate uniform allowance;
the composition checks that it dominates the supplied row allowances.
There is no second subtraction of the same noise budget.

## 3. Partial Taylor theorem over the whole product

The generic implementation is
`partial_inner_minorant_v13_2026_09_27.py`. Let the entire declared input
product be `H x X` (with any additional constant data inputs), choose an inner
anchor `x0 in X`, and assume the original DAG is defined and the selected
scalar is twice continuously differentiable in the inner directions
throughout this product. The frozen smooth evaluator must verify these
conditions; analytic source margins do not override failed interval guards.

The base evaluation uses `H x {x0}`. Every outer interval is left unchanged.
Let it certify

\[
 f(h,x_0)\in V,\qquad \partial_{x_i}f(h,x_0)\in G_i
 \quad\text{for every }h\in H.
\]

The whole-product jet uses the direction box
`delta_i = X_i-x0_i` on inner inputs and **zero** on all other inputs.
Let its second series coefficient belong to `Q`. The series coefficient
is already `one half` of the second directional derivative. For each fixed
`h,x`, the inner segment stays in `H x X`, and Taylor's integral remainder
is a convex average of values in `Q`. Thus it belongs to `Q`; no further
factor of one half or radius factor is applied.

Choose any rational slopes `a_i` (default: midpoints of `G_i`) and define

\[
 e=\sum_i\inf\big((G_i-a_i)(X_i-x_{0i})\big),\qquad
 c=\inf V-a\cdot x_0+e+\inf Q.
\]

Then the certified conclusion is

\[
 \boxed{\quad f(h,x)\geq c+a\cdot x
            \quad\text{for every }(h,x)\in H\times X.\quad}
\]

Products, the final constant and its box minimum are evaluated as exact
rational expressions. The derivative/value enclosures use the frozen
outward dyadic arithmetic. All declared value-domain nodes are evaluated
before selected derivatives. An inactive reciprocal at zero or other
undefined original operation therefore cannot be hidden by cancellation.
Resource exhaustion, branch uncertainty and domain failure return unresolved
and no minorant. The generic verifier reconstructs from the actual DAG,
entire input box, inner names, anchor, requested slopes and arithmetic
settings, then compares both values and a type-sensitive canonical digest.

## 4. Binding to v12 feedback

The numerical actual-source adapter freshly recompiles the caller's source,
checks exact context replay and the physical input/chart bounds, binds its
actual row-keyed data, then invokes the generic theorem. It rechecks the
source fingerprint afterwards. A ready certificate proves the signed
minorant's original-equation provenance; it proves no anchor/sign-design or
transport premise.

`bind_feedback_domain` requires exact equality between the certificate's
**original** inner box and the v12 `inner_box`, exact equality of all thirteen
outer chart intervals in the declared order, and the same inner anchor.
It additionally requires

`anchor_distance == anchor_outer[OUTER_NAMES.index('d_W')]`.

The outer anchor may lie outside the candidate outer cell, as in v12.
A localized inner box cannot replace the original `X`. The combined
numerical wrapper calls the old v12 feedback function only after these
checks. It still explicitly reports
`full_feedback_premises_verified=False` and
`unconditional_optical_exclusion_proved=False`.

In detail, if the separately established anchor/transport hypotheses yield
`N(x-x0)<=8/3*(rho+E+t)` for the full raw residual `t`, then with the v12
dual norm `D(a)` one obtains

\[
 t\geq \max\left(0,\ \inf_{x\in X}(c+a\cdot x),\
 \frac{c+a\cdot x_0-\frac83D(a)(\rho+E)}{1+\frac83D(a)}\right).
\]

The remaining physical seven-degree and sign-design premises must apply
on the actual constrained physical domain. The wider rational box is an
outer domain for this minorant; it is not itself a proof that every point in
that box has wedge magnitude at most seven degrees or obeys added source
constraints. No unique fiber minimizer is assumed.

## 5. Controls and present limitation

Author controls include a varying-outer quadratic with exact gradient and
remainder values, 81 independent rational polynomial comparisons, a negative
curvature case, fixed requested slopes, resource/domain failures, and replay
corruptions. A generic 18-input affine example has all thirteen outer inputs
active: its whole-domain minorant feeds a positive v12 conditional profile
bound even though the original coordinate-box minimum is negative. These
are abstract expressions, not optical outputs.

Actual-source controls compile sparse and full 200-sample programs with
formal targets, test source/chart/context corruptions, and patch all optical
numerical APIs to raise if called. Numerical optical certification and the
combined feedback wrapper receive source review only. In particular this
work has not shown that the interval remainder is sharp enough on any
actual optical cell. Useful optical exclusions, practical cover complexity,
native full-prior branches and blind full18 recovery remain open.
