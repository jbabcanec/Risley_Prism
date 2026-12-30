> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_AFFINE_CORNERS_V14_2026_09_27.md)

# Exact affine corners before residual Taylor bounds

This v14 component exploits the actual four-affine-variable identity before
forming a residual minorant. It preserves frozen v1–v13. Actual optical work
is symbolic only: no observations, including zero placeholders, no optical
states, no optical DAG or derivative evaluations, and no recovery trials.

The fourteen-nonlinear/four-affine decomposition and shared hardware fiber
are old results, credited to the September17 global-exclusion and
observation-contraction notes, the native outer/profile work and existing
affine compatibility/LP machinery. This does not introduce a new dimension
counting or identifiability theorem. It combines that exact affine structure
with the v13 source-bound signed residual and partial Taylor certificates.

## 1. Exact sixteen-corner identity

Let `q` denote the eleven nonlinear outer variables and the three physical
wedge sines. For a fixed, normalized signed combination of actual output
residuals, the frozen source identity is

\[
 f(q,z)=\beta(q)+T(q)d+J(q)g+K_x(q)p_x+K_y(q)p_y,
 \qquad z=(d,g,p_x,p_y)\in Z.
\]

The observation combination is part of `beta`. Let `a_p=(a_x,a_y)` be any
fixed rational source slope. For every fixed `q`,

\[
 \boxed{\min_{z\in Z}\{f(q,z)-a_p\cdot p\}
 =\min_{v\in\mathrm{corners}(Z)}\{f(q,v)-a_p\cdot v_p\}.}
\]

This follows by successively minimizing an affine function on each closed
coordinate interval. No coefficient sign, rank, nonzero gain or inversion
assumption is required. All16 bit-labelled corners are retained, even when
some intervals are singletons and several corners coincide. The same `z`
is used in the complete signed row combination: hardware is never allowed
to vary independently per sample.

The generic compiler `affine_corner_minorant_v14_2026_09_27.py` extracts
`beta,T,J,Kx,Ky` by exact DAG algebra. It recursively carries an affine tuple
through additions, negations and multiplication by a coefficient independent
of the affine inputs. A product of two affine-dependent expressions or
another nonlinear operation with actual affine dependence is refused.
This extraction is sufficient, not a complete algebraic decision procedure:
an expression like `p^2-p^2+p` can be refused despite its mathematical
affinity. No unsupported expression is approximated as affine.

Only literal zero simplifications are used. Canceled affine dependence is
removed from the selected coefficient/corner expression, but the **entire
original DAG remains an identical prefix**, including unused roots and
reciprocals. All original value domains must still pass the numerical
evaluator. Thus cancellation cannot repair an undefined original source.

Affinity extraction is used to prove the identity, **not to choose the
interval expression for each corner**. Each corner is built by substituting
its four constants directly into the original selected-output ancestor DAG.
Every affine-independent original node is reused; only affine-dependent
ancestors are copied. Newly literal additions, negations, products and
squares may be evaluated exactly. This preserves the original grouping of
shared factors while the complete original prefix continues to guard every
domain. It avoids expanding `(d-g)*h` into separately enclosed `d*h-g*h`.

The compiler appends the16 raw outputs `f(q,v)`. It does not subtract source
slopes in the DAG. Consequently neither wedge nor source slope choices
change the corner jets, and all five slopes can be reconsidered using the
same verified interval records.

## 2. Common slopes and a whole-product minorant

Write `A=(A1,A2,A3)` and let `H11` contain the remaining eleven nonlinear
outer inputs. Choose one wedge anchor `A0` in the original wedge box and
one common rational wedge slope `a_A`. The frozen v13 kernel is applied to
each raw corner scalar `f_v(h,A)=f(h,A,v)`, differentiating **only these
three wedge coordinates**. Its base is `H11 x {A0}`. All other declared
inputs remain at their original intervals for full-prefix value-domain
checking; exact affine extraction removes them from the corner output's
derivative ancestors.

For each corner `v`, the reusable records are

\[
 f_v(h,A_0)\in V_v,\qquad
 \partial_{A_i}f_v(h,A_0)\in G_{vi},\qquad
 \tfrac12 D_A^2f_v(h,A)[\delta,\delta]\in Q_v,
 \quad\delta\in X_A-A_0.
\]

The last interval is the frozen series `half_second` coefficient; it is
used once, with no extra factor of one half. With `Delta_i=X_Ai-A0_i`, set

\[
 c_v=\inf V_v+\inf Q_v
   +\sum_i\inf[(G_{vi}-a_{Ai})\Delta_i]
   -a_A\cdot A_0-a_p\cdot v_p,
 \qquad c=\min_v c_v.
\]

Partial Taylor's theorem gives
`f(h,A,v)-a_p.v_p >= c_v+a_A.A` on the whole declared `H11 x X_A`.
The exact corner identity then gives the common whole-product result

\[
 \boxed{f(h,A,d,g,p_x,p_y)\ge c+a_A\cdot A+a_p\cdot p}
\]

for every point of the original outer/inner product. Different corner
slopes are not merged. There must be one common `a_A` and one common `a_p`.

`combine_corner_enclosures` performs only this exact rational algebra. It
checks all16 canonical corner bits, endpoints, source-coordinate positions,
common wedge box and anchor. Its output explicitly leaves enclosure
provenance unverified. The numerical generic wrapper obtains those records
from16 frozen v13 certificates (requested wedge slopes zero, merely to
collect `V,G,Q`) before calling the combiner. The latter wrapper certifies
enclosure provenance, but still has no optical source binding.

The records expose `corner_bits`, `affine_corner`, `source_corner`,
`base_value_interval`, `base_gradient_intervals` (named three-coordinate
mapping) and `half_second_remainder_interval`. They allow later exact common
slope selection without rerunning derivative calculations. Optimization
proposals must still be verified; this component selects no optimal slope.

## 3. A strict improvement over the mixed v13 remainder

Consider the entirely nonoptical scalar

\[
 f=d+2g+(1+x^2)p+3q,
 \quad d\in[1,2],\ g\in[3,4],\ x,p\in[-1,1],\ q\in[-2,2].
\]

Two additional unused wedge inputs may vary freely. Use wedge anchor zero,
source anchor zero for the v13 comparison, wedge slopes zero and source
slopes `(1,3)` for both methods. The v13 five-inner directional remainder
contains

\[
 p\,\delta_x^2+2x\,\delta_x\delta_p\in[-3,3],
\]

giving the valid plane `4+p+3q`. At a source corner, the three-wedge
remainder is merely `p_corner*delta_x^2`. Exact affine corner reduction
therefore proves `6+p+3q`. This is uniformly two units stronger with the
same slope, and is sharp: `d=1,g=3,x=1,p=-1` attains the intercept6.
The control checks300 independent exact rational comparisons and the
16-corner minimum independently. These are generic polynomial values,
never optical parameters or records.

This example demonstrates a real improvement, not universal dominance.
Interval dependency in the remaining nonlinear coefficient functions can
still make either method weak.

A distinct review regression is

`7+(d-g)*h+p*(1+x+2y)^2+q*(x-1)^2+g*w^2`,

with `x,w,h` in `[-1/4,1/4]`, `y` in `[-1/8,1/8]`, and affine box
`[1,2] x [3,4] x [-2,1] x [-1,2]`. At wedge anchor zero, each corner
base interval has center `7+p+q` and radius `|d-g|/4`. Reconstructing the
corner from separately enclosed affine coefficients would instead use
radius `(d+g)/4`. With common wedge slopes `(1/8,-1/4,0)` and source slopes
`(1,1)`, direct substitution gives intercept `11/4`; the avoidable expanded
representation gives `2`. All16 exact base-value, gradient and remainder
intervals are checked. This regression is why the implemented corner DAG
preserves original factorization rather than relying on a general claim
that coefficient extraction improves interval bounds.

## 4. Actual optical source binding

`seven_degree_affine_corners_v14_2026_09_27.py` calls the frozen v13 formal
residual compiler, then the generic affine corner compiler. It reconstructs
the actual source, native transformed priors and original prism order;
retains all eighteen physical input symbols and all selected actual output
row associations; and preserves the whole original unclipped DAG prefix.

The wedge inputs remain physical sines with the v13 cap `31/250`, their
exact narrowed sine-to-tangent chart constraints, and the unchanged native
angular-membership qualification. The full four-affine box is native
`[50,200] x [2,15] x [-5,5]^2` unless the actual source or caller explicitly
narrows it. Every corner belongs to this **one shared box**. Narrowing a
box requires new compilation/replay; an old corner certificate cannot be
reused with different affine endpoints. Added source constraints remain
restrictions; the corner proof may use the larger product as an outer
domain without asserting that every corner satisfies those restrictions.

The three physical wedge coordinates and two source coordinates form the
same five-coordinate plane as v13. The thirteen original outer coordinates
are retained in the declaration. Eliminating four affine interval choices
by an exact corner identity does not assume their physical values known.

Compilation accepts no observations. All target inputs remain formal
symbols, including for the full200/400-row source. The separate numerical
wrapper must freshly replay actual source, row weights and the four-affine
box, bind caller-owned exact actual-row target/allowance mappings, and check
the full physical input/chart domain. It requires the numerical affine box
to equal the declared corner box. All16 partial certificates must be ready;
otherwise no combined minorant is returned.

Normalized signed weights retain the v13 raw full-sup domination. The
weighted allowance `sum(abs(lambda_r)*eta_r)` is used only for the selected
row compatibility gate. No noise is subtracted from the raw affine plane.
Its five-coordinate ordering, whole original inner box and all thirteen
outer input intervals are returned for a future v12 feedback composition.
Anchor residual, sign-design and transport premises remain explicitly
unverified. No native-angle membership, physical existence, useful actual
optical exclusion or full18 inverse conclusion is asserted.

## 5. Replay, caps and execution scope

Generic and source verifiers freshly reconstruct against actual caller DAGs,
graphs, input boxes, row/coordinate mappings, anchors, slopes and settings.
They compare both values and type-sensitive canonical digests. A metadata
Boolean cannot be replaced by its equal integer alias. Node caps are
transactional; failed corner derivatives or original value domains yield
unresolved with no combined plane. The evaluator caps apply per frozen
corner call; there are at most16 such calls. This first implementation
prioritizes reuse of audited v13 arithmetic over batching all16 jets.

Source-only controls patch optical evaluation, derivative, contractor-facing
and numerical minorant entrypoints to raise if called. They exercise exact
source replay, all16 corner completeness, full200 symbolic compilation,
formal data and corruptions. The numerical optical wrapper is source-reviewed
only. No actual optical derivative box has been computed, so useful optical
sharpness and practical execution cost remain open.
