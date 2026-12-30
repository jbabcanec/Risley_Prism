> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md)

# A six-dimensional invariant family of the implemented gain relaxation

This v22 result concerns the necessary gain-cone and row-transport
relaxation implemented in v19–v21. It is not a nonuniqueness theorem for the
original optical map. Frozen v1–v21 are unchanged. No optical values,
observations, physical rotors, numerical optical expressions or derivatives
are evaluated. Targets below are universally quantified symbols.

The obstruction persists with nonzero wedges and rationally independent
nonzero speeds. It does not depend on weak signals, finite precision, noise,
sampling aliases, a speed collision or the old synchronized mixed-sign
ordering blind set. Even the exact original all-flat baseline can be imposed.

## 1. Which constraints are covered

Use signed physical sine amplitudes A_j, original speeds and phases q,
positive distance d, gap g, glass n_j, beam tangents t_x,t_y and source
positions p_x,p_y. Define

\[
H_a=(6+2g+d)t_a+
  3\sum_{j=1}^3\frac{t_a}{\sqrt{n_j^2+(n_j^2-1)t_a^2}},
\qquad B_a=p_a+H_a.                                      \tag{1}
\]

This is exactly the original all-flat baseline, including terminal distance,
all three glass contributions and the source. The square roots are positive
on the native glass prior. Tangents remain coordinates for the original
beam angles; no degree/radian conversion is silently dropped.

Fix the declared original sample/axis keys, any formal record y and the two
original RMS allowances. The following **pointwise exact relaxation**
depends on physical hardware only through

\[
\pi(\theta)=(q,A_1,A_2,A_3,d,B_x,B_y).                    \tag{2}
\]

* The v19 constant-floor/ceiling row cone uses signed rotor components,
  the common products r_j=d|A_j|, and B_a. This includes the affine support
  before zero-axis-mass cancellation and the more specialized rotor support.
* The v20 duplicate, ordered and admitted-near-row constraints use
  Delta_s_j=A_j Delta_u_j, d and their fixed universal coefficients.
* The v21 enlarged tube and unconditional costs use the same quantities.
  Its output-affine comparison uses the fixed A/B response constants,
  the rate sum A_response,j |Delta_s_j|, and forcing
  sum B_response,j r_j |Delta_u_j|. Necessary endpoint intervals and their
  absolute-value chords depend on y, original N and RMS allowances only.
* The implemented direct output qualification checks the same wedge bounds,
  distance and record allowances. It has no glass, gap, beam or source term.

Consequently every finite combination of these rows, its complete convex
profile, its exact support duals and its original separate-axis noise
support are identical at two points with the same pi. Adding every admitted
pair does not change this conclusion. The v21 generic interface can accept
other caller-supplied expressions; the assertion covers the stated physical
specialization, not arbitrary supplied inequalities.

The source association was inspected directly in
`affine_baseline_support_v19_2026_09_27.py`,
`rotor_product_support_v19_2026_09_27.py`,
`row_coupling_v20_2026_09_27.py`,
`quarter_margin_transport_v21_2026_09_27.py`, and
`output_conditioned_row_transport_v21_2026_09_27.py`.
The v19 support contains
mass_a times [p_a+(6+2g+d)t_a+plate_a]; its remaining terms contain only
the rotor features and products. The v20 source wrapper obtains qualification
from `direct_row_qualification`, rather than from a glass-dependent fitted
output. The v21 original derivative-path adapter is still unimplemented.

The same invariance holds for the v22 global-half specialization: its
clipped-path cost is a fixed function of d and the three absolute
effective-sine increments, with both endpoint half-margin qualifications
required. The paired-axis graph-energy specialization uses only d, |A|,
speed/lag return caps, fixed response constants, graph weights, data and
the original RMS allowances. Removing phase dependence or the small-tube
condition adds useful rotor constraints, but neither operation reintroduces
glass, gap, beam or source dependence. These assertions concern those
declared specializations; any new hardware-dependent response coefficients
must be checked separately. Qualification of both axes for the graph is
not inferred from qualification of just one axis.

This factorization does **not** say that finite-precision interval widths or
resource outcomes are identical for different coordinate boxes. It says
that the exact declared feasible set is identical at the corresponding
points. A sound enclosing algorithm cannot exclude one such point by these
constraints if it admits the other. Rectangular boxes need not map to
rectangular boxes under the transformation below.

## 2. The universal six-dimensional fiber

Fix q,A,d and prescribed baseline symbols b_x,b_y. Allow

\[
\xi=(n_1,n_2,n_3,g,t_x,t_y)
\]

to vary and set

\[
p_a(\xi)=b_a-H_a(\xi;d).                                \tag{3}
\]

Every such point has exactly the same pi. The six entries of xi are free
local coordinates: the two baseline equations have derivative identity
with respect to (p_x,p_y). Thus (3) is an embedded six-dimensional fiber,
not merely a dimension count. Every relaxed record fit, every profile value
and every failure of strict dual separation persists along this fiber,
including at zero noise. No special surrogate data are needed for this
invariance statement. It is conditional on a relaxed fit existing; it does
not assert that all possible records fit.

At any native-interior point with strict required source-operation domains,
continuity gives a sufficiently small open xi-neighborhood in which the
source bounds, glass and beam bounds, positive denominators and relevant
strict branch guards remain admitted. All wedges, rotors and physical prism
order are held fixed. They can all be nonzero. Rationally independent speed
vectors exist in every open native rotor box because the excluded rational
relations form countably many proper hyperplanes; no speed is evaluated.

There are native-interior regular starting points of this kind without
using an optical numerical example. At the symbolic normal-beam flat-sine
limit the original roots and forward denominators are positive. Compactness
of the rotor torus and continuity preserve strict transmission for a small
open box of beam directions and signed nonzero wedges. Source coordinates
can be chosen strictly inside their native interval. The already proved
seven-degree transmission theorem provides another regular-domain reference;
strict local source bounds are still required for (3).

Arbitrary added source restrictions may cut this fiber. Native boundary
points need not have a six-dimensional neighborhood. Most importantly,
equating the original computed output to y is **not** one of the relaxed
row constraints above. Retaining an original operation prefix authenticates
expressions and preserves their domains; it does not equate an independent
relaxation variable F with every original output. This theorem cannot be
used to dismiss the original full-model equations or a source-bound residual
minorant that retains them.

## 3. A stronger special shadow and its exact fiber

For comparison, define the formal response

\[
\widetilde F_a(s;\theta)=B_a(\theta)+d\sum_{j=1}^3s_j,
\qquad s_j=A_j u_{aj}.                                  \tag{4}
\]

This is an abstract response function, not an evaluated or asserted physical
record. Its three normalized gains are identically one. All implemented
v19 gain floors are below one and ceilings above one. It respects all
duplicate-state equalities, the ordered lower gain 1/3125, the v20 and v21
absolute upper costs, and the v21 differential inequality because each
forcing coefficient B_response,j exceeds one. The finite endpoint comparison
therefore follows by the already proved scalar theorem. Every admitted row
and every combination of the original noise constraints remains valid.

For this particular shadow, distance can also vary while preserving the
signed products R_j=d A_j and the two baselines. Set A_j=R_j/d and use (3).
The map from (A_1,A_2,A_3,p_x,p_y) to (R_1,R_2,R_3,B_x,B_y) has a triangular
Jacobian with determinant d^3>0. Its local fiber has dimension seven among
the twelve nonrotor coordinates. Native interior is preserved locally.
If the finite feature matrix with three rotor columns and the two axis
constant columns has rank five, equality of shadow records is equivalent
to equality of these five invariants; then the seven-dimensional fiber is
the complete fixed-rotor local shadow fiber. Without that rank premise it
can be larger. The universal invariance of section 2 is six-dimensional;
distance variation is not claimed for every relaxed fit because activation
and output-affine rate coefficients can change.

## 4. An original-model constraint that breaks the shadow

The original response is not affine in effective sines. This is established
prior work, not a new curvature theorem: see normal-incidence Lemma C in
`IDENTIFIABILITY_THEORY_2026_09_18.md` and the exact paired-value inverse in
`STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md`.

One useful exact discriminator is especially simple. In the formal
normal-incidence slice with the first two effective sines zero, let s be
the last effective sine, n the last glass, P the upstream position, and d
the original terminal distance. Put

\[
c=\sqrt{1-s^2},\quad R=\sqrt{1-n^2s^2},\quad
b=s(nc-R),\quad v=ns^2+Rc,
\qquad F(s)=P\frac{R}{cv}+d\frac b v.                    \tag{5}
\]

Exact formal expansion, independently checked in the control, gives

\[
F'(0)=d(n-1),\quad F''(0)=-2P(n-1),\quad
F'''(0)=3d(n-1)(n^2-n+1)>0.                             \tag{6}
\]

The odd curvature is independent of the source position. Preserving B
does not preserve the first coefficient when n varies; the derivative of
F'(0) with respect to n is d>0. Moreover every constant-gain affine shadow
has zero third derivative and violates (6), regardless of its chosen gain.
At fixed first-order amplitude the classical ratio

\[
\frac{n^2-n+1}{2(n-1)^2}
\]

has derivative -(n+1)/[2(n-1)^3]<0, exposing the glass information discarded
by independently bounded gains. The earlier structured-slice inverse already
uses the corresponding finite paired-value curvature. No claim is made
that the actual 200 rows supply independently frozen upstream states or
these Taylor coefficients; that observation-to-shared-hardware bridge is
precisely still needed.

Thus more dual multipliers or sharper arithmetic for the same invariant
rows cannot remove the six hardware directions. A useful next constraint
must retain calibrated glass/gap/beam dependence or a common nonlinear
response relation across rows. Original residual/cofactor machinery can
express such relations in principle; proving a useful whole-cell gap is
still an open task. First-order cones with universal constants cannot
manufacture this missing information.

## 5. Prior scope and controls

The September18 ordering blind set concerns synchronized mixed-sign
rotors. The v17 magnitude limitation leaves eleven coordinates free by
allowing arbitrarily weak wedges and uses only small magnitudes. The
stationary/flat-plate/alias examples in `ATTACK_EXACT_AMBIGUITY` and T6
are physical ambiguities. The present result instead characterizes an exact
six-dimensional invariance of the combined implemented necessary relaxation,
for arbitrary formal data and fixed nonzero wedges/rotors, even after binding
the physical baseline. General nuisance symmetries and the old curvature
mechanism are credited; no general symmetry method is claimed new.

The new control uses free-symbol algebra for baseline compensation,
submersion determinants, the terminal series and the curvature ratio. It
checks exact constant inequalities and source-text/AST associations without
importing or executing optical code. These are proof controls, not actual
record fits or numerical demonstrations of an optical ambiguity.
