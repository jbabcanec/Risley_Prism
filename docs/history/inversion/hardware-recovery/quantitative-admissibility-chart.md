> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md)

# A common-margin admissibility chart at fifteen degrees

The earlier `T5_DOMAIN_TOPOLOGY_2026_09_17.md` already proves strict-domain
contractibility by flattening the last prism first. That qualitative result
is not new here. The new result is preservation of a specified common
transmission/forward margin, a constructive triangular parameterization,
and an explicit lower bound on its conditional interval widths. No inverse
from observed coordinates or contraction of a data-fitting map is proved.

All three glass indices remain independent continuous unknowns in the native
range `13/10 .. Fraction(1.8)`. Both incoming beam angles may range through
the original +/-25 degrees. The requested +/-15 degree wedge range is
retained, restricted only by the declared physical margin. Candidate glass,
beam, and rotor settings are inputs to this chart; their recovery remains
open. No frozen five-degree certificate is changed.

## The common-margin domain

Fix candidate glass, beams, and rotor settings and a finite list of retained
times. Put `A_i=sin(ax_i)`, with amplitude cap `h=sin(15 degrees)`, and let
`u_i` denote the actual cosine or sine rotor factor at a particular axis/time.
The effective face sine is exactly `s_i=A_i*u_i`. The same A_i is used for
both axes and every time. Zero factors are allowed.

Choose `delta>0` strictly below both incoming beam vertical-square margins,
and put `Q=sqrt(1-delta)`. Define D_delta by imposing `|q_i|<=Q` at every
prism, axis, and retained time on the positive transmitted branch. These are
direction constraints; any additional positional/aperture convention would
need its own check. Geometry and source do not enter the direction guards.

For the native example `delta=1/100`, the initial condition holds uniformly
over both beams +/-25 degrees. This choice is a declared margin class, not
proof that every valid observed system has margin at least .01. Every finite
strictly transmitted record belongs to some positive common-margin class
after capping its face margins by the initial beam margins.

## A convex-combination identity preserves the margin

At one prism, write

`B=sqrt(n^2-a^2)`, `c=sqrt(1-s^2)`,
`q=a*c+B*s`, `T=B*c-a*s`, `R=sqrt(1-q^2)`,
`b=q*c-R*s`, `V=q*s+R*c`.

Here a is incoming air sine; b and V are the outgoing sine and vertical
component. On the forward transmitted branch, define

`Delta=T-R>0`, `w=(R+V)/(1+c)>0`.

Exact identities give

`b-a=s*Delta`, `q-b=s*w`,

and therefore

`b = [w/(w+Delta)]*a + [Delta/(w+Delta)]*q`.          (1)

Thus b is a convex combination of the incoming sine a and the internal face
quantity q. In particular, `|a|<Q` and `|q|<=Q` imply `|b|<Q`, even when q
is at its permitted boundary. Every outgoing vertical-square margin is
therefore strictly greater than delta. This strict conclusion propagates
from the original incoming beam through all three prisms.

There is no hidden forward-branch assumption in applying this to the native
face interval. The wider bound `|s|<=1/3` includes fifteen degrees. For every
forward incoming ray and native index,

`B>4/5`, `c>9/10`, `T> (4/5)*(9/10)-1/3 = 29/75 > 0`.

Consequently q is strictly increasing in s, since `q_s=T/c>0`, and its
transmitted interval contains zero. It is forward at zero. A crossing V=0
would imply `R=|s|`, `q=-sign(s)*c`, and
`|a|=c^2+T*|s|>c^2+s^2=1`, a contradiction; T>R follows from n>1.
So the entire connected transmitted interval containing zero is forward.
Equation (1) then supplies the stronger common margin, without presuming it
in this branch argument.

Let `rho=w/(w+Delta)` be the weight on a. Having proved `R,V>=sqrt(delta)`,
we have `w>=sqrt(delta)` and `Delta<=n_max-sqrt(delta)`. Hence

`rho >= sqrt(delta)/n_max`,
`Q-|b| >= [sqrt(delta)/n_max]*(Q-|a|)`.              (2)

This gives quantitative slack at every prefix; it is stronger than strict
transmission alone.

## Triangular conditional intervals and a cube chart

With the previous wedge amplitudes fixed, every incoming a at prism j is
fixed. The constraint `|q(a,A_j*u_j)|<=Q`, together with `|A_j|<=h`, is a
closed interval in A_j containing zero. If u_j=0 it imposes no additional
restriction. If u_j is nonzero, dividing the local face-sine interval by u_j
and reversing the endpoints when u_j<0 gives its amplitude interval.

The active local face-sine endpoints are

`s_minus=(-Q*sqrt(n^2-a^2)-a*sqrt(n^2-Q^2))/n^2`,
`s_plus= (Q*sqrt(n^2-a^2)-a*sqrt(n^2-Q^2))/n^2`.

The native face cap is intersected with the branch-correct endpoint range;
the [scalar endpoint contractor](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/prism_margin_domain.py)
checks the appropriate branch/clipping rules. Its whole-box control and
source constants are saved in the
[primitive report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/constructive_turbo_2026_09_23/prism_margin_domain.json).
For uncertain incoming/index intervals, its inward-rounded universal safe
interval is feasible for every enclosed pair. Its possible outer interval
only encloses all potentially allowed faces; it is **not** a universal
feasibility guarantee and must not be used as one. The exact-input chart
below is distinct from finite-precision endpoint enclosures.
Taking the maximum of lower bounds and minimum of upper bounds over
**both axes and all retained times** produces I_j. No measured Taylor
coefficient is being substituted for a native observation here.

The entire common-margin direction domain is exactly

`A1 in I1`,
`A2 in I2(A1)`,
`A3 in I3(A1,A2)`.                                  (3)

Every valid prefix can be completed by setting its suffix wedges to zero,
because a flat prism preserves the incoming air direction. Conversely, a
member of D_delta satisfies each successive interval constraint. This proves
both directions of (3), without retaining unknown downstream restrictions.
Holding arbitrary nonzero downstream wedges fixed is a different problem.

Write `I_j=[ell_j,r_j]`. The strict incoming slack from (1) gives
`ell_j<0<r_j`. The endpoints are continuous functions of a valid prefix:
local constraints are strictly monotone with continuous endpoints, and only
finitely many continuous lower/upper bounds are combined. A zero rotor
factor is locally inactive because of the positive incoming slack.

A deterministic cube chart is therefore

`A_j = r_j(A_<j)*z_j` if `z_j>=0`,
`A_j = [-ell_j(A_<j)]*z_j` if `z_j<=0`,

applied in physical order for `z in [-1,1]^3`. Its inverse is obtained by
the corresponding three divisions. These maps are continuous bijections
with continuous inverses: D_delta is homeomorphic to the cube. The chart
can have derivative corners when an active constraint or sign changes;
smoothness and a contraction constant are not inferred.

Clipping a proposed A1 into I1, then A2 into I2 of the clipped prefix, then
A3 into I3 gives a deterministic feasible retraction. It fixes every point
already in D_delta. It is not claimed to be a Euclidean projection or a
nonexpansive map, so it cannot be inserted into the old contraction proof
without further analysis.

## Explicit nondegenerate widths for the native range

For delta=.01, `Q>9/10`, the incoming `|a0|<1/2`, and `n_max<2`. Equation
(2) gives

`Q-|a_j| > (2/5)/20^j` after j prisms.

On the complete face interval `|s|<=1/3`, `q_s=T/c<20/9`. Therefore an
amplitude interval whose halfwidth is `(9/20)` times the incoming air slack
is safe for every `|u_j|<=1`. The conditional intervals in (3) contain

`I1 contains [-9/50,9/50]`,
`I2(A1) contains [-9/1000,9/1000]`,
`I3(A1,A2) contains [-9/20000,9/20000]`.              (4)

These are guaranteed inner halfwidths, not restrictions replacing the
actual intervals. Each actual interval extends to its physical/native
boundary and can admit fifteen-degree amplitudes. Since `sin(15)>9/50`,
none of the displayed halfwidths exceeds the requested amplitude cap.
All three chart denominators are uniformly bounded away from zero, at
least `9/20000`, for every valid prefix and candidate setting in the native
beam/glass range. This is an explicit quantitative improvement over a
topological existence argument.

## Reverse-order flattening and the radial question

Scaling A3 toward zero leaves every incoming ray at prism three fixed.
Its q stays between the original q and incoming a, so the same delta is
preserved. Once A3 is zero, scale A2 toward zero; its new outgoing ray
satisfies the common margin and the flat third prism preserves it. Finally
scale A1 with both later prisms flat. This is the already known reverse-order
deformation, now within the **same closed D_delta**.

An individual face margin need not improve during flattening. For example,
the exact local identities `a=1/5`, `n=3/2`, `s=-2/15` give q=0. At zero
wedge the face q becomes 1/5, reducing that face margin from 1 to 24/25.
These beam and face angles lie inside the native beam/fifteen-degree ranges.
This explains the need to cap the common margin by the initial beam margin;
it is not a counterexample to transmission.

Simultaneous radial scaling of all three signed amplitudes changes the
incoming rays while changing each local face. The fixed-incoming-ray
interval proof does not establish its safety. No counterexample to radial
transmission, and no theorem guaranteeing it, is supplied here. The feasible
chart and reverse-order path avoid relying on that unproved property.

## Deterministic source consequence

The native positional source multiplier at one prism is

`M=B*R/(V*T) >= sqrt(1-1/n^2)*sqrt(delta)`.

For native n>=13/10, three prisms give the exact uniform bound

`partial F/partial p >= (sqrt(69)/13)^3 * delta^(3/2)`.

At delta=.01 its reciprocal is less than `3833.156`, but an exact telescope
gives a substantially stronger bound. If D_i is the angular transfer
derivative, then

`D_i=V_in_i*T_i/(B_i*R_i)`,
`M_i=V_in_i/(V_out_i*D_i)`,
`product M_i=(V0/V3)/(D1*D2*D3)`.

Since `V_in/B<=1/n`,

`D_i <= sqrt(n_i^2-1+R_i^2)/(n_i*R_i)`.

The squared right side increases with n and decreases with R. The separate
whole-box endpoint control in `prism_margin_domain_control.py` proves that
the first prism retains face margin at least 1/4 for native beams and all
fifteen-degree wedges: it covers `|a0|<=17/40`, `|s|<=13/50`, and the entire
native index interval. Consequently `D1<1.77`. With common later margin .01,
`D2,D3<8.35`; also `V0>9/10` and `V3<=1`. Thus

`1/(partial F/partial p) < (1.77*8.35^2)/.9`
` = 1645451/12000 = 137.120916... < 138`.

Source dependence is exactly affine when all other coordinates are fixed.
The usual clipped one-dimensional least-squares source readout therefore
has error at most `(1645451/12000)*eta` for native per-axis RMS record
error eta. A nonempty feasible source interval has width at most twice
that amount; its midpoint is within one factor of every compatible source.
The same statements hold for coordinatewise bounded error eta. These
readout statements use exact response coefficients and data functionals;
finite arithmetic allowances remain a separate gate. These are source-only
deterministic bounds, not an all-parameter noise theorem or an executed
readout. The factor is independent of geometry, rotor
speed/phase, and source position. The report binds the first-prism margin
control supporting this sharper result.

## Evidence and remaining work

`experiments/quantitative_admissibility_chart_control.py` verifies the
convex-combination identities, slack-weight polynomial inequality, uniform
native rational constants, source lower bound, and the local margin example.
The report is `constructive_turbo_2026_09_23/quantitative_admissibility_chart.json`.
No sample-state sequence, optical coordinate, observation array, recovery
trial, or physical case hunt is evaluated.

This closes a constructive direction-admissibility parameterization. It
does not control the Jacobian of the observation residual in the new chart,
prove a fifteen-degree data inverse, solve outer hardware or rotors, or
establish useful global search complexity. Those remain separate obligations.
