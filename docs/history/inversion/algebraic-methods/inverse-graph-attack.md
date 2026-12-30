> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/INVERSE_GRAPH_ATTACK_2026_09_27.md)

# Reverse-ray curvature and the exact screen-shooting test

September 27, 2026. Exact algebra only. The latest diary, handoff, the
September 17 reverse-optics/state-contraction notes and the September 23
individual-prism inverse were read before this work. No optical record,
forward evaluation, inverse trial, or archived case is used.

There is a new obstruction to a proposed global shortcut: **the regular
reverse ray map is a strict saddle jointly in outgoing direction and
squared glass index at every nonflat transmitted state.** Changing the
material coordinate from `n` to `n^2` does not make its epigraph or
hypograph convex, even locally. This statement retains continuous unknown
glass and all transmitted fifteen-degree configurations; it actually
holds on the entire declared positive-face branch.

There is also a constructive identity: an exact scalar recursion tests
whether screen position is strictly monotone in the unobserved final ray
direction. It exposes signed propagation lengths that the existing first
derivative/source-gain identity does not control. The positivity needed
for a universal screen inverse has not been proved on the whole native
model. Full18 reconstruction remains open.

## 1. What is already available

[OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md)
already gives the regular reverse radical, its root-graph convex hull,
quadratic lifted ray/position equations, and the reciprocal source/angular
gain. [ATTACK_STATE_CONTRACTION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_STATE_CONTRACTION_2026_09_17.md)
already proves that physical parameter subdivision narrows the latent rays
without independent ray branching. Their mere composition is not a new
inverse algorithm. In particular, the previous root hull is the hull of
one radical, not the hull of the coupled optical relation.

The exact face inverse of
[EXACT_PRISM_INVERSE_2026_09_23.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_PRISM_INVERSE_2026_09_23.md)
still requires adjacent unobserved rays. At every sample the reconstructed
face sines must additionally satisfy

    sx(k) + i sy(k) = A exp(i [2 pi N k/20 + phase]).

The same continuous `n`, signed physical `A=sin(ax)`, speed and phase occur
at every sample of a prism. This shared-rotor relation is already present
in the exact graph. Treating the directions, the two axis faces, or their
indices independently would change the inverse problem.

## 2. Reverse map and notation

Fix one prism, one effective face and one axis. Use

    s = sin(phi), c = cos(phi) > 0, c^2+s^2=1,
    u = outgoing air sine, V = sqrt(1-u^2) > 0,
    lambda = n^2 > 1,
    h = c u + s V, R = c V - s u > 0,
    T = sqrt(lambda-h^2) > 0,
    a = g(u,lambda) = c h - s T,
    B = s h + c T.

Retain the incoming-air requirement `|a|<1`, its positive forward branch,
and all native priors. Here `R` is the exit-normal component; it is not a
new observation. On this branch

    h^2+R^2=1, T^2-R^2=lambda-1,
    V=s h+c R, B-V=c(T-R)>0.

Thus `B>V>0`, and `T>=sqrt(lambda-1)`. The regular reverse radical does
not approach zero at critical exit. These are the existing exact optical
identities, recalled to state the new derivatives without ambiguity.

## 3. Signed curvature and a strict joint saddle

Partial derivatives below hold at fixed effective face. Write

    C = B T^2 - lambda R^2 V.

Direct differentiation gives

    g_u = B R/(V T),
    g_uu = -s C/(V^3 T^3),
    g_lambda = -s/(2T),
    g_lambdalambda = s/(4T^3),
    g_ulambda = -s h R/(2 V T^3).                  (1)

The sign of `C` is exact, rather than an interval estimate:

    C = c T^2(T-R) + (lambda-1) h^2 V > 0.         (2)

Consequently `g` is increasing in `u`, strictly concave in `u` when
`s>0`, and strictly convex in `u` when `s<0`. Its material curvature has
the opposite sign. More precisely,

    det Hess_(u,lambda) g
      = -s^2 (B-R^2 V)/(4 V^3 T^4) < 0             (3)

whenever `s != 0`. The last inequality follows from `B>V` and `R^2<=1`.
It includes `h=0`; squaring the material coordinate removes the exceptional
zero in the corresponding `(u,n)` determinant, which is

    det Hess_(u,n) g = -s^2 h^2 B/(V^3 T^4).

**Theorem.** Every nonflat strict transmitted interior state has an open
neighborhood on which the reverse incoming-sine function has indefinite
Hessian in `(outgoing sine, squared index)`. Neither its epigraph nor its
hypograph is convex on such a neighborhood. Both transverse axes and all
physical prisms retain the same unknown index in the full problem.

**Proof.** Equation (1) follows from `h_u=R/V`, `R_u=-h/V`,
`T_u=-hR/(VT)` and `T_lambda=1/(2T)`. Expanding the determinant gives

    -s^2 [C+h^2 R^2 V]/(4 V^3 T^6).

Since the bracket is `T^2(B-R^2 V)`, (3) follows. All branch inequalities
are strict at the stated interior point, so they persist on a small open
neighborhood. A twice differentiable convex (concave) function there would
have positive (negative) semidefinite Hessian, contradicting (3).

The result applies to every nonzero effective face, however small, and
to fifteen-degree physical wedges whenever their particular axis face is
nonzero. At an instantaneous zero effective face, `g=u` and these
curvatures vanish. No wedge is excluded from the full inverse problem.

This rules out an inference of a jointly convex optical solve merely
from the reverse radical's regularity or its one-root convex hull. It
does not rule out other coordinates, useful convex outer relaxations,
branching, constrained exactness from the complete record, or a nonlinear
global algorithm. It is not a new impossibility theorem for recovery.

## 4. Screen shooting: the missing derivative is explicit

Let `P(a)` be the incoming ray family's position on this prism's flat
entry plane, parameterized by its incoming sine. Keep the candidate
hardware fixed for this derivative, but do not assume it is known from
the observations. Thickness is the native constant 3; `G` is the next
flat plane's base distance after the exit (`gap` or `d_W`). The exact
next-plane position is

    Pnext(u) = g_u P(g(u)) + 3 a g_u/B + G u/V.

Define the actual tilted-exit position and a scalar weight by

    E = c(BP+3a)/T,
    m = s/c,
    kappa = lambda R^2 V/(B T^2).

The earlier identities imply `0<kappa<1` on the strict branch. In its
closed critical limit `kappa=0`. The actual signed axial lengths inside
the glass and after the exit are respectively

    ell_glass = 3 + m E,
    ell_air   = G - m E.

Differentiating the exact position map and using (1) yields

    V^3 Pnext'(u)
      = V^3 g_u^2 P'(a) + ell_air + kappa ell_glass. (4)

This identity includes the change of entry position with incoming
direction. Omitting its first term silently holds a different ray family
fixed. For a fixed source coordinate `p` and the native source distance 6,

    P1(a0)=p+6a0/sqrt(1-a0^2),
    P1'(a0)=6/(1-a0^2)^(3/2)>0.

Apply (4) in physical order to obtain the exact derivative of the final
screen position with respect to the final outgoing sine. Every quantity
in (4) comes from the same candidate hardware and ray family; no
independent signs or unmeasured calibrated directions are inserted.

**Conditional monotonicity consequence.** On an interval of incoming
directions for fixed candidate optics, if every actual glass and air
length in (4) is nonnegative, the initial strictly positive derivative
propagates to a strictly positive screen derivative. Thus each screen
position has at most one ray direction in that interval, and a bracketed
scalar inverse is valid whenever its endpoint values bracket the datum.
The positive `g_u` makes incoming and outgoing direction order agree.
This is a consequence, not an additional assumption imposed on the task.

The canonical model permits signed propagation lengths. Native positive
`gap`, thickness and `d_W` alone are not the same as positivity of
`ell_glass` and `ell_air`, because the exit plane contains `m E`.
Therefore that conditional result cannot be promoted to whole-prior
screen monotonicity without a bound on the complete right-hand side of
(4). Earlier air segments can contribute negatively; the last long
distance may dominate them, but that domination remains to be proved.

Even a successful whole-prior scalar shooting theorem would eliminate
latent directions only for proposed shared hardware. It would still have
to select the unknown rotors, wedges, continuous indices, distances and
source positions from all 200 samples, while enforcing one common initial
beam per axis. It would not establish a full18 inverse by itself.

### A screen-side sign test using the actual observations

The last-leg sign cancellation is already present in
[REGULAR_OPTICAL_BOUNDS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md),
which studies the derivative with respect to terminal face slope while
holding the incoming ray and position fixed. Here it is reused inside
the different derivative of the moving ray family in (4).
The last leg can be tested directly from a supplied screen coordinate `Y`.
At an exactly compatible scalar screen value, the unsimplified positional
identity is

    Y V = E R/c + G u.

Consequently

    ell_air = V(cG-sY)/R,                           (5)
    V^3 Pnext'(u) = V^3 g_u^2 P'(a)
        + kappa(G+3) + (1-kappa)V(cG-sY)/R.         (6)

The sign test `cG-sY>0` uses the observation and has no critical-root
division. For an allowed error interval `[Ylo,Yhi]`, use the minimum of
this expression over that interval. It preserves every candidate that
has not passed the test; failure to establish positivity is inconclusive
for shooting and does not exclude a compatible native system.

In particular `|Y|<=150` guarantees a strictly positive final air leg for
every native `d_W>=50` and `|tan(phi)|<1/3`, since
`cG-sY=c(G-tan(phi)Y)>0`. The native eighteen-degree wedge bound gives
the strict slope inequality. This is a property of the observed record,
not a reduced glass/beam/geometry prior, but it is not asserted of every
scan in the original prior. It also does not imply that the earlier
signed legs or `P'(a)` are positive.

Equation (6) gives a positive-progress criterion for a scalar shooting
step without importing the small-wedge contraction: a verified lower
bound of its complete right-hand side on a candidate ray interval
establishes strict monotonicity on that interval. The first term must
remain correlated with the proposed hardware and the earlier ray family.
No complete whole-prior lower bound or optical root solve was obtained
here. Near critical exit, applying (5) to compatible bounded source/entry
positions also forces `cG-sY` to vanish at the matching rate; treating
the observation and latent direction as independent in (6) loses that
constraint.

## 5. Verification and scope

`python experiments/inverse_graph_control_2026_09_27.py` checks the
derivatives by differentiating the reverse map directly, reducing the
resulting rational numerators modulo the two unit-circle identities. It
also verifies both determinant factorizations, the strictly positive
curvature decomposition, the transfer derivative, and the signed-length
form of (4), including the screen-side identities (5)--(6). Deliberately wrong curvature, mixed-derivative and omitted
entry-family terms are rejected. No parameter tuple or optical sample
array is evaluated.

The source-bound report is
`experiments/results/constructive_turbo_2026_09_27/inverse_graph_control.json`.
The algebraic checks do not independently prove the order arguments or
the mapping of native priors to physical branch conditions. Those are
the explicit mathematical arguments above; this is not a Lean proof.

No completed fifteen-degree scan inverse, recovered optical record,
uniform contraction, or new archive classification follows. The change
to the research state is a precise obstruction to one proposed convex
shortcut and an exact test for the next possible scalar inverse step.
