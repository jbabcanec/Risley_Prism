> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md)

# Exact terminal-rotor reconstruction, and the upstream confinement still missing

September 17, 2026. T5-only mathematical audit. Latest HANDOFF.md, DIARY.md,
regular optical bounds and existing physical-dictionary sector geometry were
read. No optical evaluation, inverse decision, observation array, archive
input or recovery run. All frozen sources remain unchanged.

## Outcome relative to the fixed gate

The terminal unique quartic gives an exact conditional reconstruction of the
last physical rotor, including its zero-wedge stratum and deterministic
observation bands. At fixed terminal speed, the noisy inner problem becomes
two planar convex feasibility problems. This is more explicit than treating
each last-sample normal as an unrelated optical unknown.

It **does not remove the unknown upstream dependence**. Fifteen original
physical coordinates remain in the outer domain, and their complete compatible
set has not been confined. The terminal transformation preserves the full
observation Jacobian's rank and right kernel. Its conditional uniqueness is
therefore not an upstream injectivity theorem. T5 remains open; this note
does not assert a tractable complete full18 inverse or count a conditional
reconstruction as closure.

## 1. Retain the complete upstream arguments

Let xi contain all original coordinates except `(N3,ax3,ay3)`: the first two
rotor triples, all three indices, both geometry distances, and four source
coordinates. Thus xi has fifteen physical coordinates. At each retained time
the ordered first two prisms give the incoming state `(x,p)` of prism three
on each axis. These states are functions of xi, not measurements or supplied
truth. The third index and workpiece distance G also belong to xi.
If any upstream axis/time fails the original strict physical guards, that xi
has no compatible terminal explanation.

For each scalar observation interval `I_r=[y_r-eta_r,y_r+eta_r]` contained
in `[-50,50]`, define

\[
 M_r(\xi)=\{m:\ m\text{ satisfies the one-axis physical prior and}
                 \ F_r(\xi,m)\in I_r\}.
\]

Use the independent projected bound `|m|<=tan(18 degrees)` at this stage;
the actual two-axis rotor restrictions are restored below. The theorem in
[REGULAR_OPTICAL_BOUNDS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md)
makes `M_r` empty or a closed interval, with

\[
 \operatorname{diam}M_r\le(85/288)\operatorname{diam}I_r.
\]

Its endpoints can be characterized by the guarded quartic and permitted slope
endpoints. If an output endpoint is not attained, clip to the actual
attainable range. In particular, requiring a root at the observation center
is incorrect for noisy data: the attainable output range can meet `I_r`
without containing `y_r`.

Map the interval monotonically by `s=m/sqrt(1+m^2)` to obtain a normal interval
`S_r(xi)`. Pair the two axes at time `t_k` into the rectangle

\[
 R_k(\xi)=S_{k,x}(\xi)\times S_{k,y}(\xi)\subset\mathbb R^2. \tag{1}
\]

An empty scalar interval rejects that xi. No full optical existence follows
from nonempty rectangles until the common rotor conditions are imposed.

## 2. Complete noiseless reconstruction on the declared grid

Suppose `eta=0`, times are exactly `t_k=k/20`, and the record contains zero
and the first positive time. Every nonempty rectangle is then a single
complex normal `z_k=s_(k,x)+i*s_(k,y)`.

If `z_0=0`, physical rotor compatibility requires every `z_k=0`. In that case
`ax3=0`, while the complete original `N3` and `ay3` ranges remain compatible
with this terminal rotor. They cannot be selected arbitrarily and presented
as recovered coordinates.

If `z_0!=0`, put `lambda=z_1/z_0`. The necessary and sufficient rotor tests are

\[
 |\lambda|=1,\qquad z_k=z_0\lambda^k\quad\hbox{for every }k,  \tag{2}
\]

together with the exact physical amplitude, phase and speed priors. To state
those priors and reconstruct the native outputs, let

\[
 a_{\max}=\sin(18\pi/180),\qquad \phi_{\max}=18\pi/180.
\]

`z_0` must belong to one of the two opposite disk sectors

\[
 C_\sigma=\{z:\ |z|\le a_{\max},\ \sigma\Re z\ge0,
     |\Im z|\le\tan(\phi_{\max})\sigma\Re z\},\quad\sigma=\pm1.
                                                                  \tag{3}
\]

For nonzero `z_0`, these sectors are disjoint. Its sector sign gives

\[
 \alpha_3=\sigma\arcsin|z_0|,\qquad
 \phi_3=\operatorname{Arg}(\sigma z_0),\qquad
 N_3=\frac{20}{2\pi}\operatorname{Arg}\lambda.                \tag{4}
\]

Angles are converted to native degrees on output. The speed guard is
`|Arg lambda|<=7*pi/20`: the original `|N3|<=7/2` puts the one-step phase
strictly inside `(-pi,pi)`, so there is no hidden integer-frequency alias.
Zero speed and collisions with either earlier speed are retained.

Equations (2)--(4), together with the conditional physical quartics, are
equivalent to the complete noiseless terminal rotor. Constant normal magnitude
alone is insufficient; all later recurrence tests must be retained.

This grid claim must not be applied to rounded timestamps as if they were
exact multiples. At arbitrary retained times, use the actual rotations in
Section 3. A sufficiently short known positive first lag still permits the
principal-argument speed readout, but later consistency uses those actual
times, not integer powers at a different grid.

## 3. Deterministic noise: a planar convex inner problem

For any fixed speed `N` in its full original range, let `Rot(theta)` be the
real two-dimensional rotation. The set of compatible initial normals is

\[
 Z_\sigma(\xi,N)=C_\sigma\ \cap\
       \bigcap_k \operatorname{Rot}(-2\pi Nt_k)R_k(\xi).       \tag{5}
\]

Each set in (5) is convex: a rotated rectangle, or a disk intersected with a
convex angular sector of width 36 degrees. Thus (5) is an exact planar convex
feasibility problem with linear inequalities and one Euclidean norm bound.
The two signs must both be retained. The origin belongs to both sectors and
correctly retains the zero-wedge, arbitrary-phase stratum.

The terminal rotor fiber at xi is exactly the union, over all allowed `N`
and both signs, of the points of (5), transformed back by (4)'s amplitude and
phase formulas. No independent per-time normal can be chosen outside this
common intersection. The deterministic componentwise observation bands are
preserved literally, without replacing their centers by exact outputs.

The two-sector prior geometry is already present in
[PHYSICAL_DICTIONARY_CERTIFICATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_DICTIONARY_CERTIFICATION.md)
for a weak-prism coefficient model. Here its radius is the exact sine amplitude,
and its rectangles come from the full nonlinear terminal inverse. There is no
weak-prism approximation or Taylor remainder in (5).

Searching or exactly projecting the remaining scalar speed in (5) is a further
task. On rational grids it admits the existing algebraic rotor representation;
this statement does not provide a useful uniform speed-projection cost. More
importantly, xi itself still varies over fifteen coupled unknown coordinates.

## 4. Why positive terminal twist does not solve the upstream problem

At a strict noiseless compatible point write the conditional inverse as
`mu_r(xi,Y_r)` and the physical rotor slope as `m_r(w)`, where
`w=(N3,ax3,ay3)`. Define the transformed residual

\[
 H_r(\xi,w)=m_r(w)-\mu_r(\xi,Y_r).
\]

Implicit differentiation gives

\[
 dH_r=\frac1{F_{m,r}}\,d(F_r-Y_r),\qquad F_{m,r}>0.         \tag{6}
\]

Therefore `DH=diag(1/F_m) DF`: rank and right nullspace are exactly unchanged.
This holds after imposing the actual shared rotor parameterization, not just
when treating sample normals independently. Positive partial derivatives at
fixed nuisance arguments rescale residual rows; they do not give a sign for
the total derivative after nuisance compensation.

Nor may four affine eliminations simply be subtracted from this fifteen-variable
outer description. Substituting terminal inverse normals generally destroys
the earlier affine dependence on source position and geometry. Conversely,
Cramer compensation changes the arguments held fixed in the terminal theorem.
The complete affine formulation remains an alternative exact representation.

## 5. The one-prism quartic is not a disguised rational quadratic

As a coefficient-only algebra check, specialize the symbolic terminal polynomial
to `x=0`, `B=n=3/2`, `p=1`, `G=50`, `Y=0`. Four times that polynomial is

\[
 f(m)=-5m^4+500m^3-12501m^2-400m+4.                        \tag{7}
\]

Its monic reduction modulo 7 is

\[
 m^4+5m^3+4m^2+3m+2.
\]

Exact enumeration of the seven possible linear roots and 49 monic quadratic
divisors finds none. A reducible quartic over a field must have a linear or
quadratic divisor, so this reduction is irreducible. Gauss's lemma and the
nonvanishing leading coefficient modulo 7 imply that (7) is irreducible over
the rationals. Thus one cannot assume these coefficient-specialized quartics
universally factor into rational polynomials of degree at most two.

This is a narrow algebraic limit, not an inverse-complexity lower bound or an
optical existence decision. No root of (7) was located or accepted as an
optical solution. The physical sign and prior guards remain necessary, and
quartics themselves are solvable algebraically. No Galois classification is
needed for the T5 question.

## Evidence and the unresolved obligation

[t5_terminal_rotor_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/t5_terminal_rotor_control.py)
checks the coefficient identity, exact finite-field irreducibility certificate,
synthetic rational rotor identities, zero/nonzero branch requirements and a
synthetic noisy-center trap. The source-bound report is
[t5_terminal_rotor_control.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_terminal_rotor_2026_09_17/t5_terminal_rotor_control.json).
No control evaluates an optical trajectory or decides an optical inverse.

This finishes the conditional terminal-rotor analysis. Complete finite-scan
confinement still requires accounting for every surviving xi, or a genuinely
stronger global elimination that controls its entire fiber. Equations (2) and
(5) specify the remaining condition; they do not establish that global
localization or its useful computational cost.
