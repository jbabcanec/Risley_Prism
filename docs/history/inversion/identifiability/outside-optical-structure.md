> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md)

# Reverse angular optics: a regular chart through critical transmission

September 17, 2026. This is an independent structural attack on the exact
reduced per-axis model, following `HANDOFF.md`, the latest `DIARY.md`,
`PRISM_ELIMINATION.md`, `RAY_TRANSFER_ELIMINATION.md`, and
`GLOBAL_INVERSE_DESIGN.md`. It uses symbolic mathematics only. No optical
forward evaluation, recovery run, archive replay, or optical solver decision
was performed. No additional archived failure is resolved by this note.

The substantive result is a uniformly regular **reverse angular chart**. The
critical square root of forward refraction becomes an explicit branch guard;
the reverse square root has radicand at least 69/100. A global finite-difference
bound follows with no positive critical-root margin. This is a possible tool
for global confinement, not confinement itself.

## 1. Exact reverse refraction, with every branch retained

Fix one prism, sample, and axis. Use the notation already established in
[PRISM_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PRISM_ELIMINATION.md): incoming unit air direction
`(x,z)`, outgoing unit air direction `(u,t)`, glass index `n`, and face normal
`(s,c)=(V/R,Q/R)`, where `c>0`, `s^2+c^2=1`.
Write `phi=atan(V/Q)`, `u=sin(psi)`, and `t=cos(psi)`. Angles in this note are
in radians. They are auxiliary coordinates, not replacements of native
degree-valued parameter tolerances.

The original prior gives

\[
 |\tan\phi|\le1/3,\quad c\ge16/17,\quad |s|\le1/3,
 \qquad 13/10\le n\le181/100.
\]

Define

\[
 h=cu+st=\sin(\psi+\phi),\quad
 \chi=ct-su=\cos(\psi+\phi),\quad
 d=\sqrt{n^2-h^2}.
\]

Then the exact backward formulas are

\[
 \boxed{x=ch-sd,\qquad B=sh+cd.} \tag{1}
\]

Here `B=sqrt(n^2-x^2)` is the positive glass component. The strict physical
exit still requires `chi>0`; its closed outer version requires `chi>=0`.
The incoming air direction must still satisfy its unit-circle condition and
the appropriate prior-derived positive forward bound. In particular, an
arbitrary outgoing angle passed through (1) need not yield `|x|<1`.

**Proof of equivalence.** The forward tangential equation is `cx+sB=h`.
The normal component is `cB-sx>0`; its square is `n^2-h^2`. Solving this
orthogonal two-by-two system gives (1). Conversely, (1) gives

\[
 x^2+B^2=n^2,\qquad cx+sB=h,\qquad cB-sx=d>0.
\]

On the entire output-angle/face-angle box,

\[
 d\ge\sqrt{n^2-1}\ge\sqrt{69}/10>4/5,
 \quad B\ge (16/17)(4/5)-1/3=107/255>0.
\]

Thus no sign choice for the flat-entry root has been lost. Together with the
incoming forward unit circle and `chi>0`, these equations reproduce precisely
the selected transmitted branch of the existing direction model. On an actual
physical trace the stronger existing bound `B>=4/5` remains available.

There is no division by `s`, a wedge magnitude, speed, spectral gap, or `chi`.
Zero wedges and speed collisions are included. Prism order remains explicit.
At `chi=0`, the backward formulas still have a regular radicand; replacing
the strict guard by its closure remains an outer enlargement, not a claim
that every such boundary point is physically attained inside the prior.

The normal contrast invariant from the earlier elimination note appears here
as

\[
 d^2-\chi^2=n^2-1.
\]

The new use is to choose the nonvanishing normal component `d`, rather than
the critical normal component `chi`, as the square root used for evaluation.

## 2. A global bound with no critical-root margin

Consider the convex domain

\[
 \mathcal D=\{(\psi,\phi,n):
 |\psi|\le\pi/2,\ |\phi|\le\arctan(1/3),\
 |\psi+\phi|\le\pi/2,\ 13/10\le n\le181/100\}.
\]

The strip constraint is exactly the closed transmitted sign condition in
these angle ranges. Formula (1) is smooth on a neighborhood of this domain;
its positive radicand does not depend on a distance from critical transmission.
Direct differentiation gives

\[
 \boxed{
 x_\psi=\frac{B\chi}{d},\qquad
 x_\phi=B\left(\frac\chi d-1\right),\qquad
 x_n=-\frac{s n}{d}.} \tag{2}
\]

Since `B>0`, `B<=n`, and `d^2=chi^2+n^2-1`,

\[
 0\le x_\psi\le1,\qquad
 -181/100\le x_\phi\le0,\qquad
 |x_n|\le13/24. \tag{3}
\]

For the first bound, `n^2 chi^2<=chi^2+n^2-1` follows from
`0<=chi<=1`. For the last,
`n/d<=n/sqrt(n^2-1)<=13/sqrt(69)<13/8` and `|s|<=1/3`.

**Global secant proposition.** Any two points of `D`, denoted with and without
a prime, satisfy

\[
 \boxed{|x'-x|\le |\psi'-\psi|
       +\frac{181}{100}|\phi'-\phi|
       +\frac{13}{24}|n'-n|.} \tag{4}
\]

Integrate (2) along the straight segment in the convex domain and use (3).
The statement includes `chi=0` at either endpoint. It does not assume that
the intervening reverse states are physical incoming air rays: (1)--(3) hold
on the whole convex chart, so this is not a hidden regular-path assumption.

At critical transmission, `x_psi=0`. The usual large forward derivative is
the inverse of a vanishing backward derivative. The optical relation is
regular in this chart even though the forward projection is singular. This
does not make the *parameter inverse from measurements* well-conditioned.

For use with rotor coordinates, the effective face angle is

\[
 \phi_x=\arcsin\!\left(\frac{a\cos\gamma}{\sqrt{1+a^2}}\right),
 \qquad
 \phi_y=\arcsin\!\left(\frac{a\sin\gamma}{\sqrt{1+a^2}}\right).
\]

These preserve the original shared rotor rather than treating both axes as
independent optical surfaces. Bound (4) does not remove the need to enforce
that rotor or the exact native prior.

## 3. A bounded concave root for global enclosures

On `n in [13/10,181/100]`, `h in [-1,1]`, the reverse root has Hessian

\[
 \nabla^2d(n,h)
 =-\frac1{d^3}
 \begin{pmatrix}h\\-n\end{pmatrix}
 \begin{pmatrix}h&-n\end{pmatrix}. \tag{5}
\]

It is negative semidefinite and rank at most one. Hence the root is concave
on this whole rectangle. Its Hessian operator norm obeys the rational bound

\[
 \|\nabla^2d\|_2
 =\frac{n^2+h^2}{d^3}
 \le\frac{42761}{5120}<\frac{1671}{200}. \tag{6}
\]

The numerator uses `(181/100)^2+1=42761/10000` and the denominator uses
`d^3>(4/5)^3`. For any center `v0=(n0,h0)` and point `v` in the rectangle,

\[
 d(v_0)+\nabla d(v_0)^T(v-v_0)
 -\frac{42761}{10240}\|v-v_0\|_2^2
 \le d(v)
 \le d(v_0)+\nabla d(v_0)^T(v-v_0). \tag{7}
\]

A numerical implementation must enclose the center root and derivative
outward. These are useful global tangent/quadratic envelopes, with constants
that remain bounded at critical exit. Concave interpolation over a cell's
vertices supplies another lower envelope. This differs from the forward
root `sqrt(1-h^2)`, whose curvature diverges at `|h|=1`.

Equation (7) is a proved enclosure primitive. Its ability to exclude large
parameter regions has not been measured. Products with the shared rotor and
unobserved angular states can still make a relaxation weak.

### The exact convex hull of this one root graph

There is a stronger concrete relaxation than separate tangent cuts. Let `C`
be any rectangle in this `(n,h)` domain, with its four vertices `v_j` and
exact corner values `d_j=sqrt(n_j^2-h_j^2)`. The convex hull of

\[
 \{(n,h,d):(n,h)\in C,\ d=\sqrt{n^2-h^2}\}
\]

is **exactly** the projection of

\[
 \begin{gathered}
 \lambda_j\ge0,\qquad\sum_{j=1}^4\lambda_j=1,\qquad
 (n,h)=\sum_{j=1}^4\lambda_jv_j,\\
 d\ge\sum_{j=1}^4\lambda_jd_j,\qquad d\ge0,
 \qquad \|(h,d)\|_2\le n.
 \end{gathered} \tag{7a}
\]

The last inequality is a second-order cone constraint. To prove exactness,
concavity puts the graph above every corner interpolation. The smallest
corner interpolation at a given `(n,h)` is its lower convex envelope: any
convex combination of arbitrary graph points can be replaced by corner
combinations at no greater height. That minimum and the graph point at the
same `(n,h)` both belong to the convex hull. Their entire vertical segment
therefore belongs to it; the second-order cone gives precisely the upper
endpoint. This proves both containments.

For the full symmetric rectangle `h in [-1,1]`, the two corner values at a
fixed `n` coincide. The lower constraint simplifies to

\[
 d\ge\frac{n_+-n}{n_+-n_-}\sqrt{n_-^2-1}
       +\frac{n-n_-}{n_+-n_-}\sqrt{n_+^2-1},
 \quad n_-=13/10,\ n_+=181/100. \tag{7b}
\]

The identity is the convex hull of **this root graph only**. Coupling roots
to trigonometric rotors, material sharing, ray equations and positions
introduces further nonconvex products; the combined relaxation is not claimed
exact. Certified computation may use isolated algebraic corner values, or
outward lower bounds on them for a sound outer relaxation. Ordinary rounded
corner constants must not silently be interpreted as exact certificates.
This observation was suggested by the parent research agent and independently
proved here.

## 4. Exact symplectic identity for the affine position coefficient

For fixed face geometry and glass index, write the forward momentum map as
`u=f(x)`. Differentiate

\[
 Qx+V\sqrt{n^2-x^2}=Qu+V\sqrt{1-u^2}.
\]

On the strict branch,

\[
 f'(x)=\frac{tD}{BE}=\frac1A,
 \quad D=QB-Vx,\quad E=Qt-Vu,
 \quad A=\frac{BE}{tD}. \tag{8}
\]

Here `A` is exactly the affine position transfer coefficient already derived
in [RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md). Thus a prism
and its following propagation have the triangular canonical map

\[
 (P,x)\longmapsto (A(x)P+g(x),f(x)),\qquad
 \det D(P_{\rm next},u)/D(P,x)=A f'=1. \tag{9}
\]

Composing all three ordered prisms gives `K=A3*A2*A1` and

\[
 K=\frac1{(f_3\circ f_2\circ f_1)'(x_0)}.
\]

This proves strict monotonicity of the angular map for fixed optics. The
existing `K<=11/2` gives derivative at least `2/11` on the original incoming
beam prior wherever the strict forward map is defined. It is a ray-input
statement for fixed hardware, not
a lower singular-value bound for the eighteen-parameter observation map.
At critical exit the ordinary forward derivative need not be finite, so
(9) is asserted on the strict branch; the reverse relations extend to its
closed boundary.

Hamilton's characteristic-function theory supplies the classical context:
[original 1830 supplement](https://www.maths.tcd.ie/pub/HistMath/People/Hamilton/Rays/FstSup.pdf).
Equations (1)--(9) and the numerical constants here are derived directly for
this repository's per-axis model; no general optics theorem is being used to
silently replace its specified physics.

## 5. Explicit bidirectional lifted block

An exact polynomial implementation need not evaluate inverse trigonometric
functions. For each sample and prism, retain the incoming unit pair `(x,z)`
and outgoing unit pair `(u,t)`. Retain the exact shared sampled rotor from
the existing all18 graph. For one axis its normal block is

\[
 Q^2=1+W^2,\quad R^2=1+a^2,\quad V^2+W^2=a^2,
 \quad Rc=Q,\quad Rs=V,\quad Q,R>0.
\]

`R` is the normal normalization in this paragraph; the reverse root is still
`d`. Using the prescribed rotor rather than only its norm identity is
essential. Both axes share that rotor and the physical glass index.

Add the quadratic reverse block

\[
 \begin{aligned}
 h&=cu+st,& \chi&=ct-su,\\
 d^2+h^2&=n^2,& d&>0,\\
 x&=ch-sd,& B&=sh+cd,\\
 x^2+z^2&=1,&u^2+t^2&=1.
 \end{aligned} \tag{10}
\]

Retain `z>=delta_(i-1)`, `t>=delta_i`, and the original strict `chi>0`.
The redundant bounds `d>=4/5`, `B>=4/5`, and the original coordinate bounds
are valid strengthening constraints on physical traces. Retain all original
prior bounds and branch requirements; a closed search relaxation can use
`chi>=0` but cannot interpret a boundary-only feasible point as strict
physical existence. Equations (10) introduce no inverse of `chi`.

Let `P` be the position on this prism's flat entry plane, `Pnext` the
position on the next flat plane, and `G` its following air distance (`gap`
for prisms 1 and 2, `d_W` for prism 3). Introduce

\[
 L=BP+3x,\qquad Z=td,\qquad J=Gu,
 \qquad P_{\rm next}Z=\chi L+Jd. \tag{11}
\]

Every equation has degree at most two in the lifted variables. Because

\[
 Z=td\ge(4/5)\delta_i>0,
\]

(11) has exactly the unique forward position given by the original plane
intersection formulas. It stays nonsingular when `chi` approaches zero.
It allows the original model's signed path lengths. A positive-path-length
restriction is not added.

Join the blocks in **physical order** by `(u_i,t_i)=(x_(i+1),z_(i+1))`
and `Pnext_i=P_(i+1)`. The initial beam is a common unknown per axis: using
its exact tangent coordinate `b`, impose `x0=b*z0`, `x0^2+z0^2=1`, `z0>0`
and `P1=beam_position+6*b`. The beam tangent and all rotor quantities must
retain their exact transformations of the native prior, as in the existing
exact graph; the rational outer bounds used in this proof do not replace it.
At the workpiece, impose the original observation inequalities with their
declared deterministic allowance.

The final outgoing pair `(u3,t3)` is latent at every sample. All three speeds,
all wedge/phase coordinates, all glass indices, both distances, both beam
angles, and both beam positions remain unknown and must be reconstructed or
bounded in their original units. Neither incoming nor final rays are supplied
from synthetic truth. The three per-sample reverse constraints enforce one
common unknown incoming beam across time; they are constraints, not extra
measured data.

Thus (10)--(11) supply a complete one-prism block which can replace the
direction/position internals in the current graph while retaining the
existing exact prior, rotor, sample, and accuracy contract. Equivalence follows
from section 1 and the positive denominator in (11). This note does not
construct or run a new compiler or solver. The uniformly regular functions
underlying (10) make the enclosures in sections 2 and 3 applicable; merely
lifting these equations into a larger relaxation does not ensure its strength.

## 6. What this changes in a full18 inverse, and what it does not

One possible global search uses outgoing angular states as bounded latent
variables. Apply (1) backward at each ordered prism, impose incoming/outgoing
unit-circle or angle consistency, and require the reconstructed initial beam
angle to be the same unknown across every sample. Retain the exact shared
rotors, glass indices, both unknown beam angles, and all geometry/source
coordinates. Use the existing **forward affine position composition** to
compare with observations. Reconstructing positions backward by dividing by
`A` would reintroduce the critical singularity and defeats this proposal.

This gives a direction relation with safe reverse radicals and explicit
strict branch guards. The earlier quadratic Snell graph already eliminates
the exit-root variable algebraically; this note does not claim a new smaller
quadratic graph. Its extra result is the regular chart and global bounds
(4), (6), and (7), which can guide certified enclosures of that graph.

The final outgoing angles are unobserved in the present single-workpiece
scan. Reverse propagation therefore does not directly strip off an unknown
last prism. Unknown optical parameters, unknown angular states, and shared
time evolution must still be confined jointly. In particular, monotonicity
in ray momentum is not monotonicity in the full parameter vector.

Classical wave layer stripping uses richer data. For example,
[Andresen, Krogstad and Skaar (2011)](https://arxiv.org/abs/1102.0474) reconstruct
successive layers using time-localized reflections synthesized from reflectance
over a frequency interval. The recorded scan time here indexes rotor motion;
it is not time of flight separating interface reflections. That algorithm's
causal separation is absent. Invoking its uniqueness or peeling procedure for
these observations would therefore add an unsupported measurement assumption.

Zero wedge still makes its speed and phase invisible, and the flat-plate
glass/source ambiguity remains. Exact speed collisions require no exceptional
case in these optical identities. Physical order is retained throughout.
No claim of all-case unique recovery, practical runtime, new archive accuracy,
or population-wide global confinement follows. The defensible next use is a
verified reverse-chart enclosure in the existing all18 global exclusion
framework, subject to the standing restriction on optical experiments.

## 7. Verification scope

An exact standard-library rational sparse-polynomial check passed nine
identities: the reverse rotation norm, tangential and normal equations, both
angle derivative identities after clearing `d`, the three Hessian entries,
and the factorization used for `x_psi<=1`. Four exact rational comparisons
checked the positive `B` bound, reverse-root margin, Hessian constant and
index derivative constant. The initial attempt to use SymPy found it absent
from the bundled runtime; no dependency was installed, and the completed
controls used only `fractions.Fraction`. The reproducible control is
[outside_reverse_optics_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/outside_reverse_optics_control.py);
its source-bound report is
[reverse_optics_control.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/outside_2026_09_17/reverse_optics_control.json).
The report binds this note, the control source and the three supporting local
derivation notes. No frozen historical evidence was overwritten.

These checks concern free polynomial algebra and rational constants. The
convex-domain argument, original-model equivalence, cone-hull proof and
physical-prior mapping are mathematical derivations in this note, not a new
Lean formalization or executed optical certificate.
