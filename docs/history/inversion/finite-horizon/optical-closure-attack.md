> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_OPTICAL_CLOSURE_ATTACK_2026_09_17.md)

# Exact quadrature compression defeats finite-grid uniqueness in a regular moving family

September 17, 2026. Mathematical T5 attack after reading HANDOFF.md, DIARY.md
and T5_SPRINT_VERDICT_2026_09_17.md. Exact scalar, polynomial and formal
replication controls only. No optical evaluation, inverse decision, observation
array, archive input or recovery run. Earlier frozen artifacts are unchanged.

## Result and completion verdict

There is a strictly physical, nonconstant, entirely moderate-output family in
the original full18 prior with physical speed order `(1,1,-3)` Hz for which
the complete exact 20 Hz scan contains only **ten independent scalar output
slots**, despite visiting twenty distinct joint rotor configurations. Eleven
other native parameters vary independently. A topological argument therefore
gives two explanations with identical sampled scans and native maximum
distance `0.02`. Every estimator has worst-case error at least `0.01` at their
common exact observation.

This is a new exact quadrature/reflection compression, beyond counting repeated
joint configurations in ATTACK_FINITE_DATA_2026_09_17.md. It includes a moving
counterrotating layer with different speed magnitude; the first two speeds
still collide. No claim about three distinct speeds is made. The whole family
has all-time exit roots above `0.99` and outputs below `14` in magnitude, so
removing critical boundaries does not remove this obstruction.

**T5 remains open.** This is a substantial obstruction to uniqueness, not a
complete inverse or a classification of arbitrary observations. A complete
confinement algorithm must retain the resulting fibers and report their
accuracy limitation. It still needs the unresolved global nonlinear query.

## 1. Exact scalar optical reflection

Use the exact per-axis prism coordinates from RAY_TRANSFER_ELIMINATION.md:

\[
 B=\sqrt{n^2-x^2},\quad c=\sqrt{1-s^2},\quad m=s/c,
 \quad g=x/B,\quad h=cx+sB,\quad\chi=\sqrt{1-h^2},
\]
\[
 u=ch-s\chi,\quad v=sh+c\chi,\quad q=u/v,
 \quad A=(1-mq)/(1-mg),
 \quad p^+=A(p+3g)+Gq.                                  \tag{1}
\]

Reflection `(x,s,p)->(-x,-s,-p)` preserves `B,c,chi,v,A` and reverses
`h,m,g,u,q,p^+`. It preserves every strict physical guard. Applying this
identity through all three prisms, in their original order, proves that
reversing every projected normal reverses the output when the incoming beam
angle and source position are zero. No prism permutation, equal glass,
paraxial approximation or positive internal path-length assumption is used.

The two axes use the same scalar map with projected normals

\[
 s_{x,i}(t)=\sin\alpha_i\cos(2\pi N_it+\phi_i),\qquad
 s_{y,i}(t)=\sin\alpha_i\sin(2\pi N_it+\phi_i).             \tag{2}
\]

Thus identical projected-normal inputs give identical axis outputs when their
beam angles and source positions agree. This is an exact property of the
mathematical model in fmodel.py; its floating approximations are separate.

## 2. Congruence theorem for the exact grid

Let `M` be a positive multiple of four. Choose signed integers `p_i` all in
the same odd residue class `r in {1,-1}` modulo four, and put

\[
 N_i=20p_i/M,\qquad t_k=k/20.                              \tag{3}
\]

Retain the original speed bound `|20p_i/M|<=7/2`. The three phases in (2)
are independent and otherwise arbitrary. Fix both beam angles and both source
positions to zero. Write `X_k,Y_k` for the two mathematical output axes.
At every parameter choice for which these samples are physical,

\[
 Y_k=X_{k-rM/4},\qquad X_{k+M/2}=-X_k,\qquad X_{k+M}=X_k. \tag{4}
\]

For the first identity, the angle shift is `-r*p_i*pi/2`, congruent to
`-pi/2` for every prism, so cosine becomes sine. The second uses odd `p_i`:
a half-period reverses all projected normals, and (1) supplies the output
reflection. The last identity is ordinary periodicity. These are identities
between the same ordered physical system at different times.

Consequently the entire record at integer grid indices is a fixed signed
replication of the `M/2` scalar entries

\[
 (X_0,\ldots,X_{M/2-1}).                                  \tag{5}
\]

This is an upper bound on the number of independent output coordinates;
it does not assert that the retained entries are themselves independent.
Repeated configurations may reduce the count further.

The zero beam/source restriction is essential for the half-period output
reflection. With equal nonzero beam/source coordinates on both axes, the
quadrature identity still holds, but the output is generally not odd under
the half-period. Nor may mixed residue classes be silently admitted in (4).

## 3. An explicit eleven-dimensional original-prior cube

In the repository's full18 coordinate order, take

\[
 \theta_0=(1,1,-3,\;1,1,1,\;0,0,0,\;
 3/2,3/2,3/2,\;100,6,\;0,0,0,0).
\]

Fix the three speeds and the four beam/source coordinates. Independently vary
the eleven native coordinates `(ax1..3,ay1..3,ng1..3,d_W,gap)` by at most
`epsilon=1/100`. Call this cube `C`. It is strictly inside every original
prior bound. Every wedge lies in `[0.99,1.01]` degrees, every index in
`[1.49,1.51]`, and all three speeds are nonzero. The first two layers have
speed `1`; the last has speed `-3`. No ordering is changed.

Here `M=20`, `p=(1,1,-3)`, `r=1`. All twenty joint rotor configurations are
distinct, since the first rotor itself has exact period twenty grid steps.
Yet (4) makes the full two-axis scan a signed replication of only ten scalars.
The earlier necessary condition of eight distinct joint configurations is
therefore insufficient even on this highly regular family.

The fixed witness coordinates are not calibrated information supplied to an
inverse solver. A subfamily is enough to prove a worst-case obstruction in
the larger full18 unknown-parameter problem.

### Uniform all-time physicality and moderate outputs

The older small-angle theorem already proves all-time validity. The following
stronger elementary bounds show that the family also stays far inside the
moderate-output class. At any time and on either axis,

\[
 |s_i|<1/50,\qquad 149/100\le n_i\le151/100.
\]

Starting with `x_0=0`, inductively

\[
 |x_i|\le i(151/5000),\qquad |h_i|\le i(151/5000)<1/10.
                                                                  \tag{6}
\]

To avoid assuming transmission in this induction, first bound
`|h_i|<=|x_(i-1)|+n_i|s_i|<1/10`. It gives `chi_i>99/100` and
`c_i>99/100`, hence

\[
 v_i>(99/100)^2-(1/50)(1/10)=9781/10000>19/20.
\]

The physical outgoing ray is now established. The identity
`u-x=s(D-chi)` with `D=sqrt(n^2-h^2)` and `0<D-chi<n`
gives `|u-x|<=n|s|`, closing (6). Also `B>1`, so

\[
 |g|<1/10,\quad |q|<1/9,\quad |m|<1/40,
 \quad 1-mg>399/400,\quad 0<A<101/100.                   \tag{7}
\]

For the gain bound, divide `1+1/(40*9)` by `1-1/(40*10)`;
the result is below `101/100`. This bounds the actual positive gain; it does
not replace signed propagation by a positive path-length assumption.
With `p_1=0`, `gap<=601/100` and `d_W<=10001/100`, (1) gives

\[
 |p_2|<(101/100)(3/10)+(601/100)/9<1,
\]
\[
 |p_3|<(101/100)(1+3/10)+(601/100)/9<2,
\]
\[
 |X(t)|,|Y(t)|<(101/100)(2+3/10)+(10001/100)/9<14.         \tag{8}
\]

Every point of the whole cube is strictly physical at every real time, with
all exit roots above `0.99`; its complete ideal output lies in `(-14,14)^2`.

### Every scan in the cube is nonconstant

At zero time, every horizontal projected normal exceeds `1/60`, since
`sin(0.99 degrees)cos(0.01 degrees)>1/60`. For an explicit scalar certificate,
use `31/10<pi<22/7`, `sin z>=z-z^3/6` and `cos z>=1-z^2/2`.
The exact same-sign deflection
identity used in REGULAR_SIGNED_CONE gives

\[
 x_3\ge\sum_i(n_i-1)s_{x,i}>49/2000.
\]

All ray slopes, glass slopes and signed-transfer contributions are then
nonnegative; the initial position is zero. Hence

\[
 X_0\ge d_Wq_3>d_W x_3>
 (9999/100)(49/2000)=489951/200000>2.                     \tag{9}
\]

Equation (4) gives `X_10=-X_0<-2`. Thus every member, including both members
of the ambiguous pair below, has a nonconstant sampled scan. This conclusion
does not rely on a spectrum, an optical trace, or an unspecified generic point.

## 4. Quantitative ambiguity and local fibers

The exact optical map is real analytic on a neighborhood of `C`, by the
uniform strict guards. Let `G:C->R^10` retain the ten entries in (5).
Let `J` insert the eleven varying native coordinates, and parameterize the
cube boundary from the Euclidean sphere `S^10` by

\[
 b(v)=\epsilon v/\|v\|_\infty,\qquad
 H(v)=G(\theta_0+Jb(v)).
\]

Borsuk--Ulam gives `H(v)=H(-v)` for some `v`. This is the same topological
theorem and cube-boundary argument used and sourced in
[ATTACK_FINITE_DATA_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_FINITE_DATA_2026_09_17.md).
The signed replication (4) then gives

\[
 F(\theta_+)(k/20)=F(\theta_-)(k/20)\quad\hbox{for every integer }k,
 \qquad \|\theta_+-\theta_-\|_\infty=2\epsilon=0.02.       \tag{10}
\]

No pair or common scan is located. At this common ideal observation every
estimator has worst-case native maximum error at least `epsilon=0.01`, by the
triangle inequality. Extending duration or sample count while keeping the
same exact 20 Hz grid does not remove this obstruction. It says nothing about
whether the two explanations agree away from that grid.

There is also an open dense maximal-rank locus in the eleven-dimensional
cube interior. There the local exact compatible fiber has dimension at least
`11-10=1`, by analyticity and the constant-rank theorem. This does not give a
uniform excursion for an arbitrarily specified central fiber. The quantitative
`0.01` worst-case bound comes from the separate boundary argument (10).
Here regularity means strict optical roots and positive forward/intersection
guards, not an injective full18 observation Jacobian. Indeed its restriction
to eleven tangent directions has rank at most ten, so the full Jacobian has
a nonzero kernel at these cube-interior points. No member is asserted to be
one of the previously certified locally injective archived cases.

Within this eleven-parameter construction, a dimension obstruction requires
`M/2<11`, hence `M<=20`. Under the original speed bound, signed integers in
one odd residue class then permit at most two distinct speeds. This proof
cannot claim a noiseless three-distinct-speed counterexample by enlarging `M`
without also redoing the dimension count.

## 5. Exact-grid and stored-time claims remain separate

The theorem (10) is for exact rational timestamps `k/20`, not rounded stored
timestamps. Its chosen speeds `1,1,-3` are themselves exactly representable,
but that does not make every stored timestamp rationally equal to `k/20`.

The uniform normal sensitivity in OUTSIDE_OBSERVABILITY gives constants
`(1352,1208,1043)`. On this cube `|sin alpha_i|<1/50`, so its time-Lipschitz
constant is at most

\[
 L=\frac{44}{7\cdot50}(1352+1208+3\cdot1043)
   =125158/175<716.                                     \tag{11}
\]

For any alternative times with `delta_t=max|t_tilde_k-k/20|`, the mathematical
output discrepancy of the exact-grid pair is at most `2L delta_t`.
At the midpoint of their alternative-time mathematical outputs, deterministic
allowance `L delta_t` retains both explanations and the same `0.01` floor.
At one endpoint's clean mathematical output, allowance `2L delta_t` suffices.
These are existence statements about mathematical observations; none was read,
constructed or evaluated here. No exact equality of the stored-time outputs,
or certified comparison with floating `core.fast_forward`, is inferred.

## 6. What the closure attack did and did not remove

The exact terminal quartic, shared-index equations and source-gain identities
remain valid. They cannot turn this family's ten scalar measurements into
eleven independent constraints. Conditional last-face uniqueness and positive
roots coexist here with entire regular compatible fibers. The global inverse
must preserve those explanations, rather than enforce an artificial full-rank
or distinct-frequency requirement.

The result does not remove the coupled upstream nuisance parameters on ordinary
nonresonant scans. It is neither a lower bound on the runtime of complete
feasibility nor a replacement for the fixed T5 completion gate. The full
nonlinear finite-scan confinement problem remains unresolved.

## Reproducible evidence

[t5_optical_closure_controls.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/t5_optical_closure_controls.py)
checks exact reflection polynomials, rotor congruences, the rank-ten formal
signed replication map, native cube bounds, all-time scalar margins, the
nonconstant-output floor and timestamp-perturbation coefficient. Its source-bound
report is
[optical_closure_controls_corrected.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_optical_closure_2026_09_17/optical_closure_controls_corrected.json).
No optical model is imported or evaluated. These controls check the algebra and
scalar proof ingredients, not a full machine formalization of Borsuk--Ulam or
the complete mathematical proof.

The initial run failed one scalar check because its lower bound `pi>3` was
too weak to prove the stated zero-time normal floor. The corrected control
uses `pi>31/10`. The initial source, proof and failed report are preserved in
the same result directory; no optical trajectory was evaluated in either run.
