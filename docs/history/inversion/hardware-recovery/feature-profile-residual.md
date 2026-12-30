> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FEATURE_PROFILE_RESIDUAL_2026_09_22.md)

# Full-record loss of a fixed five-feature profile

Fixing the five least-squares features is not equivalent to fitting the
full optical record within its input error. An exact physical construction
below forces full-record error **twice the input error**, although a
compatible physical system exists in the same fixed-free fiber. A separate
normal-cone bound supplies a deterministic finite factor `C eta` without
assuming the noisy features lie inside the feasible feature polytope.

These are profile results at fixed seven free coordinates and fixed rotors.
They do not solve the seven-coordinate search. No optical observation
array was generated, read, or fitted. Implementation and nonoptical controls:
`risley_lattice/feature_profile_residual.py`,
`experiments/feature_profile_residual_control.py`, and
`constructive_turbo_2026_09_22/feature_profile_residual.json`.

## 1. An exact physical factor-two obstruction

Use three glasses of index `3/2`, distance `d=100`, gap `6`, zero source
positions and normal incident beam. Set the first two wedge sines to zero,
and the last to `a in [0,1/80]`. Keep physical-order speeds

\[
 (N_1,N_2,N_3)=(2.7,1.2,0.5)\ \mathrm{Hz}.
\]

and all phases zero. These speeds satisfy the broad signed and absolute
separation conditions. The true system has all three wedges zero; the
candidate has the same free coordinates and only its last wedge nonzero.
Zero wedges are allowed by the five-feature chart. This example does not
satisfy a blind three-nonzero-line amplitude hypothesis, and does not claim
to obstruct that separate rotor initializer.

At the last prism, write `s` for the signed rotating wedge sine. The exact
outgoing air sine and workpiece coordinate are

\[
 v(s)=\frac{(n^2-1)s}
 {n\sqrt{1-s^2}+\sqrt{1-n^2s^2}},\qquad
 h(s)=\frac{100v(s)}{\sqrt{1-v(s)^2}},\qquad n=3/2.
\]

Both are odd continuous functions on `|s|<=1/80`. The square-root and
forward margins are positive there. For example, the denominator is at
least `n(1-a)+(1-na)>0` and this gives a uniform outgoing-sine upper bound
strictly below one. The first two flat normal prisms leave position and
air tangent zero, so this last-prism formula is the exact full-system
coordinate, not a Taylor approximation.

On native samples `t_k=k/20`, `k=0,...,199`, set

\[
 X_k=h(a\cos(2\pi k/40)),\qquad
 Y_k=h(a\sin(2\pi k/40)).
\]

These formulas specify the construction symbolically; no coordinate array
is evaluated. The map `k -> k-10 mod 200` is a permutation and changes
cosine to sine. Consequently the two arrays have equal maximum absolute
value, denoted `eta(a)`. The map `k -> k+20 mod 200` changes the sine sign;
oddness of `h` proves that the Y mean is exactly zero.

The three speeds have native DFT bins `27,12,5`. Their sine columns are
orthogonal to the constant column, so the fitted Y constant in the
constant-plus-three-sine least-squares design equals its mean. Consider
the symbolic noisy record

\[
 y_k=(X_k,-Y_k).
\]

It has exactly the same selected five features as the candidate record
`(X,Y)`: the entire X record is unchanged and both fitted Y constants are
zero. Thus the candidate is a fixed point of the projected five-feature
iteration. Under the separately proved `q<1` hypothesis on this fiber it
is the unique fixed point, regardless of boundary concerns.

The true zero-wedge record is identically zero, so its per-axis native sup
error is `eta(a)`. The candidate has zero X residual and Y residual `-2Y`:

\[
 \|y-F(\hbox{candidate})\|_\infty=2\eta(a),\qquad
 \|y-F(\hbox{truth})\|_\infty=\eta(a).
\]

This includes the provisional error `eta=10^-5`. Indeed, `eta(a)` is the
maximum of finitely many continuous functions, and `eta(0)=0`. At `a=1/80`,
the `k=0` cosine equals one. Since the denominator defining `v(a)` is at
most `n+1`,

\[
 h(a)\ge100(n-1)a=5/8.
\]

The intermediate value theorem therefore gives an admissible nonzero
`a<=1/80` with `eta(a)=10^-5`, or any prescribed value in `(0,5/8]`.
This existence statement requires no root search or optical evaluations.

The obstruction concerns fixing these selected least-squares features. It
does not obstruct a full-record solver: the compatible zero-wedge system
is already available in the same fiber. Leaving appropriate feature slack
or minimizing the physical full-record residual remains a different task.

## 2. A boundary-safe normal-cone identity

Let `K` be the convex feasible five-feature polytope, with the Hilbert norm
used by its projection. Fix the free hardware and rotors. Let `F:K->H` be
the exact record map, `P:H->R^5` its exact selected linear feature extractor,
and

\[
 r(z)=PF(z)-z,\qquad \operatorname{Lip}(r)\le q<1.
\]

Suppose `y=F(z_*)+e`, with `z_* in K`, and let `z_b` be the unique fixed
point of

\[
 z\longmapsto\Pi_K\{Py-r(z)\}.
\]

No assertion that `PF(z_b)=Py` is made. Put

\[
 d=z_b-z_*,\quad n=P(y-F(z_b)),\quad
 a=\|d\|,\quad b=\|n\|,\quad \nu=\|Pe\|.
\]

Projection optimality gives `n in N_K(z_b)`. Since `z_* in K`,
`<n,d>>=0`. Furthermore `d+n=Pe-[r(z_b)-r(z_*)]`, and hence

\[
 \boxed{a^2+b^2\le(\nu+qa)^2.}
\]

Equivalently, with `h=1-q²`,

\[
 h(a-q\nu/h)^2+b^2\le\nu^2/h.
\]

For any nonnegative `rho,ell`, the support function of this ellipse gives

\[
 \rho a+\ell b\le\nu\,
 \frac{q\rho+\sqrt{\rho^2+\ell^2(1-q^2)}}{1-q^2}.
\]

This joint constraint retains the relation between the displacement and
the boundary normal. Bounding both independently by `nu/(1-q)` discards
that information. In particular the pure-normal factor is
`ell/sqrt(1-q²)`, rather than `ell/(1-q)`.

## 3. A full native sup bound with projection cancellation

Choose any fixed right inverse `E` of `P`, so `PE=I`, and set `Q=I-EP`.
For record row `j`, suppose rigorous supplied bounds give

\[
 \|Pe\|\le p\|e\|_\infty,\quad
 \|Q_j\|_1\le\lambda_j,\quad
 \|D(Q_jF)\|\le\rho_j,\quad \|E_j\|\le\ell_j
\]

throughout `K`. Feature row norms are dual to the projection norm. Then

\[
 y-F(z_b)=Qe-Q\{F(z_b)-F(z_*)\}+En.
\]

Convexity of `K`, the derivative bound, and the normal-cone ellipse yield

\[
 |y_j-F_j(z_b)|\le C_j\eta,
\quad
 \boxed{C_j=\lambda_j+p\,
 \frac{q\rho_j+\sqrt{\rho_j^2+\ell_j^2(1-q^2)}}{1-q^2}},
\]

when every input coordinate has absolute error at most `eta`. Uniform
axis-wise row caps give a bound on the complete native record, including
boundary fixed points. The complementary derivative `D(QF)` retains the
exact `EP` cancellation; it is not replaced by a full-model Lipschitz
constant in the noise term. It may include physical Y leading terms that
the selected X-only features do not use. Those terms cannot be discarded.

For finite iteration, let `D_K` bound the feature diameter and let each
executed update remain in `K` and differ from the exact projected update
by at most `mu`. The distance to `z_b` after `m` updates is at most

\[
 \epsilon_m=q^mD_K+\mu\frac{1-q^m}{1-q}.
\]

If `L_j` bounds `||DF_j||` on `K`, the returned record residual is at most
`C_j eta + L_j epsilon_m`. The per-update budget must include feature
evaluation and projection errors. The code implements this conditional
finite bound, not a new optical execution certificate.

## 4. Correlated Hilbert/RMS alternative

If `E=P*(PP*)^-1`, then `Q` is an orthogonal projection. Let `p>=||P||`,
`ell>=||E||`, and `rho>=||D(QF)||` in the declared record/feature Hilbert
norms. Write `u=||EP e||`, `v=||Qe||`, so `u²+v²=||e||²` and `nu<=pu`.
The squared residual is bounded by

\[
 \ell^2 b^2+(v+\rho a)^2.
\]

If `rho²>=ell²(1-q²)`, substitution of the normal-cone inequality gives a
convex quadratic in `a`, whose extrema are its endpoints. Thus

\[
 \boxed{\|y-F(z_b)\|\le
 \sqrt{\max\{\ell^2p^2,\,1+\rho^2p^2/(1-q)^2\}}\,\|e\|.}
\]

No interior assumption is needed. For the remaining case, parameterize the
ellipse by `s in [-q,1]`. A finite rational interval cover bounds the
largest eigenvalue of the two-by-two positive matrix associated with

\[
 \begin{pmatrix}
 \ell p\sqrt{1-s^2}/\sqrt{1-q^2}&0\\
 \rho p(q+s)/(1-q^2)&1
 \end{pmatrix}.
\]

The implementation bounds each complete scalar interval; it does not
infer a maximum from sampled points. The scalar control `F(z)=(z,z)`,
`P=(1,0)` has exact RMS factor `sqrt(2)` and sharp per-axis sup factor two.
An orthogonal linear fit gives RMS factor one. These RMS conclusions must
not be reported as per-point sup conclusions.

## 5. What this does and does not close

The constants are explicit in `E,P,D(QF),q` and the update error. They are
supplied certificate obligations, not yet instantiated as a useful uniform
full-prior optical residual multiplier. Exact rational nonlinear scalar
controls include projected boundary points; native-index/root-of-unity
controls verify the physical obstruction's sample symmetries. No optical
records or parameter searches are used.

This establishes the loss incurred by a fixed five-feature profile and a
way to certify its full-record residual. It does not prove that this profile
attains the input noise level, and does not find or eliminate the seven
remaining free hardware coordinates.
