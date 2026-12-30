> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GENERIC_AFFINE_RANK_V26_2026_09_27.md)

# Generic four-affine rank on the complete seven-degree nonlinear prior

September 27, 2026. New v26 work; v1-v25 remain unchanged. This is an
analytic theorem about the exact mathematical original model and its fixed
200-row-per-axis clock. No optical or rotor value, observation, numerical
expression, derivative or inverse trial is evaluated.

The four geometry/source columns have rank four on an open dense set of
full Lebesgue measure in the connected fourteen-dimensional seven-degree
nonlinear prior. In fact a fixed six-row submatrix has this property. More
strongly, for **each** fixed native glass, phase, beam and wedge setting
with at least two nonzero wedges, rank four holds for almost every
speed triple, on an open dense speed set. Neither conclusion identifies
the fourteen nonlinear coordinates. There is no uniform positive singular
value floor over the full prior.

## 1. Prior results and the precise new step

`RAY_TRANSFER_ELIMINATION` already establishes the exact four-affine map.
`HARDWARE_WEIGHTED_AFFINE_RANK_V24` proves its moving-source Schur identity,
rank-deficient strata and conditional Gram floors. V25's
`NORMALIZED_GEOMETRY_EDGE`, `ROBUST_GEOMETRY_RETURNS` and
`PHASE_FREE_RETURN_COVERAGE` supply a nonempty physical rank-four region,
including an explicit finite clock and all native phase/glass/beam values.
Earlier `IDENTIFIABILITY_THEORY` already uses real analyticity and complex
continuation. More directly, `T5_DOMAIN_TOPOLOGY_2026_09_17`, Sections4-5,
already invokes Mityagin to propagate a same-clock interior full18 Jacobian
witness, with the literal/ideal-clock distinction explicit. Analytic
genericity itself is therefore prior work here as well as a classical theorem.
Those results are credited, not recreated as a new solver.

The additional result uses the now-proved v25 ideal-clock nonidentity
witness on one fixed six-row subset, together with the seven-degree branch
theorem, to establish the unconditional generic four-affine conclusion and
the stronger every-fixed-hardware/almost-every-speed quantifier. It extends
conditional four-affine rank beyond the thin v25 return neighborhoods in a
qualitative measure/topology sense. It does not extend the numerical size
of a validated positive Gram floor or supply an ideal-clock full18 witness.

The frozen v25 manifest is `controlled_geometry_manifest_v25.json`, SHA256
`6a43332d6b620bfebf863ca1cf350945b42235fa445eabae0c58241fc65085f6`.

## 2. One connected physical chart, with the original branch

Keep prism order fixed, and write

\[
q=(N_1,N_2,N_3,\alpha_1,\alpha_2,\alpha_3,
\varphi_1,\varphi_2,\varphi_3,n_1,n_2,n_3,\beta_x,\beta_y).
\]

Here N is in Hz and every angle is in degrees. Let n_- and n_+ be the
exact stored-binary native endpoints declared by `risley_lattice/model.py`
(the stored values of 1.3 and 1.8); no decimal/binary endpoint equality is
needed. Define the connected open rectangle

\[
\mathcal U=(-7/2,7/2)^3\times(-7,7)^3\times(-18,18)^3
\times(n_-,n_+)^3\times(-25,25)^2.                 \tag{1}
\]

This has dimension fourteen. The four affine unknowns
z=(d,g,p_x,p_y) independently retain their full native box
[50,200] x [2,15] x [-5,5]^2. We do not sort speeds, remove collisions,
remove zero wedges, divide by a wedge or speed, or split the analytic
domain into sign sectors. Tangent/half-angle rotor coordinates used by
some compiled certificates are not the chart in (1).

Put r=pi/180 and t_k=k/20, k=0,...,199. For either axis, the face sines are

\[
s_{jx}(k)=\sin(r\alpha_j)\cos(2\pi N_jt_k+r\varphi_j),\quad
s_{jy}(k)=\sin(r\alpha_j)\sin(2\pi N_jt_k+r\varphi_j).
\]

The initial direction sine is a_0=sin(r beta_axis). At a prism define

\[
c=\sqrt{1-s^2},\ B=\sqrt{n^2-a^2},\ q_e=ac+Bs,
\ T=Bc-as,\ R=\sqrt{1-q_e^2},
\ b=q_ec-Rs,\ v=q_es+Rc.                           \tag{2}
\]

The next incoming sine is b. All square roots denote the positive branch.
The frozen seven-degree prior-wide proof applies independently to both
axes, all times and the entire closed physical rectangle: |s|<1/8,
|a|<3/4 at the relevant inputs, B>1, c>7/8, T>25/32,
R>1/5 and v>1/20. It retains arbitrary native glass, both beams, all
phases, speed collisions and zero wedges. Consequently every radical in
(2) has a strictly positive argument and every following denominator is
strictly positive on (1). Positive square root and reciprocal are analytic
on their respective open domains; finite composition proves that all
direction and transfer functions are real analytic in q.

The original scalar transfer, with signed intersection legs allowed, is

\[
P_{i+1}=M_iP_i+3H_i+\ell_i\tau_i,\qquad
M_i=\frac{B_iR_i}{v_iT_i},\quad H_i=M_i\frac{a_{i-1}}{B_i},
\quad\tau_i=\frac{b_i}{v_i},
\]

where P_1=p_axis+6 tan(r beta_axis) and (ell_1,ell_2,ell_3)=(g,g,d).
It follows algebraically, with no position evaluation, that

\[
F_{ka}=\beta_{ka}(q)+D_{ka}(q)d+J_{ka}(q)g+K_{ka}(q)p_a,
\quad D=\tau_3,\ J=M_3(M_2\tau_1+\tau_2),\ K=M_1M_2M_3. \tag{3}
\]

All coefficients, including the offset beta, are analytic on (1).
Stacking x/y rows gives the original 400-by-4 matrix A(q), with rows
(D,J,K,0) or (D,J,0,K). This is the mathematical original strict model,
not its closed critical outer extension or an arbitrary algebraic solution.

Implementation scope matters. `core.py` contains angle wrapping, clipping,
small-angle branches, epsilon regularizers and stored floating timestamps.
The theorem concerns its exact mathematical physical model represented by
(2)-(3), not analyticity of that literal piecewise floating implementation.
Modulo wrapping disappears exactly inside sine/cosine; the positive-root
identities avoid sign/arccos seams at zero deflection. No bitwise parity or
stored-clock bound is proved here. Exact t_k=k/20 is the clock used below.

## 3. A fixed six-row analytic determinant is not identically zero

Fix Q=6 once, and select k=0,6,12 on each axis. Let A_6(q) be these six
rows in a fixed order, with fixed row weight 1/2, and define

\[
\Phi(q)=\det\bigl(\tfrac12 A_6(q)^T A_6(q)\bigr).       \tag{4}
\]

It is nonnegative and analytic; Phi>0 exactly when A_6 has rank four.
No candidate-dependent row choice or changing weight is used in (4).

V25 proves, by paired-axis return identities, that at the analytic speed
formula N=(20/Q,10/Q,20/(3Q)), every native choice of the other nonlinear
coordinates with sin(r alpha_2) sin(r alpha_3) nonzero has a gain-weighted
two-edge minor exceeding

\[
\frac{81\sqrt3}{266200}
 |\sin(r\alpha_2)\sin(r\alpha_3)|>0.                  \tag{5}
\]

The two useful axes may differ. Summing all four axis-pair squared minors
and retaining positive source masses proves rank four for the same fixed
six rows. This is a previously proved analytic witness, not a numerical
rotor or optical evaluation. The speeds are strictly inside (1), and the
condition on wedges is nonempty in (-7,7)^3. Thus Phi is not identically
zero on (1). V25 also supplies an open near-return region and a positive
floor; nonidentity here needs only one witness.

More is available: if the eleven non-speed coordinates are held at **any**
native values, including their permitted boundary values, with alpha_2 and
alpha_3 nonzero, the same argument proves that Phi as a function of the
three speeds is not identically zero on (-7/2,7/2)^3. The frozen branch
proof is uniform in those fixed coordinates. The first wedge may vanish.

### Completing the two-active-wedge strata

Suppose exactly two wedges i<j are nonzero. Flat prisms have M=1 and
preserve the incoming air direction, though they still contribute glass
translation to the offset. Write W_i=tau_i/M_i, P_i=1/M_i, and let
t0=tan(r beta_axis). Counting the two normalized gap legs before, between
and after the active faces gives the exact free identities

\[
U=D/K=P_iW_j,\qquad
V=J/K=(i-1)t0+(j-i)W_i+(3-j)U.                       \tag{7}
\]

Set R_g=V-(3-j)U. This shear of (U,V) has determinant one and thus preserves
two-edge determinants. At fixed early face, changing the late face gives
Delta R_g=0 and |Delta U|>(8/55)|Delta s_j|: W_{j,s}>1/5 and
P_i>8/11 by the frozen M<11/8 bound. Changing the early face gives
|Delta R_g|>((j-i)/5)|Delta s_i|, independently of the late face. Earlier
flat prisms leave the incident direction fixed. All needed scalar paths
are inside the proved seven-degree cube.

Use the same fixed Q=6 and six rows. Choose active speed formulas
N_i=10/Q, N_j=20/(3Q), leaving the inactive speed arbitrary. The lag2Q
returns the early face and gives a two-thirds-turn late change; lagQ gives
a half-turn early change. Paired-axis lower bounds and K>3/8 yield some
original edge minor strictly greater than

\[
 \frac{81(j-i)\sqrt3}{140800}
 |\sin(r\alpha_i)\sin(r\alpha_j)|>0.                \tag{8}
\]

These are analytic clock identities, not rotor evaluations. The three
possibilities are V=W_1+U, V=2W_1, and V=t0+W_2 for active pairs(1,2),
(1,3), and(2,3), respectively. Together with the all-three-active v25 case,
this proves nonidentity of the same fixed-six-row speed determinant for
**every fixed native non-speed setting with at least two active wedges**.

## 4. Primary theorem, elementary proof and rank consequence

Boris S. Mityagin, *The Zero Set of a Real Analytic Function*,
arXiv:1512.07276v1 (2015), Proposition 0 states: a nonidentically-zero real
analytic function on a connected open subset of R^d has a zero set of
d-dimensional Lebesgue measure zero. We downloaded and read the primary
HTML, including Proposition 0 and the proofs of Claims 1 and 2. The local
source index binds the exact HTML, derived text and arXiv metadata. The
quasianalytic extension at the end is not invoked.

For completeness the needed argument is short. If every derivative of an
analytic f vanished at some point, its Taylor series would make f zero in
a neighborhood. The set where all derivatives vanish is both closed and
open in the analytic domain; connectedness would force f identically zero.
Thus at every zero of a nontrivial f some derivative has a first nonzero
order m>=1. Choose a multi-index beta of order m-1 and coordinate j with
partial_j partial^beta f nonzero there. Then partial^beta f is zero at
that point and has nonzero gradient. The implicit function theorem puts
its local zero set in a C^1 hypersurface. The multi-indices are countable,
and second countability supplies a countable chart cover. Hence the zero
set of f is covered by countably many such hypersurfaces and has measure
zero (and Hausdorff dimension at most d-1). It also has no open subset.

Apply this to (4). The set

\[
\mathcal R_6=\{q\in\mathcal U:\operatorname{rank} A_6(q)=4\}
\]

is open, dense and of full fourteen-dimensional measure. Its complement
is contained in countably many local C^1 hypersurfaces. The full-record
rank-four set contains R_6 and is likewise open, dense and full measure.
Its rank-deficient set is contained in the zero set of Phi. This is not a
generic-coordinate assumption substituted for a missing witness: (5)
provides the required nonidentity for the actual finite sample matrix.

Applying the same theorem in d=3 to each fixed hardware fiber described
at the end of Section3 proves the stronger statement:

> For every fixed native eleven-coordinate non-speed setting with at least
> two nonzero wedges, the fixed-six-row and full-record four-affine
> matrices have rank four for almost every speed triple, on open dense
> speed sets. There is no exceptional set of those fixed hardware settings
> hidden in this quantifier.

This is a generic **conditional affine identification** theorem. For any
such q, two z values with the same exact record must be equal, even on the
native affine boundary. The weighted affine least-squares objective with
strictly positive row weights is strictly convex in z; if a feasible exact
fit exists it is unique. Existence and the value of q remain separate.

## 5. Boundary strata, degeneracies and quantitative limits

The formulas extend continuously, and locally analytically, around every
point of the closed seven-degree prior because all the branch guards stay
strictly positive there. The full-rank set is relatively open and dense in
that closed prior, and its complement has zero ambient fourteen-dimensional
measure. This does NOT imply full relative measure on every lower-dimensional
boundary or collision stratum. An analytic function can vanish identically
on a face despite being nonzero throughout an adjacent interior.

For a specified connected analytic stratum the same zero-set argument
requires a separate nonidentity witness on that stratum. The speed-fiber
corollary supplies one for fixed phase/glass/beam/wedge boundary values
when at least two wedges are nonzero and all speeds remain free. It supplies
no such conclusion when a speed is constrained to a boundary/collision face.
The lower-active strata are classified below rather than discarded.

In particular, on the all-flat stratum every row on an axis is the same:
K=1, D=tan(r beta_axis), J=2 tan(r beta_axis). The two source columns make
the full matrix rank exactly two. If only wedge j is active, the exact
identities are U=W_j and V=(3-j)U+(j-1)t0_axis. All source-eliminated geometry
edges therefore lie on the single direction(1,3-j), so rank is at most three.
At N_j=0, all rows are constant on each axis, giving rank exactly two.
For N_j nonzero within the native speed prior, N_j/20 is not an integer;
the lag1 paired-axis identity and the nonzero wedge imply a nonzero face
increment on at least one axis. The strict W_s>1/5 then supplies a nonzero
geometry edge, so the full200 matrix has rank exactly three. Inactive
speeds do not matter. This rank-three conclusion uses lag1 and is not
automatically a statement about the selected six rows(0,6,12).

Thus fewer than two active wedges make rank four impossible for every
speed, whereas at least two make it generic in speed for every fixed
remaining hardware setting. Non-generic speed choices can still lose rank.
Since the generic rank-four set
is dense arbitrarily near all-flat points and A is continuous, its smallest
singular value has infimum zero even over the rank-four set. There can be
no positive prior-wide affine conditioning floor. On any compact subset
of R_6 there is a positive minimum, but this theorem computes no such subset
or minimum and gives no rate for the size of nearly singular regions.

For a fixed rank-four q, two compatible affine vectors with the original
per-axis RMS allowances eta_x,eta_y obey the conditional inequality

\[
\|z-z'\|_2\le
 \frac{2\sqrt{200(\eta_x^2+\eta_y^2)}}{\sigma_{\min}(A(q))}. \tag{6}
\]

It follows from the original two error balls and the full matrix; no fresh
per-edge budgets occur. Equation(6) has no uniform useful constant here.
Almost-everywhere refers to Lebesgue measure on parameter space, not a
statistical noise guarantee or an observed recovery success rate.

Rank four of partial_z F does not imply rank eighteen of the complete
Jacobian, local injectivity in all variables, or global uniqueness across
different q. An unrelated map F(q,z)=z already separates all affine z while
revealing nothing about q. No unknown rotor, glass, wedge or beam has been
recovered by this result; finite blind full18 confinement remains open.

## 6. Controls and scope

The matching experiment checks free transfer/composition identities,
strict scalar branch margins, the frozen witness provenance, abstract
analytic matrix families and derivative-hypersurface covers, disconnected
and boundary counterexamples, exact fixed-row rank algebra, and primary
artifact hashes. It never evaluates the original matrix or any physical
input point, including at the witness speed formula. Controls support
the stated algebra and provenance; they do not numerically test a
measure-zero theorem or constitute a general analytic theorem prover.

Primary: https://arxiv.org/html/1512.07276v1 . Retained evidence and exact
read scope: `tmp/generic_affine_rank_v26_2026_09_27/source_index.json`.
