> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md)

# A global residual bound with an explicit physical-subdivision error

September 17, 2026. Mathematical derivation, exact synthetic affine controls,
and scalar width calculations only. No optical forward or inverse evaluation,
observation record, recovery run, or population replay is used.

Revision 3 keeps the separate domain-exclusion obligation from revision 2 and
makes the full-affine-fiber shape of each forbidden region explicit. Earlier
notes and source-bound scalar reports are preserved; see verification below.

The result is a regional exclusion operator with a proved error rate. It
combines source cancellation in the exact planar fiber with a four-variable
affine fallback whose error remains controlled when source magnification tends
to zero. For a positive separation from the closed physical outer domain it
gives a finite covering bound. Its conservative worst-case subdivision bound
is extremely large; the theorem does not establish useful global localization
of any recorded scan.

## 1. Model, domain and exact affine coefficients

Use the original full18 prior, a fixed finite observation grid with |t|<=T,
and a declared componentwise allowance eta>=0 for the strict reduced per-axis
mathematical model. The fourteen nonlinear coordinates q are all coordinates
except d=d_W, g=gap, p_x and p_y. All four of these remain free in their original
prior. Physical order is retained.

At each sample and axis, the transfer identities in
[RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md) give

\[
 F_r(q,d,g,p_a)=\beta_r(q)+T_{3,r}(q)d+J_r(q)g+K_r(q)p_a.       \tag{1}
\]

For one ordered trace, set

\[
 K_2=A_2A_1,\quad K=A_3K_2,\qquad
 H_2=A_2B^{\rm tr}_1+B^{\rm tr}_2,\quad H=A_3H_2+B^{\rm tr}_3,
\]
\[
 J_2=A_2T_1+T_2,\quad J=A_3J_2,\qquad \beta=6Kb+3H.          \tag{2}
\]

The source coefficient K is positive on the strict branch and nonnegative on
the closed transmitted outer branch. The updated prior margins in
[ATTACK_PRIOR_MARGINS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md) allow

\[
 \delta=(1/2,1/12,1/440),\quad \chi_1\ge1/5,\qquad
 \bar A=(11/8,2,2),\quad \bar B_i^{\rm tr}=(5/4)\bar A_i,
 \quad\bar T_i=1/\delta_i.                                  \tag{3}
\]

The reverse root d_i=sqrt(n_i^2-h_i^2) is at least 4/5. In (3), delta_i bounds
the outgoing vertical direction; d_i is a reverse optical root, not the
workpiece distance d. These are prior-derived bounds and do not calibrate an
unknown parameter. The associated coefficient caps include

\[
 0\le K\le11/2,\quad |H|\le115/8,\quad |J|\le32,
 \quad |T_3|\le440,\quad |\beta|\le477/8.                    \tag{4}
\]

Let Dhat be the closed outer nonlinear domain obtained by allowing exit roots
chi_2,chi_3 to be zero, while retaining all original prior and forward/branch
equations. It is compact for the finite grid, its selected forward state is
unique, and the coefficients in (1) are continuous on it. It contains every
strictly admissible q. Dhat is not asserted to equal the topological closure
of that strict domain: additional boundary-only systems may be present.

For a nonempty compact affine prior rectangle C, possibly cut out by one
accuracy inequality, define the exact residual profile

\[
 R_C(q)=\min_{(d,g,p_x,p_y)\in C}\|F(q,d,g,p_x,p_y)-y\|_\infty.
                                                                    \tag{5}
\]

This minimum is attained. It is a continuous function of q even when K=0.

## 2. Source cancellation before interval absolute values

For one axis let

\[
 w_r=y_r-\beta_r-T_{3,r}d-J_rg,
 \qquad p_a\in[L_a,U_a],\quad K_r\ge0.
\]

If R is the actual maximum residual of a physical system, then

\[
 K_s w_r-K_r w_s\le(K_r+K_s)R \quad\text{for every ordered pair }r,s,
                                                                    \tag{6}
\]
\[
 K_rL_a-w_r\le R,\qquad w_r-K_rU_a\le R.                     \tag{7}
\]

The unknown p_a cancels identically in (6). Comparing x-axis rows with y-axis
rows would not cancel their distinct source positions; use pairs within each
axis. The same d,g remain shared by every row of both axes.

Equations (6)-(7), together with the geometry rectangle, are necessary and
sufficient for some source pair to have residual at most R. For K_r>0 this is
the interval-intersection proof in
[OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md).
If K_r=0, (7) becomes |w_r|<=R, exactly its original observation constraint.
Pairs with K_r=K_s=0 are identically zero. The same projection therefore stays
exact at the closed critical boundary without any division by K. Reconstruct
source intervals using the positive-K rows and retain the zero-K checks.

Normalize the geometry rectangle as (d,g)=c+D z, |z|<=1. Every projected row
has the form

\[
                 c_i(q)+a_i(q)^Tz\le k_i(q)R,               \tag{8}
\]

where k_i=K_r+K_s for (6), k_i=1 for (7). Geometry halfplanes can also be
included with k_i=0. In particular, minimizing R>=0 subject to (8) is an
exact LP for (5), with only two geometry variables and its residual level.

**Theorem 1 (observation-dependent signed regional exclusion).** Choose any
fixed nonnegative multipliers lambda_i and form the signed expressions

\[
 a_\lambda=\sum_i\lambda_i a_i,\quad
 k_\lambda=\sum_i\lambda_i k_i,\quad
 g_\lambda(q;\eta)=\sum_i\lambda_i(c_i-\eta k_i).            \tag{9}
\]

On a nonlinear box Q, suppose verified enclosures give

\[
 \inf_{Q\cap\widehat D}
       \{g_\lambda(q;\eta)-\|a_\lambda(q)\|_1\}\ge\Gamma>0,
 \qquad \sup_{Q\cap\widehat D} k_\lambda(q)\le\bar k.        \tag{10}
\]

Then Q contains no system with residual <=eta. If bar k>0, every system in
that box has the explicit residual lower bound

\[
                  R\ge\eta+\Gamma/\bar k.                  \tag{11}
\]

If bar k=0, the inequalities instead certify that no such physical system
exists at all in Q and its affine prior.

**Proof.** Summing (8) gives
k_lambda(R-eta)>=g_lambda+a_lambda^T z>=Gamma. If bar k>0, this first implies
R>eta and then bar k(R-eta)>=Gamma. If k_lambda=0 it is a contradiction. QED.

All expressions in (9), including c_i-eta*k_i, must be combined before
enclosure. This retains cancellation between observations, optical transfer
coefficients and the residual weight. A numerical LP may propose lambda;
the signs and inequalities (10) are the certificate. No small residual of a
local optimizer is substituted for this lower bound.

The improvement is substantive even in simple algebra. If two rows have the
same optical coefficients, K_r=K_s=1+q, q in [-1/2,1/2], and observations
1,-1, their signed row is c=2(1+q), k=2(1+q), a=0. At eta=1/2, forming
c-eta*k first gives the positive lower bound 1/2. Taking independent ranges
of c and k first gives 1-(1/2)*3=-1/2 and misses the exclusion.
This example is a synthetic algebra control, not an optical benchmark.

At fixed q, infeasibility at eta has a certificate from at most three planar
halfplanes, by Helly/Farkas. Its coefficients can become badly scaled when K
is small. Short certificates do not imply a uniform bound on the number of
nonlinear boxes. [Basu et al., *Helly systems and certificates in
optimization*](https://arxiv.org/abs/2111.05225) discusses this distinction.

## 3. A fallback with no small-K conditioning assumption

The four-variable affine representation gives a uniform error estimate that
does not divide by a source gain or normalize projected dual multipliers.

Suppose coefficient intervals over Q enclose every physical trace, with rational
midpoints beta0,A0 and a verified error

\[
 \sup_{q\in Q\cap\widehat D,\ell\in C}
       \|F(q,\ell)-(\beta_0+A_0\ell)\|_\infty\le\epsilon_Q.
                                                                    \tag{12}
\]

For coefficient interval widths W_beta,W_T,W_J,W_K, one may take

\[
 2\epsilon_Q\le\max_r
       (W_{\beta,r}+200W_{T_3,r}+15W_{J,r}+5W_{K,r}).        \tag{13}
\]

Equality with the right side defines a safe choice if intervals are centered
at their exact midpoints. Smaller affine subpriors can improve the coefficients
200,15,5. Directed rounding errors must be included explicitly.

Solve the compact midpoint LP

\[
 R_0(Q)=\min_{\ell\in C}\|\beta_0+A_0\ell-y\|_\infty,
 \qquad L_0(Q)=\max\{0,R_0(Q)-\epsilon_Q\}.                  \tag{14}
\]

**Theorem 2 (uniform residual-gap bound).** For every q_* in Q intersect Dhat,

\[
 L_0(Q)\le\inf_{q\in Q\cap\widehat D}R_C(q),\qquad
 L_0(Q)\ge R_C(q_*)-2\epsilon_Q.                            \tag{15}
\]

**Proof.** Equation (12) implies |R_C(q)-R_0(Q)|<=epsilon_Q by taking the same
affine vector in both minimizations, in both directions. Subtract epsilon_Q
and use nonnegativity. QED.

Thus the usable regional lower bound is the maximum of (14) and any verified
signed bounds (11). The signed route retains cancellations; the compact LP
prevents near-zero source gains from creating an unproved convergence premise.
An exact rational LP supplies R0. If only a dual lower bound is computed, its
optimality gap must be included before claiming the second inequality in (15).

This extends the existing `risley_lattice/affine_exclusion.py` mathematical
strategy with an enclosure that does not require a positive later-exit root
for forward differentiation. The existing executable uses interval AD and can
refuse such boxes; this note does not claim that it already implements the
new operator.

## 4. Explicit enclosure-width calculus under physical subdivision

Here is a constructive coefficient-width recurrence. It requires no physically
valid midpoint or hidden truth. Propagate interval values through the directed
optical algebra; intersect each intermediate with its proved physical range.
An empty intersection excludes the cell. At an exit square root, intersect its
radicand with [0,1], and with [1/25,1] for exit one. This is an outer-domain
operation, not a claim that every remaining input is physically admissible.
The interval proof is also detailed in
[ATTACK_STATE_CONTRACTION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_STATE_CONTRACTION_2026_09_17.md).

At each axis/prism use
s=sin(ax)*cos(rotor_phase), or its sine quadrature, c=sqrt(1-s^2),
B=sqrt(n^2-x^2), h=cx+sB, chi=sqrt(1-h^2),
X=ch-s*chi, Z=sh+c*chi, and the regular reverse root d=sqrt(n^2-h^2).
Retain |s|<=1/3, |x|,|h|<=1, chi in [0,1], Z in [delta_i,1], B,d>=4/5.
Use A=B*chi/(Z*d), T=X/Z and Btr=A*x/B, with A clipped to [0,bar A_i].
The bounds below apply to the interval widths themselves, including dependency
overestimation, rather than merely to pairs of true solutions.

Let k=pi/180, w denote full interval width, and let t be a selected observation
time. Initially,

\[
 w_s\le k w_{ax}+\tfrac13(2\pi |t|w_N+k w_{phase}),\qquad
 w_{x,0}\le k w_{beam},\quad w_b\le(5/4)k w_{beam}.           \tag{16}
\]

For each prism, with nu=181/100,

\[
 w_B\le\tfrac54w_x+\tfrac{13}8w_n,\qquad
 w_h\le\tfrac{17}{12}w_x+\tfrac{437}{200}w_s+\tfrac{13}{24}w_n,
\]
\[
 w_{\chi_1}\le5w_{h_1},\qquad
 w_{\chi_i}\le\sqrt{2w_{h_i}}\ (i=2,3),
\]
\[
 w_X\le w_h+\tfrac13w_\chi+\tfrac{11}8w_s,\qquad
 w_Z\le\tfrac13w_h+w_\chi+\tfrac{11}8w_s,
\]
\[
 w_d\le\tfrac54w_h+\tfrac{13}8w_n,
\]
\[
 w_A\le\frac5{4\delta_i}
 [w_B+\nu w_\chi+\bar A_i(\nu w_Z+w_d)],\qquad
 w_T\le w_X/\delta_i+w_Z/\delta_i^2,
\]
\[
 w_{g^{\rm glass}}\le3w_x+\tfrac{23}{10}w_n,\qquad
 w_{B^{\rm tr}}\le\bar A_i w_{g^{\rm glass}}+(5/4)w_A.       \tag{17}
\]

For gglass=x/sqrt(n^2-x^2), use its direct monotone range over the x,n
rectangle; computing x/[B] with independent intervals need not obey that
specific tighter width estimate. The independent derivative bounds 3 and
23/10 hold on |x|<=1, n>=13/10. All square roots except chi_2,chi_3 have a
positive lower margin. The product-width bound
w(UV)<=bar U*w_V+bar V*w_U and the clipped quotient identity prove the other
operations. The first critical root is absent because of (3).

Compose coefficient widths before inserting the geometry range:

\[
 W_{K_2}=\bar A_2w_{A_1}+\bar A_1w_{A_2},\quad
 W_K=\bar A_3W_{K_2}+\bar K_2w_{A_3},
\]
\[
 W_{H_2}=\bar A_2w_{B^{\rm tr}_1}+\bar B^{\rm tr}_1w_{A_2}
                  +w_{B^{\rm tr}_2},\quad
 W_H=\bar A_3W_{H_2}+\bar H_2w_{A_3}+w_{B^{\rm tr}_3},
\]
\[
 W_{J_2}=\bar A_2w_{T_1}+\bar T_1w_{A_2}+w_{T_2},\quad
 W_J=\bar A_3W_{J_2}+\bar J_2w_{A_3},
\]
\[
 W_\beta=6(\bar K w_b+W_K/2)+3W_H.                          \tag{18}
\]

The caps are bar K2=11/4, bar K=11/2, bar H2=95/16 and bar J2=16.
These formulas preserve all four affine unknowns exactly. A physical cell in
q alone need not make positions narrow while its geometry/source fiber is
still free; equations (12)-(18) require no such false assertion.

Normalize each of the fourteen native coordinates by its full prior width,
so a cell has normalized side lengths at most rho<=1. Those widths are 7 for
speeds, 36 for wedge/phase angles, 1/2 for indices, and 50 for beam angles.
Replace pi by 22/7 for a rational upper bound. Evaluate the **unclipped positive
width bounds** (16)-(18) at rho=1, replacing each square root by any certified
upper bound, and define

\[
 C_F(T)=W_\beta(1)+200w_{T_3}(1)+15W_J(1)+5W_K(1).           \tag{19}
\]

**Theorem 3 (explicit quarter-power convergence).** With exact interval
operations and the specified range intersections,

\[
 2\epsilon_Q\le C_F(T)\rho^{1/4}.                          \tag{20}
\]

**Proof.** All initial widths are O(rho). Stage one remains linear because its
exit root is bounded below. Stage two's one unrestricted square root yields
O(rho^(1/2)); stage three yields O(rho^(1/4)). Sums with nonnegative coefficients
and multiplication by the fixed caps preserve these bounds for 0<rho<=1.
The constants obtained by the untruncated recursion at one dominate all terms
after replacing their exponents by 1/4. Equations (18)-(19) finish the proof.
Finite arithmetic adds its explicitly tracked width to (20). QED.

It would be incorrect to insert the *clipped observed widths* at rho=1 into
(19): min(M,L*rho) need not be bounded by min(M,L)*rho^(1/4). The control
program intentionally evaluates the untruncated width recurrence.

The physical equations need not be relaxed only in the forward direction.
The regular reverse-root convex hull and other shared-prism constraints can
tighten every coefficient enclosure and the signed sums (9). They cannot
worsen (20) when intersected soundly. A raw convex relaxation without the
shrinking coefficient contractor is not covered: its latent nonphysical
points might survive even when the physical q-cell becomes a singleton.

## 5. Finite exclusion and its actual computational scale

Let E=(Q_bad intersect Dhat) times C be one of the compact coordinate-violation
regions for a specified candidate's strict native accuracy. Here Q_bad is the
original nonlinear prior with at most one native-coordinate halfspace cut,
and C is the complete affine prior rectangle with at most one such cut. For
a nonlinear-coordinate violation, cut q's prior. For d,g or source violations,
cut its affine interval. Every allowed affine vector for each q in Q_bad is
therefore still included in E, as required when using the minimum R_C(q).
This is not a theorem for an arbitrary coupled compact subset E with the same
coordinate projections. Empty cut rectangles need no search. The 36 such
regions cover all violations of the eighteen native accuracy requirements.

Suppose the closed outer residual gap happens to satisfy

\[
 \Delta:=\min_{\theta\in E}\|F(\theta)-y\|_\infty-\eta>0.   \tag{21}
\]

This is a hypothesis for the completion/rate theorem, not an inferred property
of the observations or a number supplied by a local optimizer. The regional
certificates (10),(14) are valid without knowing whether (21) holds.

**Corollary (conditional residual level with a separate domain obligation).**
If (21) holds, every cell intersecting the closed physical forbidden set is
excluded by (14) once its normalized side is 2^-L with

\[
 2^L\ge(2C_F(T)/\Delta)^4                                  \tag{22}
\]

There are 2^(14L) cells in that uniform partition of the normalized full prior,
per coordinate branch. This is a sufficient total covering bound only if cells
disjoint from the closed physical domain are separately classified, for example
by an exact domain-feasibility procedure whose cost is not bounded here. An
alternative would require a quantified joint residual/physical-guard separation
bound. The residual gap (21) alone does not supply that bound for wholly
nonphysical cells.

The level leaves half the gap for arithmetic/LP errors if those are explicitly
controlled to less than Delta/2. One may instead use exact arithmetic and
obtain a strictly positive certificate gap of at least Delta/2. Fair adaptive
subdivision has the corresponding eventual exclusion property; a practical
bound on how much less work it needs is not established. These coordinates are
normalized by their original full widths listed after (18), so no native-unit
initial tiling factor is omitted from 2^(14L).

To prove the corollary, every nonempty physical cell contains q_* with
R_C(q_*)>=eta+Delta. Equations (15),(20),(22) give L0>=eta+Delta/2. Physically
empty cells are removed by eventual interval-domain exclusion when they are
separated from Dhat; boundary cells intersecting Dhat are treated by the same
residual argument. Compactness supplies the domain separation for any leftover
cell whose limit would otherwise lie outside Dhat. This proves eventual finite
termination of a fair exact scheme on the positive-gap compact problem, but
does not bound the extra domain-exclusion refinement in terms of Delta and C_F
alone. The initial version conflated these two conclusions.

The accompanying exact scalar computation evaluates (19) at T=10 and T=80,
and (22) for illustrative gaps 1 and 10^-5. These are not measured gaps of any
record and do not evaluate an optical system. The saved exact rational values,
dyadic levels and leaf-count exponents are in
[exclusion_control.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/attack_global_2026_09_17/exclusion_control.json).
The explicit results are C_F(10) approximately 5.5531071003e10 and C_F(80)
approximately 4.2262166451e11. At T=10, the illustrative gap one gives L=147
and the sufficient partition count 2^2058, about 10^619.5; gap 10^-5 gives
L=214 and 2^2996, about 10^901.9. At T=80 the respective levels are 159 and
225, with counts 2^2226 and 2^3150, about 10^670.1 and 10^948.2.

These conservative sufficient counts are not lower bounds on actual work.
They fail to provide a useful practical complexity guarantee even under the
optimistic extra domain-classification assumption. They do not show that an
adaptive method takes that long. What is established is a sound adaptive
pruning primitive. A useful global guarantee must replace this uniform-grid
estimate with observation-dependent signed separators valid across substantial
parameter regions, or structure that first confines compatible q to much
smaller ranges. Unequal coordinate refinement and reverse optical constraints
may help, but their gain is not demonstrated by this calculation.

## 6. A precise boundary failure of the positive-gap approach

Strict-domain uniqueness does not imply (21). The scalar model

\[
 x\in(0,2],\qquad F(x)=x(x-1),\qquad y=0,\quad\eta=0
\]

has the unique strict solution x=1. Its closed outer domain also contains the
root x=0, far outside any small accuracy neighborhood of one. Strict bad
points x approaching zero have residual tending to zero, so no positive gap
exists. No fixed positive-residual threshold can exclude their entire union.
An exact algebraic boundary argument can remove the root at zero using x>0;
a closed convex/interval outer relaxation alone cannot claim the same result.

The optical critical boundary can create the same logical obstruction. The
regular reverse root does not eliminate it. A complete strict decision needs
an exact boundary/attainment fallback or a proved observation-dependent
separation from that boundary. An unresolved boundary is not ambiguity and is
not physical impossibility.

Finally, global exclusion of all bad regions gives an accuracy statement only
after a compatible physical output or nonempty compatible set has been proved.
This result does not turn a projected residual zero into existence of a
solution to every original observation equation. No new recovered system,
global uniqueness class, or population-wide localization is established here.

## Verification

[attack_global_exclusion_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/attack_global_exclusion_control.py)
contains 100 exact rational comparisons of the zero-aware projected source
residual against independent enumeration of the scalar piecewise-affine
minimum, including all-zero and tiny positive source gains. It also checks the
threshold-first cancellation example and computes four exact dyadic levels
from the conservative width constants. Its saved report binds this note and
the script. The original report's note hash refers to the preserved
`experiments/results/attack_global_2026_09_17/global_exclusion_initial.md`.
`exclusion_review_v2.json` and `exclusion_review_v3.json` preserve the intervening
bindings and current scope correction without rerunning the scalar controls.
These are synthetic algebra and scalar complexity controls; no
optical module or record is imported. The interval width theorem and optical
prior mapping remain the mathematical proofs, not claims established merely
by these controls.
