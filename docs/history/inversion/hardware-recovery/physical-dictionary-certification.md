> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_DICTIONARY_CERTIFICATION.md)

# Deterministic certification of the physical weak-prism dictionary

September 16, 2026. A conditional theorem for the initializer in
[physical_weak_dictionary.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/physical_weak_dictionary.py).
No solver, derivative, or optical-model evaluation was performed for this note.
The theorem is derived below; its numerical hypotheses have not been verified
for the development recovery or the frozen pilot.

## 1. The object that can be certified

The initializer matches the response of the complete optical chain to one weak
prism. It does not require a visible fundamental Fourier line. Let the selected
prism have speed N, wedge tangent a, and phase phi. Put

\[
 c=(a\cos\phi,a\sin\phi),\qquad
 C_\rho=\{c:\|c\|_2\le\rho,\ |c_2|\le\tan(\phi_{\max})|c_1|\}.
\]

This is the union of two opposite closed disk sectors. Here phi_max is the
native phase cap, not a free phase over the whole circle. Both signs of a and
both signs of N remain allowed. All vector norms below are Euclidean and matrix
norms are induced Euclidean norms unless a Frobenius norm is indicated.

At a stated zero-wedge background let f0 be the stacked two-axis trace and
Hx_k, Hy_k its derivatives with respect to the selected prism's two primary
normal components. The exact first derivative with respect to c is

\[
 D_N[k]=\begin{pmatrix}
 Hx_k\cos(2\pi Nt_k)&-Hx_k\sin(2\pi Nt_k)\\
 Hy_k\sin(2\pi Nt_k)&Hy_k\cos(2\pi Nt_k)
 \end{pmatrix}.                                           \tag{1}
\]

The secondary normal enters through its square, so its derivative at zero is
zero. Thus (1) retains the strong-prism modulation and all its sidebands. The
derivative is exact mathematics; the current complex-step implementation is a
floating-point proposal for it. See [the derivation](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_WEAK_DICTIONARY.md).

Fix a linear map P, usually the orthogonal complement of a nuisance tangent
space. Write r=P(y-f0) and A_N=P D_N. Once chosen from data, P is held fixed for
all frequencies and all comparisons. No independence or statistical assumption
about this data-dependent choice is needed.

The basic certificate hypothesis is

\[
             r=A_{N_*}c_*+e,\qquad c_*\in C_\rho,
             \qquad \|e\|_2\le\varepsilon.                \tag{2}
\]

The error e must include measurement error, nonlinear remainder, background
error, and any computation error used in the certificate. An optimizer's small
residual does not establish (2).

## 2. Excluding frequencies by a residual lower bound

Define the exact profile distance

\[
                 d(N)=\inf_{c\in C_\rho}\|r-A_Nc\|_2.
\]

**Proposition 1 (compatibility test).** Under (2), d(N_*)<=epsilon. More
generally, if a frequency cell I has a uniform valid error allowance epsilon_I
for every physical candidate it represents, and

\[
                     \inf_{N\in I}d(N)>\varepsilon_I,      \tag{3}
\]

then no compatible candidate from that declared background/amplitude domain
has its selected prism speed in I.

**Proof.** A compatible candidate supplies an admissible c in the infimum and
an error vector with norm at most the stated allowance, contradicting (3).

This is a rejection theorem. A retained cell is not a physical existence
certificate. Excluding every cell outside a prescribed interval confines the
speed only if a compatible system exists and the covered domain contains it.
The claim concerns the selected prism in its fixed physical order.

### Continuous cells, rather than a finite frequency grid

Suppose ||A_N-A_M||<=L|N-M| on a cell. Compactness of C_rho and the triangle
inequality give

\[
                       |d(N)-d(M)|\le\rho L|N-M|.          \tag{4}
\]

Consequently, for a cell centered at N0 with half-width h and a certified
point lower bound d_lower(N0),

\[
             \inf_{N\in I}d(N)\ge
             \max\{0,d_{\rm lower}(N0)-\rho Lh\}.          \tag{5}
\]

For the fixed templates in (1), a convenient computable choice is

\[
 L=\|P\|\,2\pi\sqrt{\sum_k t_k^2(Hx_k^2+Hy_k^2)}.       \tag{6}
\]

Indeed, the Frobenius norm of D'_N is the square-root factor times 2pi,
independent of N. Integrating the derivative proves (6). Validated enclosures
of H and pi give a rigorous upper bound. Times must be the declared observation
times, including any timing uncertainty in epsilon if they are approximate.

Equations (3)-(6) provide a direct way to turn a frequency grid into a cover
certificate. The current finite grid, ranking of local minima, and five scalar
refinements do not implement this certificate. There is no guarantee that all
unexcluded cells fit within the five proposed basins.

### How to certify the point lower bound

A fitted c gives an **upper** bound on d(N), which cannot reject N. There are
small rigorous alternatives. For f(c)=||r-Ac||^2 and any proposal c0, convexity
implies

\[
 \inf_{c\in C}f(c)\ge
 f(c0)-g^Tc0-h_C(-g),\qquad
 g=2A^T(Ac0-r),\quad h_C(v)=\sup_{c\in C}v^Tc.            \tag{7}
\]

Apply (7) separately to the two convex sectors, then take
max{0,min(lower_plus,lower_minus)}. Each support function is an elementary two-dimensional
disk-sector maximization, evaluated with directed rounding or exact algebraic
phase endpoints. The simpler bound h_C(v)<=rho||v|| also works, with less
strength. The square root of the resulting nonnegative squared lower bound is
d_lower. Interval uncertainty in r, A, and g must be included in (7).

An alternative is a validated distance to range(A_N). The unrestricted subspace
contains A_N C_rho, so its distance is a valid lower bound even though it ignores
the phase and amplitude restrictions. When A_N has full column rank, that
distance squared is ||r||^2-(A_N^Tr)^T(A_N^TA_N)^(-1)(A_N^Tr); positivity and
the inverse calculation need certification, not an unvalidated subtraction of
nearly equal floating-point quantities.

## 3. A separation theorem explaining successful selection

Put s=A_{N_*}c_*. For any wrong N let Pi_N be the orthogonal projector onto
range(A_N), including rank-deficient cases. Distance to a fixed closed set is
1-Lipschitz, hence

\[
 d(N)\ge\operatorname{dist}(s,\operatorname{range}A_N)
          -\varepsilon.                                  \tag{8}
\]

**Proposition 2 (2 epsilon separation).** If a set W of wrong frequencies
satisfies

\[
 \inf_{N\in W}\|(I-\Pi_N)A_{N_*}c_*\|>2\varepsilon,      \tag{9}
\]

then every N in W is excluded by Proposition 1 with allowance epsilon. A
minimum-profile estimator cannot select W, since d(N_*)<=epsilon whereas
d(N)>epsilon there.

**Proof.** Substitute (9) in (8), and compare with the true candidate from (2).

A sufficient amplitude-uniform condition is

\[
 c_{\min}\inf_{N\in W}
       \sigma_{\min}((I-\Pi_N)A_{N_*})>2\varepsilon,
 \qquad \|c_*\|\ge c_{\min}>0.                            \tag{10}
\]

The singular value here is the smallest of the two-column operator, so it
vanishes if either phasor direction can be reproduced by a wrong subspace.
Restricted-sector separation can still succeed when this sufficient condition
fails. No positive amplitude lower bound follows from a small saved wedge.

To certify resolution xi, use W={N:|N-N_*|>=xi}. With nonzero epsilon one should
not demand uniform separation from **every** N different from N_*: continuity
makes the left side tend to zero as N approaches N_*. Aliasing or nuisance
projection may also make it exactly zero at separated frequencies. A finer
grid cannot repair an actual subspace collision.

Proposition 2 is an explanation and design criterion when N_* and its signal
are enclosed. Proposition 1 with observed r is the directly data-driven
exclusion test; it does not require the unknown true frequency in its input.

## 4. Supplying the error budget without assuming the background is true

Let v be the other fourteen physical coordinates, in explicitly scaled local
coordinates, and let g be the selected prism's glass index. Write deviations
dv=v-v0, dg=g-g0. At fixed N expand jointly in z=(dv,dg,c) about (0,0,0):

\[
 F(N,z)=f0+J_vdv+J_gdg+D_Nc+R_N(z).                      \tag{11}
\]

Suppose every line segment used in this expansion stays in a specified regular
physical chart, and the vector-valued second derivative satisfies

\[
 \|D_z^2F(N,z)[h,h]\|_2\le M\|h\|_2^2
\]

throughout that chart and all N in the cell. The integral Taylor remainder then
gives ||R_N(z)||<=M||z||^2/2. A blockwise bound retaining cross terms is often
much sharper and is equally valid. The glass change is deliberately retained:
the current code excludes that glass column from its nuisance projection.

If ||dv||<=V, |dg|<=G, ||c||<=rho, ||P||<=kappa, and m scalar observations have
coordinatewise error <=eta, a sufficient projected error budget is

\[
 \varepsilon=\kappa\sqrt m\,\eta
       +\|P J_v\|V+\|P J_g\|G
       +\frac{\kappa M}{2}(V^2+G^2+\rho^2).             \tag{12}
\]

For an exact orthogonal nuisance projector, P J_v=0 and kappa<=1. For a
numerically proposed projector, certify its norm and the residual products
P J_v directly. This avoids treating an SVD rank threshold as proof. If the
stored r and A differ from these exact objects by at most delta_r and delta_A,
add delta_r+rho*delta_A to (12). A bound on forward-model/timing discrepancy
belongs in eta or an explicit additional term. It must not be silently chosen
from the achieved residual.

The background box is an essential quantified hypothesis. A local near-fit or
the choice 'smallest saved wedge below two degrees' does not prove membership
of the true system in that box. To exclude a frequency globally over the prior,
cover every possible background/glass region and possible weak-prism assignment,
or prove the true candidate lies in the selected region. Projection removes
first-order nuisance motion only; it does not eliminate finite background
uncertainty. The code currently allows rho=tan(18 degrees), so a smaller weak
radius cannot be used in (12) without a justified additional restriction.

The prior-wide forward/intersection margins do not bound all second derivatives
at a transmitted-root boundary. A Taylor certificate needs a positive exit
Snell-root margin on its own chart, or a different direct remainder argument.

## 5. What the first-order model can identify

If A_N has column rank two and N is known, its two coefficients determine
signed wedge tangent and native phase inside the two sectors when c!=0. At
c=0 the phase and speed are unobservable. If projection kills a dictionary
column, even some first-order wedge/phase information is lost.

Glass is not estimated by the two-coefficient solve: Hx and Hy use the proposed
glass. If after nuisance projection the response depends on glass only by a
scalar gain, A_N(g)=k(g)A_N(g0), only k(g)c is identified by this model. Changing
glass and inversely scaling c leaves the first-order signal unchanged.

This is a conditional confounding mechanism, not a theorem that glass can
never affect first-order shape. With a glass-dependent response family, its
derivative may add a distinguishable direction. In the joint Taylor expansion
(11), however, the glass-dependent weak-signal correction is a mixed term of
order dg*c; if P J_g=0, no glass information remains at total first order.
Full nonlinear recovery or a separately justified richer response model must
resolve that direction.

Frequency confinement alone does not establish full-18 parameter accuracy,
entry into a nonlinear optimizer's attraction region, or global uniqueness.
Those require the full model and a separate error/coverage argument.

## 6. Read-only implementation review

The reviewed signs are consistent: the residual is y-f0, the columns in (1)
match the Cartesian phasor rotation, and signed-sector reconstruction returns
a and phi in the native convention. Derivative phases zero and ninety degrees
are coordinate directions, not out-of-prior physical proposals. Projecting all
four affine nuisance columns is a conservative enlargement of their local
motion even at an active bound; it can discard information but cannot create
the conditional exclusion theorem.

The disk-and-ray calculation is a numerical candidate solver, as documented.
The implementation neither bounds (12), proves (5) on all cells, nor computes
validated lower bounds (7). Its scores therefore rank proposals only. The
observed case-320811 full-18 recovery is numerical evidence for this mechanism,
not an executed instance of Propositions 1 or 2. No additional recovery was run
for this review.
