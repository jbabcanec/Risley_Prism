> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_CONDITIONED_ROW_TRANSPORT_V21_2026_09_27.md)

# Output-conditioned finite-row transport

This new v21 comparison kernel preserves output-dependent derivative terms
instead of first replacing them by an absolute position envelope. The
endpoint comparison is proved directly below. The v20 qualified local path,
fixed dual transport, common-product vertices and original RMS formulation
are existing ingredients. No earlier artifact is changed, and no optical
state, rotor, record or numerical source expression is evaluated.

## 1. A symmetric endpoint comparison without an interior output bound

Let f be absolutely continuous on [0,1], with constants a,b>=0 such that

\[
 |f'(t)|\le a|f(t)|+b\quad\text{almost everywhere}.
\]

For a>0 set `theta=tanh(a/2)` and `phi=2*theta/a`. Then

\[
 |f(1)-f(0)|\le\theta\bigl(|f(0)|+|f(1)|\bigr)+\phi b. \tag{1}
\]

At a=0 use theta=0, phi=1. In particular the entirely rational weaker
inequality

\[
 |f(1)-f(0)|\le\frac a2\bigl(|f(0)|+|f(1)|\bigr)+b       \tag{2}
\]

always holds. Neither statement assumes that the trajectory is monotone,
that its sign stays fixed, or that an interior output maximum is known.

Proof: for a,b>0 the increasing function
`Psi(z)=integral_0^z 1/(a*abs(v)+b) dv` has
`abs((Psi o f)')<=1`. If the endpoints have the same sign, put
u=max(abs(f0),abs(f1)), v=min(abs(f0),abs(f1)), c=b/a. The resulting
inequality `(u+c)/(v+c)<=exp(a)` is equivalent to
`u-v<=theta*(u+v+2c)`. If the signs differ, the necessary inequality is
`(1+abs(f0)/c)*(1+abs(f1)/c)<=exp(a)`. It implies
`abs(f0)+abs(f1)<=c*(exp(a)-1)`, which is equivalent to (1) for these signs.
Use b+epsilon and pass to the limit for b=0; a=0 follows by direct
integration. Finally `tanh(a/2)<=a/2` gives (2), since every factor enlarged
on its right side is nonnegative. Same-sign exponential extremals attain
(1); no assertion of sharpness over all crossing-zero endpoints is made.

Bihari's primary comparison theorem (1956, section 3, printed pages
83–85; DOI [10.1007/BF02022967](https://doi.org/10.1007/BF02022967)) uses
the reciprocal-integral transform for a nonnegative, nondecreasing
continuous function on the nonnegative half-line, with the conclusion
restricted to the inverse transform's domain. Applied to the magnitude
with `omega(u)=a*u+b`, it gives ordinary growth control. It does not directly
give (1): `a*abs(z)+b` is not nondecreasing on the whole real line. The
signed endpoint proof above, its zero-crossing treatment and the shared
noise composition below are direct derivations. The retained primary
excerpt and exact read scope (printed pages 81 and 83–85, not the entire
article) are recorded in `PATH_COMPARISON_RESEARCH_V21_2026_09_27.md` and
its source index. No optical hypothesis is supplied by that citation.

## 2. Retaining the unknown products

Suppose a **proved** admitted same-axis path between two physical rows has
`s_j(t)=s_j(0)+t*Delta_s_j`, with d constant and positive. A separate
physical result must establish throughout that path

\[
 |F_{s_j}|\le A_j|F|+dB_j,\qquad A_j,B_j\ge0.
\]

On a closed wedge-sign sector write `r_j=d*abs(sin(ax_j))` and retain the
actual rotor difference. A cell-constant bound
`a_bar>=sum A_j*abs(Delta_s_j)` and the forcing expression

\[
 b(q,r)=\sum_j B_j r_j|\Delta u_j(q)|                     \tag{3}
\]

give the premise of (1) for each fixed candidate. Every point uses the same
d and products across all row comparisons. No division by a wedge or speed
occurs; zeros, collisions and equality remain. If coefficients or path
admission are not proved, this is only a declared necessary-inequality
model, not a source certificate.

Using a fixed `a_bar` makes all output-row coefficients constant across
the nonlinear cell. Only the bounded product coefficients in (3) vary.
This is precisely the interface required by the frozen v20 dual transport;
it does not require repairing coefficients of unbounded outputs or
baselines by independently bounding them.

## 3. Linear endpoint inequalities and the one original noise budget

For each selected original row, per-axis deterministic RMS eta and the
original count N imply
`F_i in [y_i-sqrt(N)*eta_axis, y_i+sqrt(N)*eta_axis]`. These are necessary
intervals, not independent noise balls. The implementation rounds each
radius upward exactly and keeps the original sample/axis identities.

On a closed interval [L,U], the affine secant of absolute value is an
upper bound `abs(F)<=alpha*F+beta`. For a fixed sign alpha is that sign and
beta=0, including a nonzero singleton; at zero choose alpha=1,beta=0.
Across zero,

\[
 \alpha=(|U|-|L|)/(U-L),\qquad
 \beta=(U|L|-L|U|)/(U-L).
\]

Thus for each sigma in {-1,1}, (1) implies the linear row constraint

\[
 \sigma(F_j-F_i)-\theta(\alpha_iF_i+\alpha_jF_j)
 \le\phi b(q,r)+\theta(\beta_i+\beta_j).                 \tag{4}
\]

This retains outputs directly and covers crossing-zero endpoint intervals
without enumerating sign patterns. It can lose strength when intervals
cross zero; (1) is the stronger nonlinear statement. The necessary endpoint
bounds themselves are also available as rows in the same dual system.

Take nonnegative multipliers of these rows and any independently valid
additional rows. First combine their output coefficients into one lambda.
Only then charge

\[
 \sum_{a=0}^1\sqrt{N\eta_a^2\sum_{i\text{ on }a}\lambda_i^2}.
                                                               \tag{5}
\]

The endpoint intervals do not allocate extra error vectors or subtract a
second allowance. They are consequences of the same original error balls;
using those consequences and their support (5) together is sound. Different
row comparisons share that same noise. Completeness of this interval/chord
relaxation or of the supplied dual is not claimed.

## 4. Exact implementation and integration

`comparison_constants` always has the rational valid fallback `(a/2,1)`.
Its optional refinement encloses exp(a) by a positive Taylor partial sum
through n and remainder at most

\[
 \frac{a^{n+1}}{(n+1)!}\frac{1}{1-a/(n+2)},\qquad n+2>a.
\]

This gives exact rational upper bounds for theta and phi. Terms or rational
bit caps retain the best proved coefficients or the rational fallback;
they never substitute an unproved numerical exponential. The bit budget
limits the optional series, not parsing or every intermediate allocation.
Fresh replay binds the rate, all settings and all computed rational values.

`compile_output_conditioned_rows` preserves the caller's complete symbolic
DAG prefix, adds (4) and endpoint bounds, and returns the constant
row/baseline blocks and named four-product/right-side coefficients accepted
by v20 transport. Its edge declaration includes the same-axis endpoint IDs,
rate bound and five forcing outputs (constant plus four product columns).

`certify_output_conditioned_transport` first evaluates the complete generic
DAG to prove the five forcing coefficients nonnegative on the declared
cell. This is a sufficient test for b>=0 on the nonnegative product domain;
a failure remains unresolved. It then calls the frozen whole-cell
transport with one multiplier vector, all sixteen common-product vertices
and (5). Every original domain is retained even if its output cancels from
the selected formula. Verification rebuilds both layers from the actual
caller context. Resource failure and unproved forcing signs never exclude.

Actual optical derivative/path provenance remains false. There is no new
physical source adapter in this module and no optical numerical invocation
in its controls. The entire finite-row result is conditional on a proved
physical path and valid output-affine derivative constants.

## 5. Improvement, limits and falsifiable physical usefulness

A generic derivative class with a=1,b=0 cannot connect endpoints
`(1,11/4)` in unit time. The simple rational comparison (2) nevertheless
retains them. The exact-series refinement of (1) excludes them even with
original N=8 and one-axis RMS 1/1000, using the complete v20 corner gate.
A different generic forcing `b(q)=1-q^2`, q in [-1,1], has zero forcing at
both outer endpoints. Those endpoint certificates exclude, but the whole
cell gate retains q=0: the explicit path `f(t)=1+7t/4` satisfies
`abs(f')<=abs(f)+1` and fits the same endpoints. This checks the required
whole-cell quantifier, not an optical example.

The relevant unconditional physical comparison is now the v21 quarter-tube
cap `(93,50,24)`, not the older `(2011,890,196)`. An output-conditioned
constraint improves that bound only where, with both endpoint magnitudes
at most R,

\[
 2\theta R+\phi\sum_jB_jr_j|\Delta u_j|
 <\sum_j C_jr_j|\Delta u_j|,\qquad C=(93,50,24).          \tag{6}
\]

There is also an exact finite-path endpoint-band corollary. If only the two
endpoints obey `abs(F)<=rho*d`, use (2) with the pointwise rate
`a=sum A_j*abs(Delta_s_j)` in its proof to obtain

\[
 |F_j-F_i|\le d\sum_k(B_k+\rho A_k)|\Delta s_k|.          \tag{7}
\]

No interior output bound or small-step approximation enters (7). The
separately derived output-affine coefficients in
`OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md` are
`A=(16,21/2,13/2)`, `B=(70,75/2,13)`, on a proved original quarter-margin
path. At rho=1, (7) gives `(86,48,39/2)`, strictly below `(93,50,24)` in
every coordinate. If both endpoints are directly qualified by the v16
small-output theorem, `abs(F)<d/14`; (7) then gives

\[
 (498/7,\ 153/4,\ 377/28).
\]

These are finite-row constants, not merely derivatives evaluated at the
endpoints. They preserve the actual factors `d*abs(sin(ax_k))*abs(Delta_u_k)`
and can feed the existing necessary-flow/product framework. The admitted
connecting quarter-margin path remains essential: arbitrary pairs of
fifteen-degree states are not covered. `endpoint_band_response_caps`
implements the exact scalar arithmetic but does not authenticate the
physical path or data qualification. No actual optical row certificate has
been executed. Keep the unconditional constraint when endpoint-band
qualification is missing. Neither result establishes frequency recovery,
physical uniqueness, a global confinement gap or useful covering runtime.

The tightened v21 path test also supplies a useful uniform scalar rate
bound. Its weights are `(15/4,25/12,19/10)` with radius `5/32`. Therefore

\[
 a=\sum_j A_j|\Delta s_j|
 \le\max_j\frac{A_j}{w_j}\frac5{32}
 =\frac{126}{25}\frac5{32}=\frac{63}{80}<1.
\]

For this entire rate interval, at most 25 positive Taylor terms suffice
for an exponential enclosure of width below `2^-80`, by the exact remainder
bound above at the largest rate. This is a scalar arithmetic bound; it is
not a covering-count or optical runtime guarantee.

The same rational series proves `exp(63/80)<11/5`. If the declared rate is
the **fixed upper bound 63/80**, the fixed rational pair
`theta=3/8`, `phi=20/21` is therefore admissible. The bound `phi<=20/21`
is not asserted for a comparison parameterized by an arbitrary smaller
rate: its true limit as that rate tends to zero is one. Choosing a fixed
rate is an optional coarser comparison, not a shrinking-cell completeness
argument.
