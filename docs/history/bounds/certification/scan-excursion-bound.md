> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SCAN_EXCURSION_BOUND.md)

# A collective wedge bound from temporal scan excursion

September 16, 2026. Analytic derivation with exact rational evaluation of saved
observations. No forward-model run or inverse optimization is needed.

## Result and scope

The saved ten-sample `fixed_regular` observations have an x-coordinate range
of approximately 20.92915672536. At deterministic per-coordinate allowance
eta=10^-6, the result below excludes the entire parameter region

\[
 \max_{i=1,2,3}|\tan(\alpha_{x,i})|\le
 r_*:=1933/250000=0.007732.
\]

Every compatible system therefore has at least one wedge magnitude greater
than 0.442 degrees. All three speeds, phases and glass indices, both distances,
both beam angles and both source positions retain their full original priors.
This is a **collective parameter bound**, not an individual-prism bound, a
recovery, a uniqueness theorem, or a classification of archived failures.

The proof concerns the repository's exact reduced per-axis optical model.
An allowance for the observed data and that mathematical model is required.
The saved fixture has a separately validated exact compatible forward witness;
the bound itself depends only on its saved observations and stated allowance.
It uses no speed-separation, sampling-grid, or phase assumptions.

## 1. A uniform small-wedge region has explicit optical margins

Put a_i=tan(alpha_x,i), r=max_i |a_i| and assume 0<=r<=1/60. For either
transverse axis, the effective exit-face slope m satisfies |m|<=r. Write its
unit normal coordinates as s,c, with c>0, s/c=m and c²+s²=1. The original
stored binary64 prior is contained in

\[
 13/10\le n\le\nu:=181/100,\qquad |b|\le1/2,
 \qquad |p_{\rm source}|\le5.
\]

Here b is the incident beam tangent, not a fixed known beam parameter.
The incoming air direction (x,z) has unit norm and z>0. Flat entry into glass
gives X_g=x/n and B:=n Z_g=sqrt(n²-x²). At the tilted exit define

\[
 q=cx+sB,\qquad \chi=\sqrt{1-q^2},\qquad
 u=cq-s\chi,\qquad t=sq+c\chi.
\]

The exact tangential Snell identity is

\[
 u-x=m(B-t). \tag{1}
\]

**Coarse induction.** Initially |x_0|<=1/2. If the incoming direction at
prism i has |x|<=1/2+(i-1)nu r, then

\[
 |q|\le |x|+\nu r\le1/2+3\nu/60=1181/2000<3/5.
\]

Consequently chi>4/5. Also |s|<=r and
c>=1/(1+r²)>=1-r², so

\[
 t\ge(4/5)(1-r^2)-(3/5)r>0.
\]

The transmitted direction is a unit vector, so t<=1 and |B-t|<=nu.
Equation (1) gives |u-x|<=nu r, closing the induction. Every air direction
therefore satisfies |x_i|<3/5 and z_i>4/5. Glass entry has
Z_g²>=133/169, and each exit has chi²>16/25. In particular this neighborhood
has explicit positive Snell margins; none is presumed from a failed numerical
interval test or from a derivative estimate near total internal reflection.

**Sharper deflection bound.** In the same region,

\[
 B\ge\sqrt{133}/10\ge23/20>1\ge t,\qquad
 0\le B-t\le\nu-4/5=:\mu=101/100.
\]

Thus, for the air direction following prism i,

\[
 |x_i-x_0|\le i\mu r. \tag{2}
\]

The glass propagation slope obeys

\[
 |g_i|=\left|\frac{x_{i-1}}{\sqrt{n_i^2-x_{i-1}^2}}\right|
 \le G:=12/23.
\]

Hence the tilted-intersection slope denominator is
1-m_i g_i>=1-rG>=114/115>0. The air slope has absolute value at most
A:=3/4. These bounds hold uniformly over all times and nuisance parameters.

## 2. Comparison with a time-constant all-flat system

For each unknown system, define a reference by replacing its three wedge
angles by zero and retaining all its other unknown parameters. Its air
direction is always the initial beam direction. Its glass slope in prism i
is g_i^0=x_0/sqrt(n_i²-x_0²), independent of time. Therefore its workpiece
coordinate is a constant F^0, though that constant is not known.

On |x|<=3/5, the elementary slope functions have the uniform Lipschitz bounds

\[
 \left|\frac{d}{dx}\frac{x}{\sqrt{1-x^2}}\right|
 \le L_a:=125/64,\qquad
 \left|\frac{d}{dx}\frac{x}{\sqrt{n^2-x^2}}\right|
 \le L_g:=9/8. \tag{3}
\]

The first follows from sqrt(1-x²)>=4/5. For the second, the squared derivative
is at most 100*169²/133³, which is below 81/64. These are derivatives of
explicit scalar slope conversions on an already established regular region,
not assumptions about an unbounded Snell derivative.

Equations (2)-(3) imply

\[
 |g_i-g_i^0|\le L_g(i-1)\mu r=:d_{g,i},\qquad
 |T_i-b|\le L_a i\mu r=:d_{a,i}. \tag{4}
\]

Here T_i is the air slope after prism i. The reference first-entry position
has magnitude at most 8, and |g_i^0|<=5/12. The reference tilted-exit positions
(which are flat in the reference system) consequently have bounds

\[
 B_1=37/4,\qquad B_2=18,\qquad B_3=107/4. \tag{5}
\]

For example B_1<=8+3*(5/12); the first two subsequent reference air shifts
are at most 15*(1/2). No glass index, distance or beam parameter was fixed in
forming these bounds.

## 3. Exact rational error recurrence

Let P_i be the actual position at the flat entry and E_i the position at the
tilted exit, with corresponding reference values P_i^0,E_i^0. Thickness is 3.
The exact position equations are

\[
 E_i=\frac{P_i+3g_i}{1-m_i g_i},\qquad
 P_{i+1}=(1-m_iT_i)E_i+G_iT_i,
\]

where the next flat separation G_i is gap for i=1,2 and d_W for i=3. Use
its prior upper bounds H_1=15,H_2=15,H_3=200. The matching reference equations
have m_i=0 and T_i=b.

Start D_1=0, since the same source and beam reach the same first flat entry.
Define

\[
 J_i(r)=\frac{D_i(r)+3d_{g,i}+rG B_i}{1-rG},
 \qquad
 D_{i+1}(r)=(1+rA)J_i(r)+H_i d_{a,i}+rA B_i. \tag{6}
\]

Indeed, exact subtraction gives

\[
 E_i-E_i^0=
 \frac{P_i-P_i^0+3(g_i-g_i^0)+m_i g_i E_i^0}{1-m_i g_i}.
\]

This proves the J_i bound. Subtracting the next-flat equations and using
|E_i|<=B_i+J_i proves the D_{i+1} bound. Induction yields

\[
 |F_{\rm axis}(t)-F^0_{\rm axis}|\le D_4(r),\qquad
 |F_{\rm axis}(t)-F_{\rm axis}(t')|\le2D_4(r). \tag{7}
\]

All coefficients in (6) are nonnegative rationals, and 1-rG remains positive.
Thus D_4 is continuous and nondecreasing on [0,1/60], with D_4(0)=0. Any
observed range exceeding twice the deterministic allowance excludes some
positive neighborhood of all-flat wedges, independently of optimization.

## 4. Data-dependent exclusion and the saved ten-sample result

Suppose |y_{k,j}-F_j(t_k)|<=eta for every retained sample and coordinate.
Let R_j=max_k y_{k,j}-min_k y_{k,j}. The triangle inequality gives

\[
 R_j\le2D_4(r)+2\eta
 \quad\text{whenever}\quad\max_i|a_i|\le r. \tag{8}
\]

Therefore a strict rational inequality R_j-2eta>2D_4(r) certifies exclusion
of that whole parameter region. This is not a derivative-based local estimate.

For the exact stored observations in `sparse_moment_ten_check.json`,

\[
 R_x=11782067803686465/562949953421312,
 \qquad \eta=1/1000000.
\]

At r_*=1933/250000, exact evaluation of (6) gives

- 2D_4(r_*) approximately 20.927574736468607;
- R_x-2eta approximately 20.92915472535594;
- strict exclusion gap approximately 0.001579988887335, with its positive
  numerator and denominator stored in `scan_excursion_bound.json`.

The grid search uses only this scalar analytic inequality and exact Fraction
arithmetic. Its denominator is 10^6; r_* is the largest excluded point on that
declared grid up to 1/60. Failure of the inequality at the next grid point is
not evidence of a feasible optical system there.

For a native-angle statement, atan(r)>=r-r³/3 and pi<22/7 imply

\[
 \max_i |\alpha_{x,i}|_{\rm degrees}
 >\frac{1260}{22}\left(r_*-\frac{r_*^3}{3}\right)
 >0.4428239\text{ degrees}>0.442\text{ degrees}. \tag{9}
\]

This excludes a full-prior region despite the earlier LP/SDP coordinate
projections failing to narrow individual intervals. It neither proves that
the relaxation is tight nor settles the remaining inverse problem.

## 5. Sources, implementation and audit

- Model identities and geometry: `risley_lattice/fmodel.py`,
  `reverse_problem_v2/core.py`, `risley_lattice/projective_graph.py`.
- Original prior: `risley_lattice/model.py`; rational prior and global optical
  bounds: `paper/GLOBAL_OPTICAL_MARGINS.md` and `risley_lattice/optical_bounds.py`.
- Exact envelope and exclusion functions: `risley_lattice/scan_excursion.py`.
- Data and exact arithmetic result:
  `experiments/results/algebraic_2026_09_16/sparse_moment_ten_check.json` and
  `experiments/results/algebraic_2026_09_16/scan_excursion_bound.json`.
- Separate existence check: `experiments/projective_exact_witness.py` and its
  saved result in the same evidence directory.

An independent read-only mathematical audit checked the deflection estimate,
regularity margins, slope constants, reference-position caps, error recurrence
and monotonicity. The new computation consists only of rational arithmetic on
saved observations. No archived case, forward trace or optimizer was rerun.
