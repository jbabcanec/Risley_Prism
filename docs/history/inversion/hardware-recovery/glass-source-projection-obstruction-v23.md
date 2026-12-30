> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLASS_SOURCE_PROJECTION_OBSTRUCTION_V23_2026_09_27.md)

# Exact finite-row obstruction to a glass-independent source projection

This v23 result concerns the **original response**, on a native stratum with
normal input and zero first and second wedges. It characterizes exactly which
fixed linear combinations of finitely many rows remove the unknown source
uniformly over an interval of terminal glass indices. It does not establish
nonuniqueness of the optical inverse. In particular, it does not obstruct
hardware-dependent cofactors, a moving Gram matrix, or a nonlinear procedure
whose weights change with the data or candidate hardware.

The conclusion is sharp: weights must balance separately within every class
of equal squared effective terminal sine. Distinct squared sines admit no
nonzero such projector. A purely analytic example on the original 200-point
clock has 200 distinct classes on **each** axis, even with a wedge at most
seven degrees. No optical values, numerical rotor values, observations,
derivative boxes or numerical optical programs are evaluated here.

## 1. Prior results and the new question

The September 18 [identifiability theory](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/IDENTIFIABILITY_THEORY_2026_09_18.md),
Lemma C and its continuation proof, already uses nonlinear source factors and
complex branch locations to identify hardware from a whole frozen response.
The September 22 [structured inverse](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md)
already removes source by exact opposite-tilt pairs and uses their nonlinear
curvature. The [normal cubic inverse](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_NORMAL_CUBIC_2026_09_22.md) already
recovers hardware from exact multivariate coefficients. Those theorems do not
assert that an arbitrary moving 200-row record supplies the required frozen
slices or coefficients.

The v22 [gain-cone limitation](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md)
shows that the covered universal-gain relaxation loses six hardware
directions; it explicitly distinguishes that relaxation from original optics.
Here the question is narrower and different: **can one fixed row projection
remove source before retaining any glass dependence?** The finite-dimensional
annihilator and its exact tie exceptions below are new. The proof uses a
triangular polynomial basis, so it needs neither continuation to complex
branch points nor a numerical source/response evaluation.

The existing [cofactor compiler](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_EXPRESSION_2026_09_27.md) and
[output geometry bridge](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_GEOMETRY_BRIDGE_2026_09_27.md) already retain
hardware-dependent coefficients. This note explains why that dependence can
be necessary; it does not rename those eliminations as a new algorithm.

## 2. Original source coefficient

Fix one axis, put both upstream wedges and the initial beam angle to zero,
and retain arbitrary native glass, distance, gap and source coordinates.
The upstream plates then preserve the normal direction and source position.
For the last prism write

\[
x=s^2,\qquad c=\sqrt{1-x},\qquad R=\sqrt{1-n^2x},
\qquad b=s(nc-R),\qquad v=nx+cR.
\]

On the transmitted forward branch, the exact output is

\[
F(s;n,P,d)=P K(n,x)+d\frac b v,
\qquad K(n,x)=\frac{R}{c(nx+cR)}.                 \tag{1}
\]

This is the normal-incidence specialization of the existing original
last-prism formula. Indeed \(cv-sb=R\), so
\(K=1-(s/c)(b/v)\). This identity retains the source at zero as well as at
nonzero positions; no division by the source is used.

Take any finite list \(x_i\in[0,1)\) and a nonempty open glass interval
\(I\subset(1,\infty)\) for which \(n^2x_i<1\) for every \(n\in I\).
Repeated nodes, the node zero, and arbitrary signs of the corresponding
effective sines are allowed. The index is the same unknown \(n\) in every
row. A fixed real weight vector \(\lambda\) is held unchanged as \(P\) and
\(n\) vary. It may be constructed after fixing a proposed finite feature
cloud, but the theorem gives no permission to vary it with glass while still
calling it a fixed projector.

**Finite projection theorem.** The following are equivalent:

1. \(\sum_i\lambda_iF(s_i;n,P,d)\) is independent of \(P\) for every
   \(n\in I\) and every \(P\) in a nontrivial source interval.
2. \(\sum_i\lambda_iK(n,x_i)=0\) for every \(n\in I\).
3. For every distinct squared-sine value \(\xi\),
   \(\sum_{i:x_i=\xi}\lambda_i=0\).

Consequently the space of fixed source-annihilating weights has dimension
\(M-m\), where \(M\) is the row count and \(m\) the number of distinct
squared sines. Equivalently, the vectors
\((K(n,x_1),\ldots,K(n,x_M))\), as \(n\) ranges over **any** such open
interval, span precisely the vectors constant on each equal-node class.
The span has dimension \(m\), even though its parameter \(n\) is scalar.

## 3. A finite triangular coefficient proof

Set \(z=x/(1-x)\) and introduce the **formal contrast variable** \(t=n-1\).
This is a proof coordinate. The value \(n=1\) is not asserted to belong to
the native glass prior, and no measurement or calibration at \(n=1\) is
requested or evaluated. Let

\[
r(t,z)^2=1-z(2t+t^2),\quad r(0,z)=1,\qquad
K(1+t,x)=\frac{(1+z)r(t,z)}{r(t,z)+(1+t)z}
          =\sum_{j\ge0}P_j(z)t^j.                 \tag{2}
\]

The first terms are

\[
P_0=1,\quad P_1=-z,\quad P_2=-\tfrac12z^2,
\quad P_3=-\tfrac12(z^2+z^3).                     \tag{3}
\]

For every \(j\ge0\), \(P_j\) is a polynomial of degree exactly \(j\).
Its leading coefficient is

\[
\ell_0=1,\qquad
\ell_j=\binom{1/2}{j}(-2)^j
       =-\frac{(2j-3)!!}{j!}\ne0\quad(j\ge1),     \tag{4}
\]

where \((-1)!!=1\).

Here is an all-order proof, not an extrapolation from a computed list.
The formal coefficients of \(r\) and \(1/r\) are polynomials of degree at
most their order. Put \(H=(1+t)/r\). At the polynomial argument \(z=-1\),
the unique formal root with constant term one is \(r=1+t\), so \(H=1\).
Every positive-order coefficient \(H_j(z)\) is therefore divisible by
\(1+z\). The identity

\[
\frac1K=1+\frac{z}{1+z}(H-1)                     \tag{5}
\]

shows that its order-\(j\) coefficient is polynomial of degree at most
\(j\). Formal reciprocal recursion gives the same property for \(P_j\).

For series whose order-\(j\) coefficient has degree at most \(j\), taking
only that coefficient's degree-\(j\) term is multiplicative. Applied to
\(r^2=1-2zt-zt^2\), this operation yields the series
\(\sqrt{1-2u}\). The term \(t\) in \(1+t\) has no top-degree part, so
the corresponding series for \(H\) is \((1-2u)^{-1/2}\). Polynomial
division in (5) leaves the leading coefficient of every positive-order
\(H_j\) unchanged. Taking the reciprocal gives \(\sqrt{1-2u}\) for
the leading coefficients of \(K\), proving (4).

For distinct \(z_1,\ldots,z_m\), the first \(m\) coefficients therefore
have determinant

\[
\det\big[P_{j-1}(z_i)\big]_{j,i=1}^{m}
 =\left(\prod_{j=0}^{m-1}\ell_j\right)
   \prod_{i<k}(z_k-z_i)\ne0.                      \tag{6}
\]

The gain in (1) is real analytic on the connected positive-index interval
from \(1\) through \(I\): every root is positive and
\(nx+cR>0\) there. A relation holding throughout \(I\) thus has all its
formal coefficients at \(n=1\) equal to zero. Grouping repeated \(x_i\)
and using (6) forces every grouped weight to zero. The reverse implication
is immediate. This proves the theorem. The formal coefficients in this
argument are **not** treated as observable features of a finite scan.

## 4. Exact original-clock consequence and exceptions

On the exact mathematical clock \(t_k=k/20\), \(k=0,\ldots,199\), choose
the allowed terminal speed \(N_3=1/80\) Hz and phase zero. Then, symbolically,

\[
\gamma_k=2\pi N_3t_k=\frac{\pi k}{800},\qquad
0\le\gamma_k<\frac\pi4.
\]

For every fixed nonzero signed amplitude
\(0<|A_3|\le\sin(7^\circ)\), the X-axis nodes
\(A_3^2\cos^2\gamma_k\) strictly decrease and the Y-axis nodes
\(A_3^2\sin^2\gamma_k\) strictly increase. Hence both sets have 200
distinct members. This uses monotonicity only; no numerical rotor is formed.
Transmission holds on the whole native glass prior, for example by the
rational outer bounds \(|A_3|<11/90\), \(n<1801/1000\), whose product
is less than one. All other native glass and geometry coordinates remain
arbitrary, and both independent source coordinates retain their full priors.
The first two zero wedges are an explicitly retained native stratum, not a
claim that all three wedges are active.

Because the X and Y sources vary independently, a fixed linear functional
of all 400 coordinates must cancel the gain vector separately on each
axis. The theorem then makes every weight zero. Thus a universal nontrivial
glass-independent linear source projector for arbitrary native moving
records cannot be justified merely by row count or by zero total mass.
The statement uses the declared exact clock; it is not a bit-for-bit claim
about floating `np.arange` timestamps.

There are important retained exceptions. Opposite effective sines have the
same square and admit their difference, exactly as in the old paired-value
inverse. A zero wedge makes every node zero, so any zero-sum row weight
cancels source. A stationary terminal rotor makes all same-axis nodes equal
and has the same property. More general collisions are covered by the exact
classes in condition 3, with no strict-separation prior. If a proposed
projection happens to cancel source at one particular glass value, this
does not imply cancellation on a glass interval. The theorem does not rule
out such isolated equalities.

## 5. A quantitative two-row leakage bound

There is also a native lower bound for the simplest fixed difference. For
\(0\le x_1<x_2<1/n^2\), \(n>1\),

\[
K(n,x_1)-K(n,x_2)\ge(n-1)(x_2-x_1).               \tag{7}
\]

To see this, use \(s=\sqrt{x}\),
\(\beta(s)=\arcsin(ns)-\arcsin(s)\), and
\(K=1-(s/c)\tan\beta\). Rationalization gives

\[
\beta'(s)=\frac nR-\frac1c
 =\frac{n^2-1}{(nc+R)Rc}\ge n-1,
\qquad \tan\beta\ge\beta\ge(n-1)s.
\]

For \(s>0\), since \(0<c,v\le1\),

\[
-K_x=\frac{\tan\beta}{2sc^3}
       +\frac{n/R-1/c}{2cv^2}\ge n-1.
\]

The continuous limit at zero is \(n-1\). Integration proves (7).
Therefore a source perturbation \(\Delta P\) changes this row difference
by at least
\((3/10)|\Delta P|\,|x_2-x_1|\) throughout the native glass interval.
This is a bound on the **source contribution**, not on the full response
difference: its distance-dependent contribution can cancel it. No nonzero
source or nonzero wedge lower bound is imposed; the bound becomes zero on
those exact branches.

## 6. Consequence for the next method, and limits

The theorem supports preserving the shared, hardware-dependent source column
in a moving Gram matrix, exact affine profile or cofactor. A glass-independent
mean subtraction replaces that column by a constant and loses information
already visible in (7). It does not follow that retaining the column will
produce a useful global exclusion gap; that remains a separate mathematical
and numerical obligation. In particular:

* There is no new full18 recovery, true-model ambiguity or all-active
  impossibility claim.
* Independence is qualitative. Equation (6) becomes ill-conditioned as
  squared tilts coalesce; no uniform native noisy rank lower bound is
  inferred from it.
* The argument supplies no missing fixed-upstream observations and no
  recovered frequency or phase. Its native-clock example is a counterexample
  to a universal fixed-projection claim, not a supplied-rotor inversion.
* Data-dependent or hardware-dependent weights are outside the fixed-weight
  statement. The existing complete affine elimination methods remain valid.

The companion exact control manipulates formal polynomial series and
unrelated finite polynomial-node systems, verifies the source identity by
free algebra, and checks the clock inequalities rationally. It never calls
the optical source, a physical rotor function or an optical evaluator.
