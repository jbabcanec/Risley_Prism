> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md)

# Targeted finite-scan readout and certified implicit coefficients

September 22, 2026. Mathematical working note. T5 and its criterion are
unchanged. This note proves conditional, deterministic inequalities; it
does not report recovery of an instance, a certified numerical constant,
or a global exclusion of competitors. No archive input is used.

Subsequent conditioning control places a serious limit on the proposed
composition: even with ideal access to a benign last-prism slice, the
unconstrained 25-coefficient readout is extraordinarily ill-conditioned.
Section 16 records the diagnostic and its scope. The exact rank theorem
is not a practical noise guarantee; the physical coefficient structure
may have to be retained during readout.

The proposed bridge is

    200 time samples -> selected frozen-slice values with joint errors
                     -> one common implicit polynomial with coefficient bounds.

Neither arrow requires a uniform reconstruction of the torus. The second
arrow uses the one-prism polynomial proved in
[LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md).
The optical identity is a separate input; the linear-algebra certificates
below apply whenever that identity is valid. What remains to be established
on actual data is stated in section 10.

## 1. Setup: a common rotor, an analytic class, and bounded data errors

For one axis, absorb the wedge amplitudes into the shape function:

\[
h(u_1,u_2,u_3)=H(A_1u_1,A_2u_2,A_3u_3),\qquad u\in[-1,1]^3.
\]

The sample inputs are
\(u_k=(\cos\gamma_{1k},\cos\gamma_{2k},\cos\gamma_{3k})\) for the x axis,
and the corresponding sines for the y axis. They depend on the rotor and
not on the unknown wedge amplitudes. For now the rotor is common and
known; section 5 handles an enclosing rotor box.

Use tensor Chebyshev functions

\[
\psi_m(u)=\prod_{i=1}^3T_{m_i}(u_i),\quad m\in\mathbb N_0^3,
\qquad h(u)=\sum_m a_m\psi_m(u).
\tag{1}
\]

Assume a declared class of competitors has a coefficient envelope
\(|a_m|\le b_m\) with enough summability for the functionals used below.
This envelope must hold for every competitor to which the conclusion is
applied. Fourier coefficients sampled from a reference truth do not
provide such an envelope.

The recorded values are \(y\in\mathbb R^K\). Compatibility means

\[
h(u_k)=y_k+e_k,\qquad |e_k|\le\eta_k.
\tag{2}
\]

The numbers \(\eta_k\) are deterministic allowances. If comparing a truth
and a candidate each within \(\eta\) of the same data, their direct sample
discrepancy is bounded by \(2\eta\), not \(\eta\).

## 2. The dual readout theorem, including its joint error set

Let \(L_1,\ldots,L_J\) be selected linear functionals of the shape, let
\(z_j=L_jh\), and set

\[
E_{km}=\psi_m(u_k),\qquad \ell_{jm}=L_j\psi_m.
\]

Choose any real matrix \(W\in\mathbb R^{J\times K}\), and define the
functional defects

\[
\alpha_{jm}=\ell_{jm}-\sum_kW_{jk}E_{km}.
\tag{3}
\]

**Theorem 1 (joint finite-data readout).** Every compatible member of the
declared class satisfies

\[
z=Wy+We+\sum_m\alpha_{:m}a_m.
\tag{4}
\]

Consequently, for every real vector \(v\in\mathbb R^J\),

\[
\boxed{
|v^\top(z-Wy)|\le\mathcal E(v)
:=\sum_k\eta_k|(v^\top W)_k|
  +\sum_m b_m|v^\top\alpha_{:m}|.
}
\tag{5}
\]

Proof. Substitute (1) into the functional values and insert \(WEa\).
Equation (2) gives \(Ea=y+e\). Absolute convergence justifies the finite
linear combinations and the series rearrangement. Taking the support
function of the coefficient and noise boxes yields (5). QED.

The set described by (5) is one common convex outer enclosure for the
vector of all frozen responses. It preserves that every response uses
the same noisy record and the same coefficient vector. Its coordinate
intervals are

\[
z_j\in[(Wy)_j-\delta_j,(Wy)_j+\delta_j],
\qquad \delta_j=\mathcal E(e_j).
\tag{6}
\]

Replacing the joint set by these intervals is safe but can lose useful
cancellation. In particular, \(\mathcal E(v)\) can be much smaller than
\(\sum_j|v_j|\delta_j\). Section 8 uses this distinction in the polynomial
coefficient certificate.

For two shapes with direct sample discrepancy \(\epsilon_k\) and
\(|a'_m-a_m|\le B_m\), the scalar version is

\[
\boxed{
|L(h'-h)|\le\sum_k|w_k|\epsilon_k
 +\sum_m B_m\left|\ell_m-\sum_kw_kE_{km}\right|.
}
\tag{7}
\]

The noise cost is the norm of one chosen functional applied to the data.
There is no automatic multiplication of the allowance by the number of
Fourier coefficients.

## 3. Cancelling nuisance coefficients with 200 samples

Let \(S_d=\{m\in\mathbb N_0^3:|m|_1\le d\}\). Set

\[
W E_{S_d}=\ell_{:S_d}.
\tag{8}
\]

Then every defect with \(m\in S_d\) vanishes. All coefficients through
degree \(d\), including the constant coefficient, are eliminated as
nuisance quantities. One need not estimate them separately.

The dimension is exactly

\[
|S_d|=\sum_{l=0}^d\binom{l+2}{2}=\binom{d+3}{3}.
\tag{9}
\]

The first equality is the count of three nonnegative integer indices
with sum \(l\); the second is the elementary telescoping binomial
identity. Thus degrees \(4,5,6,7,8\) have respectively
\(35,56,84,120,165\) functions. Degree nine has 220. In particular,
200 samples are sufficient by dimension to match every degree-eight
polynomial. This is a count, not a rank or conditioning theorem for a
particular rotor. Rank has to be verified on that rotor.

For a scalar target and full-column-rank \(E=E_{S_d}\), the minimum
Euclidean norm solution of \(E^\top w=\ell\) is

\[
w=E(E^\top E)^{-1}\ell,\qquad
\|w\|_2^2=\ell^\top(E^\top E)^{-1}\ell,
\qquad \|w\|_1\le\sqrt K\|w\|_2.
\tag{10}
\]

This follows by decomposing any solution into its component in the
column space of \(E\) and an orthogonal component. The relevant
conditioning depends on \(\ell\); the smallest singular value of the
entire evaluation matrix can give a needlessly pessimistic bound. Even
when \(E\) is rank deficient, a target remains exactly matchable if and
only if \(\ell\) lies in the range of \(E^\top\).

No numerical solve is itself a certificate. A practical certificate may
store rational weights and enclose every finite defect in (3), instead
of claiming exact equality in (8). Formula (5) already allows those
defects. A choice of weights obtained by floating-point least squares
does not invalidate a later interval verification of the weights.

For last-prism readout the principal targets are

\[
L_jh=h(0,0,v_j),\qquad
\ell_{jm}=T_{m_1}(0)T_{m_2}(0)T_{m_3}(v_j).
\tag{11}
\]

One can select 24 or 25 tilt values \(v_j\) for a conditional rank test,
or 33 values for the exact rank theorem of section 6, build all
corresponding rows of \(W\), and retain their joint error set (5).
Taking more targets does
not consume more original time samples: it adds rows to the same linear
readout. It can, however, worsen their conditioning or make errors
strongly correlated. Equation (5) accounts for that correlation.

The Taylor targets are also explicit. For
\(L_jh=[u^j]h(0,0,u)\), the last factor in (11) is
\([u^j]T_n(u)\), \(n=m_3\). For \(j=0,\ldots,4\) these factors are

\[
\cos(n\pi/2),\quad n\sin(n\pi/2),\quad
-\tfrac12n^2\cos(n\pi/2),\quad
-\tfrac16n(n^2-1)\sin(n\pi/2),\quad
\tfrac1{24}n^2(n^2-4)\cos(n\pi/2).
\tag{12}
\]

They follow either from the recurrence for \(T_n\) or its differential
equation. Both upstream indices must be even for these targets to be
nonzero. Derivative targets amplify high degrees; frozen values avoid
that extra amplification and directly supply the implicit-polynomial
readout.

## 4. An explicit analytic envelope and a closed-form tail

Suppose every competitor extends holomorphically to a product of three
Bernstein ellipses of a common radius \(R>1\), and has modulus at most
\(M\) there. It is sufficient to have these bounds on a closed smaller
ellipse contained in the domain of holomorphy. Put \(q=R^{-1}\), and
\(r(m)=\#\{i:m_i>0\}\). Then

\[
\boxed{|a_m|\le b_m=2^{r(m)}M q^{|m|_1}.}
\tag{13}
\]

Proof. The even periodic function
\(g(\gamma)=h(\cos\gamma_1,\cos\gamma_2,\cos\gamma_3)\) is holomorphic
in the product strip \(|\operatorname{Im}\gamma_i|<\log R\).
Shifting each Fourier contour in the direction appropriate to its
index bounds the Fourier coefficient by \(Mq^{|m|_1}\). Combining the
\(2^{r(m)}\) equal signed coefficients gives the Chebyshev coefficient.
QED.

For a frozen value \(|\ell_{jm}|\le1\). If (8) holds exactly, its
remainder contribution is bounded by

\[
\sum_{m\notin S_d}b_m|\alpha_{jm}|
\le M(1+\|W_{j:}\|_1)S_d(q),
\tag{14}
\]

where

\[
\begin{split}
S_d(q)&=\sum_{l=d+1}^\infty(4l^2+2)q^l\\
&=q^{d+1}\left[
\frac{4(d+1)^2+2}{1-q}
+\frac{8(d+1)q}{(1-q)^2}
+\frac{4q(1+q)}{(1-q)^3}\right].
\end{split}
\tag{15}
\]

Indeed, \(\sum_{|m|_1=l}2^{r(m)}=4l^2+2\) for \(l\ge1\), as follows
by expanding \(((1+q)/(1-q))^3\). Summing the geometric series and its
first two derivatives gives the displayed tail.

For a difference of two class members use \(2M\) in (14). For a joint
direction \(v\), a safe tail in (5) is

\[
M\left(\|v\|_1+\|v^\top W\|_1\right)S_d(q).
\tag{16}
\]

Computing individual defects before bounding their tail can improve
this expression. Equations (13)--(16) have no omitted interpolation
constant. Their unproved optical input is a useful common \(R,M\) for
the relevant class. Admissibility without a uniform complex margin does
not supply useful values; near a TIR singularity \(R\) can approach one.

### 4a. A stronger joint analytic bound from Parseval

The same holomorphic bound contains more information than independent
coefficient bounds. Write \(\rho=\log R\), and set

\[
\lambda_m=2^{-r(m)}\prod_{i=1}^3\cosh(2\rho m_i).
\]

Then every class member obeys the single ellipsoid constraint

\[
\boxed{\sum_m\lambda_m|a_m|^2\le M^2.}
\tag{16a}
\]

Proof. Let \(\widehat g_k\) be the Fourier coefficients of the periodic
function in the proof of (13). Parseval on each shifted torus
\(\gamma+i\rho s\), \(s\in\{-1,1\}^3\), gives
\(\sum_k|\widehat g_k|^2e^{-2\rho k\cdot s}\le M^2\).
Averaging these eight inequalities changes the exponential multiplier
to \(\prod_i\cosh(2\rho k_i)\). Group the \(2^{r(m)}\) signed indices
corresponding to \(m\), each with coefficient
\(a_m/2^{r(m)}\). This is exactly (16a). If the complex bound is given
only on open strips, apply the argument at smaller radii and take the
monotone limit. QED.

Consequently the analytic term in (5) can be replaced by

\[
\boxed{
M\left(\sum_m\frac{|v^\top\alpha_{:m}|^2}{\lambda_m}\right)^{1/2}.
}
\tag{16b}
\]

This is Cauchy--Schwarz with the single common ellipsoid constraint.
It is valid to take the smaller of this bound and the coefficient-box
bound in (5). No independence or probability interpretation enters.

For exact matching through degree \(d\), a closed-form tail follows from
\(\lambda_m^{-1}\le4^{r(m)}q^{2|m|_1}\). For \(l\ge1\),

\[
\sum_{|m|_1=l}4^{r(m)}=32l^2-48l+28.
\tag{16c}
\]

To see this, count indices with one, two, and three positive entries:
their contributions are \(12\), \(48(l-1)\), and
\(32(l-1)(l-2)\), respectively. For \(n=d+1\) and \(s=q^2\),

\[
\begin{split}
\mathcal T_d(q)
&:=\sum_{l=d+1}^\infty(32l^2-48l+28)q^{2l}\\
&=s^n\left[
\frac{32n^2-48n+28}{1-s}
+\frac{(64n-48)s}{(1-s)^2}
+\frac{32s(1+s)}{(1-s)^3}\right].
\end{split}
\tag{16d}
\]

Thus the joint analytic tail is at most
\(M(\|v\|_1+\|v^\top W\|_1)\sqrt{\mathcal T_d(q)}\).
The sum before applying Cauchy--Schwarz has become a square sum, without
a statistical assumption.

There is also a direct kernel construction that does not truncate or
match a polynomial degree. Define

\[
\begin{split}
\mathcal K(u,v)
&=\sum_m\frac{\psi_m(u)\psi_m(v)}{\lambda_m}\\
&=\prod_{i=1}^3\left[
1+2\sum_{n=1}^\infty
\frac{T_n(u_i)T_n(v_i)}{\cosh(2\rho n)}\right].
\end{split}
\tag{16e}
\]

Absolute convergence justifies the product factorization. For a frozen
point \(u_*\), let \(K_{kl}=\mathcal K(u_k,u_l)\),
\(k_k=\mathcal K(u_k,u_*)\), and
\(k_{**}=\mathcal K(u_*,u_*)\). The analytic error for any weights is
exactly bounded by

\[
M\sqrt{k_{**}-2w^\top k+w^\top K w}.
\tag{16f}
\]

When \(K\) is positive definite, \(w=K^{-1}k\) minimizes the expression
under the square root, giving \(M\sqrt{k_{**}-k^\top K^{-1}k}\).
The total deterministic error still includes \(\sum_k\eta_k|w_k|\).
Weights chosen to trade noise amplification against analytic error can
be verified directly in (16f); the inverse formula is not itself a
certificate. The kernel and its truncation error have explicit
exponential series, so rational or outward-rounded verification is
possible. Positive definiteness follows for distinct sample sites:
all weights \(\lambda_m^{-1}\) are positive, and polynomials distinguish
a nonzero finite signed measure supported at distinct sites.

This provides an alternative to degree-eight matching. It changes no
optical premise: the useful common holomorphic domain and bound still
must be established over the candidate class.

## 5. Uncertain rotor extension

Use a nominal rotor \(\gamma_{ik}\) and phase coordinates referred to a
time center \(t_c\). Suppose every candidate rotor in the current box has

\[
|\gamma'_{ik}-\gamma_{ik}|
\le d_{ik}:=\delta\phi_i+|t_k-t_c|\delta\omega_i.
\tag{17}
\]

These are angular differences on a chosen local lift; a circular
distance bound may be used instead. If the candidate shape satisfies
\(|\partial_{\gamma_i}g|\le D_i\), comparison with the nominal sample
input gives

\[
|h(u_k)-y_k|\le\eta_k+\sum_iD_i d_{ik}.
\tag{18}
\]

Thus replace \(\eta_k\) by the right side of (18) throughout the dual
theorem. This remains a joint readout from one nominal matrix. Centering
at the midpoint of a record of duration \(T\) bounds
\(|t_k-t_c|\) by \(T/2\).

Under (13), one explicit common angular derivative bound is

\[
D_i\le\sum_m m_i b_m
=\frac{2Mq(1+q)^2}{(1-q)^4}.
\tag{19}
\]

For anisotropic ellipse radii replace the last expression by
\(M[2q_i/(1-q_i)^2]\prod_{j\ne i}(1+q_j)/(1-q_j)\).
This follows directly by differentiating the cosine basis and its
generating function.

A finer alternative retains each mode's phase uncertainty in (3), using
\(|\psi_m(u'_k)-\psi_m(u_k)|\le\min(2,\sum_i m_i d_{ik})\).
Neither alternative certifies the rotor box itself. A rotor box obtained
only from a local fit cannot support a global T5 conclusion.

## 6. The common implicit polynomial and the 25-column matrix

The separate optical note supplies, in its stated regime, an identity

\[
H(u,X)=\sum_{i=0}^4\sum_{j=0}^4h_{ij}u^{2i}X^j=0
\tag{20}
\]

on the last-prism response, with a nonzero coefficient vector. For the
notation of that note, the natural projective chart is

\[
h_{04}=(1-\sigma^2)^2>0.
\tag{21}
\]

Normalize by this coefficient, so that \(h_{04}=1\). This requires the
physical hypothesis \(|\sigma|<1\). The algebraic identity and its branch
conditions must be proved independently; fitting a quartic is not a
proof of (20).

For \(J\) frozen values \(X_l=h(0,0,v_l)\), form

\[
V(X)_{l,(i,j)}=v_l^{2i}X_l^j\quad (0\le i,j\le4).
\tag{22}
\]

Let \(c=(0,4)\) be the normalized column, let \(A(X)\) be the other 24
columns, and set \(b(X)=-V(X)_{:c}\). Every compatible prism has one
common normalized coefficient vector \(a\in\mathbb R^{24}\) satisfying

\[
A(X)a=b(X).
\tag{23}
\]

At least 24 rows are needed to certify full column rank of \(A\).
Twenty-four exact rows suffice if that rank holds; a 25th row adds a
consistency equation. Dimension counting alone does not establish rank
on physical response values. In particular, repeated nodes, special
parameters, or a lower-degree implicit relation may defeat the test.

**Theorem 1a (33 values guarantee exact projective readout).** Suppose
the optical polynomial, written as \(\mathcal H(v,X)=H(u,X)\) with
\(v=u^2\), is primitive and irreducible in \(\mathbb R[v,X]\), with
degree exactly four in each variable. At any 33 physical response points
\((v_l,X_l)\) with distinct \(v_l\), the matrix (22) has rank 24.

Proof. Let \(P(v,X)\) be any polynomial of degree at most four in each
variable vanishing at the 33 points. If \(P\) is not a scalar multiple
of \(\mathcal H\), irreducibility and Gauss's lemma imply that
\(\operatorname{Res}_X(\mathcal H,P)\) is a nonzero polynomial in \(v\).
Its degree is at most

\[
\deg_X(\mathcal H)\deg_v(P)
+\deg_X(P)\deg_v(\mathcal H)\le32.
\tag{22a}
\]

This bound follows from the Sylvester determinant: every term uses
\(\deg_X(P)\) coefficients of \(\mathcal H\) and
\(\deg_X(\mathcal H)\) coefficients of \(P\). Each common response
point supplies a root of the resultant, contradicting the 33 distinct
values. Hence every null vector is a scalar multiple of \(\mathcal H\),
so the 25-column matrix has a one-dimensional nullspace. The zero
polynomial is already included. QED.

The polynomial's primitive irreducibility and exact bidegrees are
optical hypotheses, not conclusions of this linear-algebra argument.
The last-prism note supplies their stated nondegenerate regime. One
must check that regime before invoking this theorem; a vanishing wedge
or a cancellable physical factor cannot be silently included.
Distinct tilts \(u\) do not suffice when two have the same square.

This gives a deterministic, finite number of selected responses for
the compositional bridge: 33 rows of \(W\) applied to the original
200 samples, followed by a 33-by-25 matrix. Exact rank at 33 nodes does
not bound its conditioning. The certificates below provide that
quantitative step when their inequalities succeed.

Scaling or translating \(X\) by a known nonzero scale before forming
the matrix preserves the 25-dimensional polynomial span and can greatly
improve conditioning. The resulting coefficient transformation is a
known invertible triangular linear map; bounds must be transformed back
before using the optical formulas. No such scaling can manufacture rank.

## 7. Deterministic rank and coefficient certificate

Suppose the dual readout gives a center \(\widehat X=Wy\), radii
\(\delta_l\), and the stronger support function \(\mathcal E\) from (5).
First, simple entrywise matrix enclosures suffice. Set
\(A_0=A(\widehat X)\), \(b_0=b(\widehat X)\). For column \((i,j)\), put
\(B_l=|\widehat X_l|+\delta_l\) and

\[
\Delta V_{l,(i,j)}
=|v_l|^{2i}\sum_{r=1}^j\binom jr
 |\widehat X_l|^{j-r}\delta_l^r
\le |v_l|^{2i}jB_l^{j-1}\delta_l,
\tag{24}
\]

with zero when \(j=0\). Binomial expansion proves the first bound.
Extract \(\Delta A,\Delta b\) from the appropriate columns. Then every
compatible response obeys \(|A-A_0|\le\Delta A\) and
\(|b-b_0|\le\Delta b\).

Choose any fixed preconditioner \(R\in\mathbb R^{24\times J}\), a proposed
coefficient center \(a_0\), and define the nonnegative matrix and vector

\[
\begin{split}
Q&=|I-RA_0|+|R|\Delta A,\\
r&=|R(b_0-A_0a_0)|+|R|(\Delta b+\Delta A|a_0|).
\end{split}
\tag{25}
\]

All absolute values and inequalities in this section are componentwise.

**Theorem 2 (uniform chart rank and coefficient bounds).** If there is a
positive vector \(s\) and a number \(q<1\) with

\[
Qs\le q s,
\tag{26}
\]

then every matrix \(A\) in the enclosure has full column rank 24.
Every compatible normalized implicit coefficient vector satisfies

\[
\boxed{
|a-a_0|\le (I-Q)^{-1}r
\le\frac{\max_i(r_i/s_i)}{1-q}\,s.
}
\tag{27}
\]

An especially simple certificate stores an explicit nonnegative vector
\(d\) and verifies \(r+Qd\le d\); together with (26), it proves
\(|a-a_0|\le d\) without evaluating a matrix inverse.

Proof. For every admissible \(A\), \(|I-RA|\le Q\), hence the linear
map \(I-RA\) is a contraction in the norm
\(\|x\|_{s,\infty}=\max_i|x_i|/s_i\). Thus \(RA\) is invertible and
\(A\) is injective. If \(Aa=b\), subtraction of \(a_0\) gives

\[
a-a_0=(I-RA)(a-a_0)+R(b-Aa_0).
\]

Therefore \(|a-a_0|\le Q|a-a_0|+r\). The convergent nonnegative
Neumann series gives (27), and (26) gives its scalar upper bound.
The supersolution statement follows by applying the same series to
\(r\le(I-Q)d\). QED.

The certificate is an explicit inverse-residual check, not an SVD
threshold or a statistical noise calculation. The preconditioner and
centers may be proposed numerically, but the inequalities must be
verified with outward rounding or exact rationals. Failure of (26) is
inconclusive; it is not a proof of ambiguity or poor conditioning.

For any exact compatible response, (20) gives a nonzero null vector of
\(V\), while Theorem 2 gives \(\operatorname{rank}V\ge24\). Hence

\[
\operatorname{rank}V=24,\qquad \dim\ker V=1.
\tag{28}
\]

Thus this finite certificate alone establishes uniqueness of the common
projective polynomial on the selected data. It does not need a generic
rank argument. More generally, deleting any column and certifying the
remaining 24 columns proves that every nonzero null vector has a nonzero
coefficient in the deleted column. This can certify a projective chart
even when no optical formula like (21) is available.

The theorem encloses every exact solution; it does not assert that a
solution exists in the response bands. The additional rows provide a
necessary common-polynomial consistency check. For any fixed matrix
\(P\) and any verified coefficient radius \(d\), compatibility implies

\[
\boxed{
|P(A_0a_0-b_0)|
\le |PA_0|d+
|P|\bigl[\Delta b+\Delta A(|a_0|+d)\bigr].
}
\tag{28a}
\]

This follows by subtracting \(Aa=b\) and using \(|a-a_0|\le d\).
A violated component excludes every common polynomial satisfying the
enclosures. A useful choice is \(P=I-A_0R\); when \(RA_0=I\) exactly,
the \(|PA_0|d\) term vanishes. Passing this necessary check still does
not establish existence or physical factorization.

A Euclidean lower-gap version is also explicit. If verified constants
\(q_2<1\), \(r_2\) satisfy

\[
\|I-RA_0\|_2+\|R\|_2\|\Delta A\|_2\le q_2,
\qquad \|R\|_2\le r_2,
\tag{29}
\]

then every enclosed \(A\) satisfies

\[
\sigma_{\min}(A)\ge(1-q_2)/r_2.
\tag{30}
\]

This follows from \(\|RAx\|_2\ge(1-q_2)\|x\|_2\). At an exact
compatible response the nonzero singular gap of \(V\) is at least the
same bound: the extra column lies in the column space of \(A\), and
\(VV^\top=AA^\top+V_{:c}V_{:c}^\top\). Norm upper bounds can use
\(\|B\|_2\le\sqrt{\|B\|_1\|B\|_\infty}\); evaluating a floating-point
SVD is not needed for this certificate.

There is also a closed-form sufficient tolerance for the frozen values.
Fix a radius \(\bar\delta>0\), and form a derivative-majorant matrix
for the 24 retained columns,

\[
L_{l,(i,j)}=|v_l|^{2i}j
(|\widehat X_l|+\bar\delta)^{j-1}
\quad(j\ge1),\qquad L_{l,(i,0)}=0.
\tag{30a}
\]

For uniform response uncertainty \(\delta_l\le\delta\le\bar\delta\),
\(\Delta A\le\delta L\). In an unweighted infinity norm put

\[
q_0=\|I-RA_0\|_\infty,\qquad
C_A=\||R|L\|_\infty.
\tag{30b}
\]

If \(q_0<1\), every

\[
\boxed{
0\le\delta\le\bar\delta,\qquad
\delta C_A<1-q_0
}
\tag{30c}
\]

certifies rank 24 throughout the response box. The case \(C_A=0\)
needs no restriction from the second inequality. A corresponding
coefficient radius follows from (27), with denominator
\(1-q_0-\delta C_A\). The actual functional errors in (5), including
analytic and rotor terms, must satisfy this tolerance; the existence
of a positive tolerance under exact rank is not evidence that the
native allowance lies below it.

## 8. A sharper coefficient residual that retains common sample errors

The basic \(r\) in (25) separately bounds each entry of the perturbed
matrix. One can keep the shared record error through the preconditioner.
Let \(h_0\) be \(a_0\) with its normalized coefficient inserted, and put

\[
p_l(X)=\sum_{i,j}(h_0)_{ij}v_l^{2i}X^j,
\qquad p_0=(p_l(\widehat X_l))_l,
\qquad D_p=\operatorname{diag}(p'_l(\widehat X_l)).
\tag{31}
\]

Choose bounds \(M_{2,l}\ge\sup_{|X-\widehat X_l|\le\delta_l}|p_l''(X)|\).
For example,

\[
M_{2,l}=\sum_{i=0}^4\sum_{j=2}^4
 |(h_0)_{ij}|\,|v_l|^{2i}j(j-1)B_l^{j-2}
\tag{32}
\]

is valid. Taylor's theorem with an integral remainder gives

\[
p(X)=p_0+D_p(X-\widehat X)+r^{(2)},
\quad |r_l^{(2)}|\le\tfrac12M_{2,l}\delta_l^2.
\tag{33}
\]

For row \(i\) of \(RD_p\), let \(v_i^\top=(RD_p)_{i:}\). Since
\(b(X)-A(X)a_0=-p(X)\), an improved valid residual vector in Theorem 2 is

\[
\boxed{
\widetilde r_i
=|(Rp_0)_i|+\mathcal E(v_i)
 +\tfrac12\sum_l|R_{il}|M_{2,l}\delta_l^2.
}
\tag{34}
\]

Use \(\widetilde r\) in place of \(r\) in (27), or their componentwise
minimum. Proof: multiply (33) by \(R\) and apply the joint support
inequality (5) to its linear part. QED.

In particular, the contribution from the original 200 bounded sample
errors is

\[
\sum_k\eta_k|(RD_pW)_{ik}|,
\tag{35}
\]

not the generally larger expression obtained by first replacing every
frozen value by an independent interval. Likewise the analytic remainder
contribution is \(\sum_m b_m|(RD_p\alpha_{:m})_i|\). This preserves one
common polynomial and the common source of its perturbed rows.

The rank matrix \(Q\) may still use the simple entrywise bound (24).
Keeping more correlation there is optional; the displayed certificate
is already rigorous for every response in the larger box enclosure.

## 9. What earlier finite-record measurements did and did not prove

Three distinctions are necessary before using the previous notes as
premises.

1. **A sum of coefficient upper bounds is not a minimax lower bound.**
   `experiments/identifiability_layer2.py`, mode `torus`, iterates
   componentwise magnitude upper bounds and then sums them. Its
   approximately \(N\epsilon\) behavior describes that relaxation.
   It does not establish a necessary error floor for a function-space
   argument, a short record, or the physical parametric class.

   In fact, for a common rotor and Lipschitz constants \(L,L'\), let
   \(\rho_K\) be a genuine covering radius of the sampled sites. For any
   torus point, take a nearest sample site and use the triangle
   inequality. This proves

   \[
   \|G'-G\|_\infty\le\epsilon+(L'+L)\rho_K.
   \tag{36}
   \]

   Along a dense sampled irrational orbit, \(\rho_K\to0\). Thus a
   uniform class Lipschitz bound gives an error tending to
   \(\epsilon\), contradicting a universal \(N\epsilon\) floor for
   arbitrarily long records. This argument says nothing about whether
   the numerical constant at 10 seconds is useful.

2. **Coverage estimates do not prove impossibility.** The mode
   `coverage` takes a maximum over 6,000 random query points, measures
   their nearest distances to a densely sampled orbit, uses derivative
   norms from a single truth's finite Fourier grid, and omits the
   constants and stencil geometry of multivariate interpolation.
   These are estimates, not a certified continuous covering radius or
   a uniform competitor bound. For orders above one, a nearest-distance
   estimate alone does not supply a valid interpolation stencil.
   Moreover, an upper-error estimate, even if made rigorous, cannot
   establish a lower bound on all possible readouts. The statements
   "a property of the record" and "no decomposition is available" at
   10 seconds were not consequences of those calculations.

3. **The measured polynomial projection is not the Taylor map.**
   `experiments/identifiability_decomp.py` constructs a 14-by-14-by-14
   tensor Chebyshev grid, evaluates the exact shape there, and computes
   `pinv(EG) @ h_axis(...)` in a monomial basis. These are coefficients
   of a discrete least-squares polynomial projection. They are not
   derivatives at the cube center. The resulting identity
   \(F=EC+R\) is valid by definition, and its reported finite-difference
   Jacobians concern that projection. They cannot be identified with
   the Taylor-coefficient map used by the last-prism elimination.
   Establishing a quantitative bridge between the two maps requires
   its own approximation bound.

The new dual theorem uses the same broad idea of separating a linear
evaluation from a nonlinear coefficient family. Its additions are
targeting selected functionals, retaining their joint data error,
allowing certified finite matching defects, and feeding those errors
into a common implicit-polynomial certificate. It does not claim a new
general theory of optimal recovery or eliminate the need for global
optical bounds.

## 10. Remaining mathematical and numerical obligations

The conclusions above are explicit conditional implications. To use
them for T5 on the native record, all of the following still have to be
supplied for every relevant compatible system:

- A globally justified rotor enclosure, including physical orders and
  branches, to support the nominal matrix or the uncertainty allowance
  in (18).
- A useful common coefficient envelope, for example a certified
  holomorphic domain and its \(R,M\), or a different valid envelope
  obtained directly from the optical model. A truth-only tail estimate
  is insufficient. Admissibility along the observed time path alone
  does not ensure admissibility on the full torus or on a selected
  frozen slice. Competitors that reach TIR away from the observed path
  need their own treatment or a proved exclusion before this bridge
  can be applied to the entire prior.
- Verified weights, functional defects, and joint frozen-slice errors
  from the actual 200 samples. No values of these constants have been
  certified in this note.
- For each implicit polynomial, a successful rank certificate (26) and
  coefficient radius (27) or (34), together with the exact optical
  identity and the required branch constraints. A null vector in an
  approximate matrix is not a substitute.
- A globally valid inversion of the resulting coefficient boxes to
  physical last-prism parameters and entering rays, followed by the
  corresponding certified upstream steps. Unique polynomial readout
  alone does not prove unique physical factorization.

If a selected physical summary map \(C(p)=(L_jh_p)_j\) has a known global
lower modulus \(\|C(p')-C(p)\|_\infty\ge\mu\|p'-p\|\), then the
response-error bound divided by \(\mu\) gives a parameter bound. A
stronger remainder comparison is possible when
\(|a_m(p')-a_m(p)|\le b_m^{\mathrm{diff}}\|p'-p\|\) holds globally on
the stated competitor set. In that case define

\[
D_W=\max_j\sum_m b_m^{\mathrm{diff}}|\alpha_{jm}|,
\qquad \Gamma=\max_j\sum_k|W_{jk}|.
\]

For uniform direct sample discrepancy \(\epsilon\),

\[
\boxed{
(\mu-D_W)\|p'-p\|
\le\Gamma\epsilon+\text{the bounded rotor contribution}.
}
\tag{37}
\]

It is necessary to prove \(\mu>D_W\). A pointwise Jacobian rank or a
local singular value does not supply this global lower modulus. A
mean-value estimate for the coefficient differences also requires an
admissible connecting region; it cannot silently pass through TIR.

The present result reopens a finite-data compositional route that the
previous estimates had not ruled out. It neither proves that this route
will meet the 10-second allowance nor provides an accuracy obstruction
when its sufficient inequalities fail. T5 remains open.

## 11. Algebraic checks performed for this note

An exact SymPy check verified the five Chebyshev coefficient formulas
(12) for degrees 0 through 30. The two closed-form tails (15) and (16d)
were checked symbolically by subtracting their first summand and the
same expression with the start index incremented; both differences
simplified to zero. The weighted shell generating function expands as
\(1+12s+60s^2+172s^3+348s^4+588s^5+892s^6+\cdots\), agreeing with (16c).
These checks verify arithmetic in the displayed formulas. They are
not optical experiments, numerical rank certificates, or evidence of
T5 recovery. The proofs, including the hypotheses they require, are
given above.

## 12. A uniform local analytic domain from the original prior

The whole torus need not be admissible. There is nevertheless a fixed
complex neighborhood of the flat state on which every original-prior
shape is analytic and uniformly bounded. This statement is independent
of the record and of all rotation speeds.

Use the rational outer bounds already proved in
`GLOBAL_OPTICAL_MARGINS.md`:

\[
13/10\le n_i\le181/100,\quad |A_i|\le1/3,\quad
|\tan\theta_0|\le1/2,\quad |p_{\rm initial}|\le8,
\]

with glass thickness three, the first two air distances at most 15,
and the last distance at most 200. Here \(p_{\rm initial}\) includes
the source-to-first-prism propagation. These are outer bounds on the
stored prior, not a replacement of its endpoints by rounded-in values.

**Theorem 3 (all-prior local holomorphy).** For every real physical
parameter vector in this prior, its reduced per-axis shape \(h(u)\)
extends holomorphically to the complex polydisc

\[
|u_i|<3/100\quad(i=1,2,3),
\]

and satisfies \(|h|<203\) on its closure with a slightly reduced
radius. In fact the same estimates hold on \(|u_i|\le3/100\), with
strict margins, so an open neighborhood of that closed polydisc is
available for each member. The constants below are uniform over the
whole prior.

Proof. Write \(s_i=A_i u_i\), so \(|s_i|\le1/100\). Propagate complex
direction components using the square-root branches that are positive
at the flat state:

\[
\begin{split}
c_i&=\sqrt{1-s_i^2},&B_i&=\sqrt{n_i^2-x_{i-1}^2},\\
q_i&=c_i x_{i-1}+s_iB_i,&\chi_i&=\sqrt{1-q_i^2},\\
x_i&=c_iq_i-s_i\chi_i,&z_i&=s_iq_i+c_i\chi_i.
\end{split}
\tag{38}
\]

For the incoming real beam \(|x_0|\le1/2\). We prove inductively
\(|x_i|\le1/2+i/30\le3/5\). If \(|x_{i-1}|\le3/5\), then

\[
9999/10000<|c_i|\le10001/10000=:c_*,\qquad
23/20<|B_i|<2,
\]

by the lower and upper modulus bounds for their radicands. Consequently

\[
|q_i|\le c_*|x_{i-1}|+1/50<5/8,
\qquad 31/40<|\chi_i|<6/5.
\]

The square roots are holomorphic here: their radicands remain in discs
centered at a positive real number whose radius is strictly smaller
than that center. Moreover

\[
|x_i|\le c_*^2|x_{i-1}|+(2c_*+6/5)/100
<|x_{i-1}|+1/30,
\]

which closes the induction, and

\[
|z_i|\ge|c_i\chi_i|-|s_iq_i|
>(9999/10000)(31/40)-1/160>3/4.
\tag{39}
\]

Thus the air slopes \(t_i=x_i/z_i\) have modulus less than \(4/5\).
The glass slopes \(\tau_i=x_{i-1}/B_i\) have modulus less than
\(12/23<3/5\), and the face slopes \(m_i=s_i/c_i\) have modulus less
than \(1/99\). In particular

\[
|1-m_i\tau_i|>99/100.
\tag{40}
\]

All position expressions are therefore holomorphic. The exact transfer
is

\[
p_i=\frac{p_{i-1}+3\tau_i}{1-m_i\tau_i}(1-m_it_i)+D_it_i.
\]

Its modulus is bounded by

\[
|p_i|<(21/20)(|p_{i-1}|+9/5)+(4/5)D_i,
\tag{41}
\]

because \((1+(4/5)/99)/(99/100)<21/20\). Starting from eight,
the first two bounds are respectively less than 23 and 39. The final
one is less than
\((21/20)(39+9/5)+160=202.84<203\). QED.

An immediate quantitative consequence is that the rescaled shape

\[
\widetilde h(v)=h(v/50)
\]

has the class-wide Bernstein-ellipse constants

\[
\boxed{R=2,\qquad M=203.}
\tag{42}
\]

Indeed, the ellipse of radius two has semimajor axis \(5/4\), so each
scaled complex coordinate has modulus at most \((1/50)(5/4)=1/40<3/100\).
Thus the analytic premise in sections 1--5 is closed on the local cube
\(|u_i|\le1/50\), even for competitors that reach TIR elsewhere.
Thirty-three distinct squared tilts inside this small local interval
are enough for the exact last-prism polynomial theorem, in its stated
nondegenerate regime. Their conditioning may be extremely poor; no
native error tolerance follows from exact rank.

The original 200 sites need not lie in this cube. Equations (42) and
(5) may be applied directly to the subset of sites that does lie there,
or to sites covered by another proved domain. They do not justify
using (42) for evaluation at arbitrary sites outside its domain.

### 12a. A safe real slab with the entire last-prism tilt range

A larger real domain is available when only the upstream coordinates
are restricted. For every original-prior shape, the slab

\[
\boxed{|u_1|,|u_2|\le1/100,\qquad |u_3|\le1}
\tag{42a}
\]

is strictly transmitted and forward, with all intersection
denominators positive. In particular it includes the whole real
last-prism slice at the flat upstream state.

Proof. The beam satisfies
\(|x_0|=|\sin\theta_0|\le25\pi/180<55/126<7/16\).
For each of the first two prisms, \(|s_i|\le1/300\), hence
\(|m_i|<1/299\). If the incoming direction is within the bounds below,
\(|q_i|\le|x_{i-1}|+(181/100)/300<46/100\). Therefore the transmitted
branch exists; directly,
\(z_i=c_i\sqrt{1-q_i^2}+s_iq_i>0\).
The exact Snell identity gives

\[
x_i-x_{i-1}=m_i(B_i-z_i),\qquad
|x_i-x_{i-1}|\le(181/100)|m_i|,
\tag{42b}
\]

since \(0<B_i\le181/100\) and \(0<z_i\le1\). Induction now gives
\(|x_i|<7/16+i(181/29900)\) for \(i=1,2\), and in particular

\[
|x_2|<7/16+181/14950<9/20.
\]

This also verifies the incoming bounds used to establish each preceding
exit guard; the argument does not assume upstream admissibility.

The wedge limit supplies the slightly sharper bound
\(|s_3|\le|A_3|\le\sin18^\circ=(\sqrt5-1)/4<31/100\).
The maximum possible last guard magnitude is bounded by the maximum of

\[
r\sqrt{1-s^2}+s\sqrt{n^2-r^2},\qquad
0\le r\le9/20,\quad0\le s\le31/100,\quad13/10\le n\le181/100.
\]

Its derivatives with respect to \(r,s,n\) are nonnegative throughout
this box, and the first two are strictly positive: here
\(\sqrt{1-s^2}>19/20\),
\(\sqrt{n^2-r^2}>6/5\), and the negative derivative terms are smaller
than \((9/20)(31/100)/(19/20)\) or
\((9/20)(31/100)/(6/5)\). At the maximizing corner,
\(\sqrt{1-(31/100)^2}<24/25\) and
\(\sqrt{(181/100)^2-(9/20)^2}<44/25\). Consequently

\[
|q_3|<(9/20)(24/25)+(31/100)(44/25)=611/625,
\qquad \chi_3>1/5.
\tag{42c}
\]

Forward propagation needs a separate check. If \(s_3q_3\ge0\), then
\(z_3=c_3\chi_3+s_3q_3>(19/20)(1/5)=19/100\).
If \(s_3q_3<0\), the term \(s_3B_3\) opposes the sign of \(q_3\), so
\(|q_3|\le|x_2|c_3\le9/20\). Thus

\[
z_3>(19/20)(89/100)-(31/100)(9/20)>7/10.
\]

The first two outputs have still larger forward margins by their
\(|q_i|<46/100\) bounds. Finally, throughout the slab the glass slope
has modulus less than \((9/20)/(6/5)=3/8\) and every face slope is
less than \(1/3\), so

\[
1-m_i\tau_i>7/8.
\tag{42d}
\]

This proves strict transmission, forwardness and positive intersection
denominators on the whole slab. QED.

The uniform real guard bounds and compact prior imply a common complex
neighborhood of this slab by continuity of the finite algebraic
expressions and their chosen branches. No explicit width or modulus
bound for that larger complex neighborhood is claimed here. The
explicit complex constants (42) remain those for the smaller cube.
In particular, (42a) removes off-path TIR as an obstruction to defining
the full last-prism slice, but does not supply its noisy values from
the observed samples.

## 13. Every admissible state has a common path to flat prisms

Off-path TIR does not disconnect an admissible configuration from the
flat configuration. There is a particular order in which the tilts can
be removed without encountering a new boundary.

**Theorem 4 (downstream-first flattening).** Fix a shape in the original
prior. Suppose its three-prism ray at \(u\in[-1,1]^3\) is strictly
transmitted and forward, with positive intersection denominators.
The piecewise coordinate path

\[
(u_1,u_2,u_3)\longrightarrow(u_1,u_2,0)
\longrightarrow(u_1,0,0)\longrightarrow(0,0,0),
\tag{43}
\]

with straight segments in the indicated coordinates, is admissible
throughout. No assumption of positive glass or air propagation lengths
is made. The same coordinate path is admissible for any finite set of
shapes for which its starting state is admissible.

Proof. Consider the segment zeroing prism \(j\); all later prisms are
already flat. The incoming air angle \(\theta\) at prism \(j\) stays
fixed. Its internal angle is
\(a=\arcsin(\sin\theta/n)\). Varying \(u_j\) towards zero varies
\(\phi=\arcsin(A_ju_j)\) between its original value and zero, regardless
of the sign of \(A_j\).

Throughout the original prior,
\(|a+\phi|\le\arcsin(10/13)+18\text{ degrees}<\pi/2\).
Therefore

\[
q(\phi)=n\sin(a+\phi),\qquad q'(\phi)=n\cos(a+\phi)>0.
\tag{44}
\]

It lies between its original strictly transmitted value and
\(q(0)=\sin\theta\), also strictly inside \((-1,1)\). On this interval

\[
\theta_{\rm out}(\phi)=\arcsin q(\phi)-\phi,
\qquad
\theta'_{\rm out}(\phi)
=\frac{n\cos(a+\phi)}{\sqrt{1-q(\phi)^2}}-1>0,
\tag{45}
\]

since \(n^2\cos^2(a+\phi)-(1-q^2)=n^2-1>0\). Its angle remains
between the original forward output angle and the forward incoming
angle \(\theta\). Every later flat prism transmits that same forward
angle. Earlier prisms were not changed. Finally,
\(1-m\tau\), with \(m=\tan\phi\) and fixed \(\tau=\tan a\), is
between its original positive value and one. Thus all required guards
remain strict. Apply this argument for \(j=3,2,1\). QED.

The proof provides an explicit inherited margin. Let the initial ray's
exit square-root guards be \(\chi_j=\sqrt{1-q_j^2}\), its air-direction
vertical components be \(z_0,z_1,z_2,z_3>0\), and its intersection
denominators be \(d_j=1-m_j\tau_j>0\). All along (43),

\[
\boxed{
\chi_{\rm every\ exit}\ge
\delta:=\min(\chi_1,\chi_2,\chi_3,z_0,z_1,z_2,z_3),\quad
z_{\rm every\ air\ ray}\ge\min_jz_j,\quad
1-m\tau\ge\min(1,d_1,d_2,d_3).
}
\tag{46}
\]

For each varied prism, (44) bounds \(|q|\) by the larger endpoint
magnitude; (45) bounds the largest absolute output angle by the larger
endpoint angle. Downstream flat guards equal the corresponding
vertical component. These observations prove (46) on each successive
segment. Uniform lower bounds on a class of starting guards therefore
give uniform real path margins. Strict admissibility alone gives a
positive margin per instance, not a class-wide lower bound.

The prior itself supplies positive lower bounds for air vertical
components and intersection denominators; it does not supply a
positive exit-TIR margin at every admissible configuration. An
observation-dependent bound on the starting exit margins can be
inserted into (46) when separately proved.

In particular, the common admissible domain of two fixed shapes in the
normalized cube is path connected: both have (43), with the same
coordinates, leading to zero. Its interior is connected as well; paths
from interior points stay in the cube interior and retain strict
guards. Theorem 3 supplies a common open neighborhood of zero.

## 14. Exact algebraic continuation needs no whole-torus admissibility

The preceding path removes a topological obstruction. The algebraic
nature of the shape map supplies a second useful fact for a continuous
record with a common known rotor. This is an exact theorem, not a
finite-noise estimate.

**Lemma 5 (Zariski density on a time interval).** Let
\(u_i(t)=\cos(\omega_it+\phi_i)\), and suppose \(\omega_1,\omega_2,\omega_3\)
are rationally independent. If a real polynomial \(P(u)\) vanishes on
these inputs for every \(t\) in a nonempty open interval, then
\(P\) is the zero polynomial. The same statement holds for sines.

Proof. The composition is a finite exponential sum with frequencies
\(m\cdot\omega\), \(m\in\mathbb Z^3\). Rational independence makes
distinct indices have distinct frequencies. Differentiating at one
interior time gives an invertible Vandermonde system, so every
exponential coefficient vanishes. Hence \(P(\cos\gamma_1,\cos\gamma_2,
\cos\gamma_3)\) vanishes on the entire torus, and therefore \(P\)
vanishes on the cube. A polynomial vanishing on an open cube is zero.
Sine inputs are phase shifts of cosine inputs. QED.

**Theorem 6 (shape equality propagates to the flat state).** Let two
original-prior shapes have a common ordered rotor as in Lemma 5. Suppose
their guarded responses are defined and equal on a nonempty open time
interval. Then their per-axis shape functions agree on their common
admissible interior, including a neighborhood of the flat state. Neither
shape is assumed admissible on the whole torus.

Proof. The exact shape is algebraic in \(u\): formula (38), followed by
the rational position transfers, is a finite tower of square roots and
rational operations with real constant parameters. Choose the
primitive irreducible minimal polynomials
\(P(u,X),P'(u,X)\in\mathbb R[u_1,u_2,u_3,X]\) of the two algebraic
functions. They have positive degree in \(X\). On the observed interval
both have the same real root \(X(t)\), so

\[
\operatorname{Res}_X(P,P')(u(t))=0.
\]

Lemma 5 makes this resultant identically zero. Gauss's lemma and
irreducibility imply that \(P,P'\) are associates: there is one common
minimal polynomial, up to a nonzero real scalar.

In characteristic zero this polynomial is separable over
\(\mathbb R(u_1,u_2,u_3)\). Its leading coefficient and its resultant
with its \(X\)-derivative are nonzero polynomials in \(u\). By Lemma 5
their evaluations cannot vanish throughout the time interval. Choose
a time where both are nonzero and the normalized inputs are interior
to the cube; excluded times are isolated. At this point the common
observed root is simple. The implicit-function theorem gives a unique
analytic root on a three-dimensional neighborhood. The two physical
shape functions coincide there.

Theorem 4 makes their common admissible interior connected. The identity
theorem for real-analytic functions then makes them equal throughout
that interior, in particular on the uniform neighborhood in Theorem 3.
QED.

This theorem can supply the exact flat-slice input to the one-prism
algebraic inverse without the whole-torus assumption. Its rotor is
already common, ordered, and rationally independent. It does not prove
rotor extraction under these weaker physical assumptions, handle
arbitrary speed relations, or replace a sampled record by a continuous
germ.

There is a finite exact norming counterpart. If a polynomial resultant
\(P(u)\) has total degree at most \(D\), its composition with the rotor
has at most

\[
M_D=1+\sum_{l=1}^D(4l^2+2)
=\frac{4D^3+6D^2+8D+3}{3}
\tag{47}
\]

distinct signed lattice frequencies. If all corresponding discrete
phase factors \(e^{i m\cdot\omega\Delta t}\) are distinct, zeros at
\(M_D\) consecutive sample times force the composition, and hence the
polynomial, to vanish identically: this is the ordinary exponential
Vandermonde argument. The condition is finite, explicit, and includes
sampling aliasing. For \(D=4\), \(M_D=129\); for \(D=5\), it is 231.
This does not give a 200-sample theorem for the full shape pair: no
degree-four resultant for that pair has been established. The
three-prism radical tower may produce much larger degrees. Particular
polynomial evaluation matrices can need fewer samples, but their rank
and conditioning then have to be certified directly.

## 15. What the local domain and the path cannot supply

There is a precise reason why the results above do not automatically
turn 200 point values into the required local slice values.

First, the prior does not ensure that the sampled normalized orbit
visits the local cube of Theorem 3. For instance, zero or sufficiently
small speeds with allowed nonzero phases can keep a normalized
coordinate outside that cube for the entire finite observation window.
A particular measured pattern may exclude such rotors, but that is a
data-dependent inference, not a consequence of the local analytic
domain.

Second, even a bounded analytic class on a common connected complex
domain is not determined by finitely many point values. If a desired
target \(u_*\) differs from the finite sample sites \(u_k\), choose
linear polynomials \(\ell_k\) with
\(\ell_k(u_k)=0\) and \(\ell_k(u_*)=1\). Their product

\[
p(u)=\prod_k\ell_k(u)
\tag{48}
\]

is an entire polynomial that vanishes at every sample and equals one
at the target. On any fixed bounded complex domain its norm is finite.
Multiplying it by a sufficiently small nonzero constant preserves any
strict analytic norm budget around a reference function, while changing
the target and leaving every sample exactly unchanged. This proves a
strictly positive worst-case uncertainty for a function-space class.
It does not show that the uncertainty exceeds the native allowance,
or that such a perturbation is an optical shape.

Adding a low-degree last-prism curve only on the target slice does not
remove this function-space obstruction. Suppose no sample lies on the
line \(u_1=u_2=0\), and choose two distinct analytic one-prism responses
\(F_1(u_3),F_2(u_3)\) in a common guarded interval containing the sample
third coordinates and the target interval. Put
\(B(u)=u_1^2+u_2^2\). Polynomial interpolation on the distinct finite
sites gives a polynomial \(q\) satisfying

\[
q(u_k)=\frac{F_1(u_{3k})-F_2(u_{3k})}{B(u_k)}.
\]

Then

\[
h_1(u)=F_1(u_3),\qquad
h_2(u)=F_2(u_3)+B(u)q(u)
\tag{49}
\]

agree at every sample, while their frozen last-prism slices are the
different exact curves \(F_1,F_2\). Nearby choices of the two curves
make this perturbation arbitrarily small on compact common domains.
These are examples in the relaxed analytic-function class, not claimed
three-prism optical counterexamples. They prove that the full physical
shape constraints, or a quantitative readout error small enough for
the physical inverse, cannot be omitted merely because the target
slice has a 25-coefficient implicit equation.

Finally, arbitrary speed relations defeat the Zariski-density step.
With equal phases and \(\omega_1=\omega_2=\omega_3\), the whole orbit
satisfies \(u_1=u_2=u_3\), and \(u_1-u_3\) is a nonzero polynomial
vanishing on it while changing the target line. Even positivity of
all first partial derivatives does not fix this relaxed-class issue:
the functions \(C(u_1+u_2+u_3)\) and
\(C(u_1+u_2+u_3)+a(u_1-u_3)\), with \(|a|<C\), have strictly positive
partials and the same orbit restriction but different frozen slices.
Again this is an obstruction to an inference based only on analyticity,
monotonicity and the rotor orbit, not a claim that exact speed collisions
destroy local identifiability of the full physical model.

The resulting conclusion is definite. Off-path TIR can be removed as
an assumption for the **local analytic domain** and for **exact
continuous shape continuation with a common independent rotor**.
The native finite-sample transfer still needs a successful algebraic
or physical norming certificate on the actual record. A common safe
path, by itself, transports an analytic germ; it does not manufacture
that germ from 200 isolated values.

## 16. Conditioning control: the unconstrained coefficient route is fragile

The fixed rational control in
[`conditioning.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/last_prism_implicit_2026_09_22/conditioning.json)
tests the one-prism curve with
\(A=1/5,\sigma=3/13,\kappa=20/13,d=100,Q=2\). It has substantial
positive optical margins. The polynomial matrix uses scaled Chebyshev
columns \(T_i(2u^2-1)T_j((X-c)/r)\), each normalized to Euclidean norm
one, so the reported problem persists after elementary basis scaling.

With 33 positive uniform tilt values, the smallest nonzero singular
value is approximately \(7.32\times10^{-34}\). Adding both signs at
all 33 magnitudes gives 66 response values and improves this only to
approximately \(7.59\times10^{-27}\). In the latter case the measured
linearized infinity-norm gain from normalized response errors to
the normalized common coefficient vector is approximately
\(8.63\times10^{25}\). The original 80-digit calculation and a
110-digit cross-check agree in all 24 reported significant digits.

These are numerical conditioning diagnostics for one benign synthetic
curve. They are not interval-certified singular-value bounds, finite
perturbation theorems at large errors, or a lower bound on error for
the physical parameter family. They nevertheless invalidate any
suggestion that exact 33-point uniqueness alone supplies a simple
stable numerical readout of all 25 free coefficients at the native
allowance. This problem already occurs with direct idealized access
to the frozen slice, before incurring the additional errors from the
original time samples.

The positive theorems in sections 6--8 remain correct: a verified
contraction would certify a coefficient box. The diagnostic indicates
that treating all coefficients as independent can demand an unusably
small error for such a contraction. A successful physical readout may
need to impose the much lower-dimensional coefficient identities while
processing the response values, or certify only particular physical
invariants. That additional stability theorem is not supplied here.

The same control also measures the physical five-parameter response
Jacobian, with explicit coordinate scales, RMS row normalization and
output-half-range normalization. For 66 signed values its smallest
singular value is approximately \(1.20\times10^{-4}\) and its condition
number approximately \(8.27\times10^4\), many orders less severe than
the unconstrained coefficient matrix. This is local differential
evidence under the stated scaling, not a global parameter guarantee or
a statistical uncertainty calculation. It supports preserving the
physical coefficient identities rather than interpreting the free
polynomial's ill-conditioning as an impossibility for the optical
family.
