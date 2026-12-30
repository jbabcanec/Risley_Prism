# From a finite passive record to a functional identity

December 13, 2026

## Statement

Use the exact coupled vector-Snell model of [the report, §§1–2](../REPORT.md).
Write the physical output at a single exposure as \(f_h(\gamma)\in\mathbb R^2\).
The twelve parameters \(h\) comprise the three wedge angles, three indices,
two launch coordinates, two source positions, gap and screen distance.
In radians let \(\phi\) be the three starting phases and
\(\omega=2\pi N/20\) the three phase advances per row. Put

\[
 F(h,\phi,\omega)_k=f_h(\phi+k\omega),\qquad
 k=0,\ldots,M-1,\qquad M\ge 17 .
\]

Physical transmission and forward traversal are required at the sampled
orientations. We use the October signed-angle prior of the report or the
[December prior](../proof_search_2026_12_03/TARGET.md) with positive wedge
magnitudes in its interior and phases on the full circle. Each has a
one-to-one representation of nonzero wedge vectors, with phases understood
modulo a turn. Indices equal to one, flat wedges and prior endpoints can be
kept in the allowed set. The generic argument takes place in its interior.

**Theorem.** Write \(J=DF\) and let \(D\) multiply both output coordinates
of sample \(k\) by \(k\). On an open dense semialgebraic set in the physical
interior, in the algebraic angle charts described below,

\[
 \operatorname{rank}J=18,\qquad \operatorname{rank}[J,DJ]=33. \tag{1}
\]

If distinct physical explanations occur on a full-dimensional set of
exact records, there is a local analytic change of parameters preserving
the record on an open product neighborhood. In these variables it has the form

\[
 T(h,\phi,\omega)=
   (G(h),\, C\phi+\delta(h),\, C\omega+\sigma(h)),
 \qquad C\in {\rm GL}_3(\mathbb Q) \text{ constant}.              \tag{2}
\]

Here \(G\) is a local diffeomorphism. For each fixed \(h\) in this neighborhood,
at each \(k\), there is an identity of real analytic germs on an open
three-dimensional phase patch

\[
 f_h(\gamma)=
 f_{G(h)}(C\gamma+\delta(h)+k\sigma(h)).                        \tag{3}
\]

It is enough to exclude nontrivial identities of this form for generic
\(h\) and \(G(h)\) to rule out a full-dimensional physical ambiguity.
This passage uses variation along an entire hypothetical family of aliases.
An individual equality of sampled records has no asserted extension to
unobserved orientations. No infinite time series or full-turn physical
transmission hypothesis is used.

## 1. Why the extra rank follows from a small-wedge limit

Use \(q\) for the incoming transverse direction cosine, \(b\) for the
offset and \(s_j=\sin(a_j)(\cos\gamma_j,\sin\gamma_j)\). Write
\(r_j=n_j-1\), \(L_j=d+(3-j)g+\sum_{i>j}3/n_i\),
\(K_j=r_j L_j\) and \(B_0=6+2g+d+\sum_i3/n_i\).
The following expansion at \(s=0,q=0\) keeps \(b\) fixed. Total degree
counts only \(q\) and \(s\).

\[
 \begin{aligned}
 f_h(\gamma)
 &= b+B_0 q+\sum_j K_j s_j\\
 &\quad-\sum_j r_j
 \left(\frac{q+\sum_{i<j}r_i s_i}{n_j}+s_j\right)
 (s_j\cdot b)+O_3 .
 \end{aligned}                                                   \tag{4}
\]

Here and below \(O_3\) means an analytic remainder of degree at least three.
For clarity, take \(X\) to be the incoming transverse momentum at a
prism, \(H=\sqrt{n^2-|X|^2}\), \(u=s/\sqrt{1-|s|^2}\), and \(p\) the
entrance position. Tangential Snell gives
\(Y=X+(H-Z)u=X+(n-1)s+O_3\), where \(Z=\sqrt{1-|Y|^2}\) on the near-axis
forward branch. The internal and outgoing slopes are \(v=X/H=X/n+O_3\)
and \(w=Y/Z=Y+O_3\). The actual surface intersection gives

\[
 p_{\rm next}=p+3v+\ell w+
 (v-w)\frac{u\cdot (p+3v)}{1-u\cdot v},\qquad \ell=g,g,d .
\]

In the last term the linear part of \(v-w\) is
\(-(n-1)(X/n+s)\) and the linear part of the scalar multiplier is
\(s\cdot b\). Iterating from \(p=b+6q/\sqrt{1-|q|^2}\) proves (4).
This rederives the terms needed from
[vector_inverse.md, §§4–7](../theory/vector_inverse.md) directly for
the coupled model, including the effect of the tilted exit position.

Work at \(q=0\) and at nonzero normalized amplitude vectors \(A_j\), with

\[
 s_j(k)=\frac{\varepsilon}{K_j} A_j(k),\qquad
 A_j(k)=R(k\omega_j)A_j ,
\]

where \(R\) is planar rotation and \(A_j=A_j(0)\).
For fixed \(\varepsilon>0\) this is an invertible local reparameterization
of nonzero wedges and starting phases. Define the six scalars

\[
 c_{jj}=\frac{1}{r_j L_j^2},\qquad
 c_{ij}=\frac{1}{L_i n_j L_j}\quad(i<j).
\]

At fixed \(A\), the quadratic term in (4) is
\(-\varepsilon^2\sum_{i\le j}c_{ij} A_i(k)(A_j(k)\cdot b)\).
For the fifteen columns other than advances, take the following
basis of variations. Each line gives the limiting column after the
indicated scaling. In the first three lines use the two standard unit
vectors \(e\), and let \(\xi=(n_1,n_2,n_3,g,d)\).

| Variation | Scale | Limiting output at row \(k\) |
|---|---|---|
| \(\Delta b=e\) | \(1\) | \(e\) |
| \(\Delta q=e,\ \Delta b=-B_0e\) | \(\varepsilon^{-1}\) | \(-e\sum_j(A_j(k)\cdot b)/(n_j L_j)\) |
| \(\Delta A_j=e\) | \(\varepsilon^{-1}\) | \(R(k\omega_j)e\) |
| \(\Delta\xi_\ell=1\) at fixed \(A,b,q\) | \(\varepsilon^{-2}\) | \(-\sum_{i\le j}\partial_{\xi_\ell}c_{ij}\ A_i(k)(A_j(k)\cdot b)\) |

The compensated beam variation cancels the constant drift. The effect
of its change in \(b\) on the quadratic term vanishes after scaling.
Differentiation in \(q\) can lower degree by one. Differentiation at fixed
\(A\) in \(\xi\) keeps the order of the remainder, since each derivative
of \(s_j\) in these variables is \(O(\varepsilon)\). Thus (4) suffices
for all limits.

Let \(U_\varepsilon\) be the matrix of these fifteen scaled columns,
\(U\) its limit, and \(P_\varepsilon\) the three phase columns divided
by \(\varepsilon\). These last columns are included in the span of
\(U_\varepsilon\) by taking \(\Delta A_j=R(\pi/2)A_j\).
Their limit \(P\) consists of the columns \(R(k\omega_j)R(\pi/2)A_j\).
The exact chain rule in the original coordinates reads

\[
 J\partial_{\omega_j}=D J\partial_{\phi_j}.                     \tag{5}
\]

Consequently \([J,DJ]\) always has rank at most 33. In the above chart
its column span equals that of

\[
 [\,U_\varepsilon,\ D U_\varepsilon,\ D^2 P_\varepsilon\,].
                                                                    \tag{6}
\]

Full column rank of the limit \([U,DU,D^2P]\) proves rank 33 for all
sufficiently small positive \(\varepsilon\) by continuity. It also forces
rank 18 of \(J\), since \(U_\varepsilon\) and \(DP_\varepsilon\) are
independent. All optical guards hold at zero wedge, and persist for small
wedges on a finite schedule. These limits serve only to show a minor
is not identically zero.

## 2. A 17-sample certificate

Take \(b=(1,0)\), all \(A_j=(1,0)\), and

\[
 (n_1,n_2,n_3)=(4/3,7/5,3/2),\quad g=6,\quad d=100,\quad
 (\tan(\omega_j/2))_{j=1}^3=(1/20,1/10,1/4)
\]

where the final tuple is ordered by \(j\). These settings lie in both
priors for small positive wedges. The half-angle formula makes every
entry of the limiting matrix rational. Order \(U\) as the two offsets,
two compensated beam directions, three amplitude \(x\) directions, three
amplitude \(y\) directions, then the five \(\xi\) directions in the order
above. In \([U,DU,D^2P]\), use the first 33 coordinate rows
\(x_0,y_0,x_1,y_1,\ldots,x_{15},y_{15},x_{16}\).
Its determinant is

\[
             78\pmod {1009}.                                    \tag{7}
\]

[check_rank_bridge.py](check_rank_bridge.py) constructs these rational
coefficients and performs modular elimination. Every denominator is
invertible modulo the prime. Run from the repository root with

~~~sh
python -B research/full18/passive_uniqueness_2026_12_13/check_rank_bridge.py
~~~

A nonzero residue proves nonvanishing over \(\mathbb Q\). No measured or
synthetic record enters the computation. Seventeen is the minimum sample
count for rank 33 because each exposure has two coordinates. This does
not prove an optimal sample count for identifiability.

## 3. An independent argument with 35 samples

One can avoid the modular calculation if at least 35 consecutive time
rows are available. Keep \(b,A,\xi\) as in §2 and choose
\(N=(1,5,25)/20\) Hz. The 25 nodes \(z_m=\exp(i m\cdot\omega)\) for
\(\|m\|_1\le2\) are distinct. Indeed an exponent difference has absolute
value at most \(100\) in units of \(2\pi/400\). A zero difference gives
\(v_1+5v_2+25v_3=0\) with \(|v_j|\le4\), forcing \(v_1=v_2=v_3=0\) by
reduction modulo 5 twice.

Identify a two-vector with \(x+iy\) and use real coefficients for
linear dependence of columns. The sequences in \(U\) involve just
sixteen labels

\[
 0,\quad \pm e_j,\quad 2e_j,\quad
 e_i+e_j,\ e_i-e_j\quad(i<j)
\]

where \(e_j\) now denotes a frequency label. A real linear combination
of columns of \(U\) with zero coefficients at these modes must vanish
trivially. In fact the negative fundamentals occur only for the two
beam directions. Their coefficients at \(-e_j\) are the real-linear
map \(e\mapsto-e/(2n_j L_j)\), so the beam change vanishes. The
positive fundamentals then give zero for all six amplitude changes.
At \(2e_j\) and \(e_i+e_j\), the remaining coefficient variations are
\(-\Delta c_{jj}/2\) and \(-\Delta c_{ij}/2\). The map from \(\xi\) to
these six \(c\)'s has a smooth left inverse near the selected settings.
Indeed, put

\[
 R_{ij}=\frac{c_{ij}^2}{c_{ii}c_{jj}}=\frac{r_i r_j}{n_j^2},
 \quad \rho=R_{13}/R_{23}=r_1/r_2,\quad
 u=\sqrt{R_{12}/\rho}=r_2/(1+r_2).
\]

This determines \(r_2,r_1\), then \(R_{23}/r_2=r_3/(1+r_3)^2\)
determines \(r_3\) with nonzero derivative for \(0<r_3<1\). Next
\(L_j=1/\sqrt{r_j c_{jj}}\), \(d=L_3\), and \(g=L_2-d-3/n_3\).
Thus the five hardware changes vanish. The constant term finally kills
both offsets.

Include \(k\) times each of these sixteen nodes, and \(k^2\) times
the three positive fundamentals. This gives 35 scalar complex columns
of the form \(k^\ell z_m^k\). They are independent for \(k=0,\ldots,34\)
by the confluent Vandermonde argument. A left null vector would be the
coefficients of a polynomial of degree at most 34 vanishing at the nodes
with the indicated multiplicities, since \(z\,d/dz\) multiplies a
monomial by its degree and all nodes are nonzero. This forces that
polynomial to vanish. Separating the three powers of \(k\) in any real
dependence of \([U,DU,D^2P]\) now gives the result by independence of
\(U\) and of the three phase columns.

## 3a. Arbitrary rational schedules with 35 distinct times

The same theorem holds for **any fixed set of at least 35 distinct
integer ticks**, with \(D\) multiplying by the actual tick \(k\)
and (3) imposed only at those ticks. To see this, use the sixteen
frequency labels from §3 and let
\(\lambda_m=i(m_1+5m_2+25m_3)\), which are distinct. Take
\(\omega=s(1,5,25)\) with sufficiently small positive \(s\).
For any 35 distinct ticks \(k_i\), form the matrix of
\(k_i^r\exp(s\lambda_m k_i)\) with multiplicities as in §3,
so \(r=0,1\) at every label and also \(r=2\) at the three positive
fundamentals. Multiply each column by \(s^r\). The resulting entry is

\[
 \left.\partial_z^r e^{s z k_i}\right|_{z=\lambda_m}
 =\sum_{p\ge0} s^p\frac{k_i^p}{p!}
        \left.\partial_z^r z^p\right|_{z=\lambda_m}.
\]

In the determinant expansion repeated values of \(p\) give dependent
columns. The coefficient of the lowest possible power
\(s^{0+1+\cdots+34}\) is therefore the product

\[
 \det[k_i^p/p!]_{i,\,0\le p\le34}
 \ \det[\partial_z^r z^p|_{z=\lambda_m}]_{0\le p\le34,\,(m,r)} .
\]

The first determinant is an ordinary Vandermonde divided by factorials.
The second is nonzero by polynomial interpolation with prescribed
multiplicities, as in §3. This proves independence at sufficiently small
positive \(s\), which stays within the speed bounds for any fixed clock
step. Now choose the wedge scale small at this fixed \(s\). The rest of
the rank proof and §§4–6 apply unchanged since the tick powers are
integral and (5) uses the actual tick value.

Every finite rational schedule can be written \(t_i=\Delta k_i\)
for a positive rational \(\Delta\) and integer ticks. Use
\(\omega=2\pi\Delta N\) and, if needed, finitely many charts for the
allowed advance interval. The conclusion concerns the sampled angular
variables. Recovering them at each tick can only distinguish physical
speeds up to the clock aliases permitted by the prior. In fact for
\(b_*=\gcd_i|k_i-k_1|\), equality of sampled nonzero rotating vectors
forces \(\Delta b_*(N'_j-N_j)\in\mathbb Z\) by taking ratios to the first
sample and applying Bézout's identity. The initial orientation must also
match after compensation at the first tick. The original \(20\) Hz
consecutive grid with the given speed ranges has no such ambiguity.

## 4. Generic rank and a hypothetical family of aliases

Angles can be written in tangent half-angle charts, using several
arcs for unrestricted phases. Rotations are rational in these charts.
One may take the wedge slope amplitude as a chart coordinate. At
integer samples the optical graph is semialgebraic by the signed
square roots and rational expressions in [the report](../REPORT.md).
On a strict physical interior it is real analytic, as are its derivatives.
Rank is unchanged by invertible column transformations from changing
coordinates. The strict signed-wedge interior is connected by the
[reverse-order contraction](../theory/physical_domain_contraction.md),
whose proof works for any finite number of these samples. In brief,
shrinking a prism's slope vector \(u\) toward zero preserves strict
transmission by concavity of

\[
 H-u\cdot X-\sqrt{n^2-1}\sqrt{1+|u|^2}.
\]

The internal and external traversal tests after clearing the positive
denominator \(H-u\cdot X\) are affine in \(u\). Flatten the last
prism first, then the preceding ones. Every already flat downstream
prism transmits and traverses. The remaining flat parameter domain
is connected. For the positive-wedge prior one may enlarge to the
signed-wedge interior with the same other open bounds, then restrict
the generic result to the positive-wedge open subset. The same
reasoning uses circle charts for unrestricted phases and \(n_j>1\)
in the interior.

By (6)–(7), a rank-33 minor and a rank-18 minor are nonzero somewhere.
Real analyticity and connectedness give generic ranks (1), with the
deficient set of dimension at most 17 by semialgebraicity. The same
dimension bound applies to the images of that set and the prior faces.
For the original compact weak extension the
[boundary argument](../theory/global_boundary_continuation.md) also
removes the weak boundary image. For the strict statement only the
actual prior faces and singular ranks need be removed.

On the remaining open set consider pairs of distinct points giving
the same record. On each smooth semialgebraic stratum of such pairs,
a tangent vector \((v,v')\) obeys \(Jv=J'v'\). Either parameter
projection has injective differential because both Jacobians have
rank 18. Hence every stratum has dimension at most 18. If the collision
image has dimension 18 then some stratum has dimension 18 and projects
locally diffeomorphically to both parameter spaces. This gives \(T\)
on an open neighborhood with \(F=F\circ T\). It is analytic and
semialgebraic in the algebraic charts. For instance, invert eighteen
independent output coordinates at the second point on a small chart
and compose with those same outputs at the first. This construction
also gives a local inverse. These are the dimension and stratification
arguments of [the physical domain note, §§4–5](../theory/physical_domain_contraction.md).

## 5. The clock identifies the tangent phase directions

At any regular point put \(W=\operatorname{im}J\). The rank of
\(W\to\mathbb R^{2M}/W,\ w\mapsto Dw\bmod W\) is \(33-18=15\)
by (1). Its kernel thus has dimension three. By (5) this kernel is
exactly the span of the three phase columns. The operation is defined
by the tangent space of the record image and the known row numbers.
It never requires division by \(k\).

On an open family \(F=F\circ T\), differentiating gives \(J=J' DT\),
so the two tangent images coincide. It follows by injectivity of \(J'\)
that

\[
 DT\,\partial_{\phi_i}
   =\sum_j C_{ji}\partial_{\phi'_j},
 \qquad
 DT\,\partial_{\omega_i}
   =\sum_j C_{ji}\partial_{\omega'_j}.                          \tag{8}
\]

For the second identity apply \(D\) to the image of the first and
use (5) on both sides. The matrix \(C\) is invertible. In an open
product chart, \(h'\) is independent of both phase and speed. The
phase block is independent of speed and the speed block independent
of phase. Since their respective derivatives are the *same* matrix
\(C\), it depends only on \(h\). Integration gives (2) with \(C=C(h)\)
and \(DG\) invertible by block triangularity.

For rationality, hold \(h\) and all but one angular coordinate fixed.
Put \(t=\exp(i\phi_i)\). In algebraic angle charts the analytic function
\(\exp(i\phi'_j)\) is algebraic over \(\mathbb C(t)\). Indeed its real
and imaginary parts are semialgebraic functions of a real half-angle
coordinate on an interval. Their graphs have dimension one and hence
satisfy nonzero polynomial equations. That coordinate is rational in
\(t\). By the affine form already proved, locally
\(\exp(i\phi'_j)=a\,t^{C_{ji}}\) with \(a\ne0\). Substitution into a
polynomial equation gives a linear relation among powers
\(t^{m+\ell C_{ji}}\). Distinct exponents are independent on a germ,
by the Vandermonde matrix of derivatives in \(\log t\). Two different
pairs \((m,\ell)\) must yield the same exponent. Thus \(C_{ji}\)
is rational. Continuity on a connected neighborhood now makes \(C\)
constant.

At each \(k\), hold speed fixed and vary the three phases freely in
the product neighborhood. Substituting (2) proves (3). For the use of
algebraic functions, choose \(d_0>0\) with \(d_0 C\) integral and put
\(\exp(i\gamma_i)=z_i^{d_0}\) locally. The three transformed rotor
variables are constants of modulus one times the monomials
\(\prod_i z_i^{d_0 C_{ji}}\). Each equality is between algebraic
germs, so a complex function-field argument may be applied separately
at each sample. The phase patches at different samples need not overlap.

## 6. Complex graph version

There is also a purely algebraic use of (1)–(3). Let \(\Gamma\)
be the irreducible complex Zariski closure of the graph of the
physical analytic branch in an algebraic parameter chart. Denote the
projection to the record by \(\pi\), with image closure \(Y\).
One can use speed and phase variables \(v_j=\exp(i\omega_j)\),
\(w_j=\exp(i\phi_j)\) and real-model core coordinates complexified,
such as wedge slopes, transverse direction cosines, indices and
geometry. Products and squared lengths in the optical equations are
bilinear on complexification. Irreducibility follows from the analytic
identity principle on the connected real parameter domain. The
closure has dimension 18 since every sample is algebraic over the
parameters and the parameters vary on an open set of real dimension 18.
One can restrict to a connected chart for this argument and recover
the same closure by continuation. Additional algebraic variables
must be taken on the component selected by the physical branch.
If using a finite algebraic cover of the parameters or passing to
a finite quotient, work on a dense open where the local charts lift
biholomorphically.

On \(\Gamma\), the parameter projection is dominant and generically
finite, hence locally invertible on a dense smooth open by separability
in characteristic zero. With parameters as local coordinates, the
entries of the derivatives are rational functions on \(\Gamma\),
by implicit differentiation. In (5) use the vector fields
\(i w_j\partial_{w_j}\), \(i v_j\partial_{v_j}\).
The derivative identities and the nonzero minors transfer from the
Zariski dense physical graph. Consequently (1) and (5) hold on a
dense open of \(\Gamma\). In particular \(Y\) has dimension 18 and
\(\pi\) is generically finite. After shrinking its image to a smooth
dense open it is locally a finite covering there.

Any component of \(\Gamma\times_Y\Gamma\) dominant over \(Y\)
therefore gives a local holomorphic correspondence \(T\) between
parameter neighborhoods, with the chosen sample germs on each side.
One can take both points in the regular opens above. This \(T\)
is algebraic as a germ because the projections are generically finite.
The argument in §5 works over \(\mathbb C\) using local logarithms
of \(w,v\). To prove rationality there, the polynomial relation for
\(w'_j\) over the parameter field can first be cleared of denominators
and then restricted to a generic slice varying only \(w_i\).
A nonzero polynomial stays nonzero on such slices away from the
common zero set of its coefficients as polynomials in the other
coordinates. On that open set of slices the same Vandermonde argument
works even for complex exponents, so the holomorphic matrix \(C(h)\)
is constant rational there and on the connected germ by continuation.

Equations (2)–(3) thus hold in the complex version with possibly
different algebraic optical branches at the two points and at
different samples. Multipliers \(\exp(i\delta_j+ik\sigma_j)\) are
nonzero complex numbers in place of unit phases. This assertion
imposes no equality of root signs across samples. For any proposed
rationally recoverable quantity one must still prove equality on
every dominant component, including the algebraic conjugate branches.
The rank argument alone gives no such equality and no noise bound.
