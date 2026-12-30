# Exact contact when waiting is unbounded

December 22, 2026. Research note for the coupled three-prism model.

There is a countable family of **finite, semialgebraic tests** for exact
realizability, including closed tolerance bands. A successful test suffices
unconditionally. Completeness of the family uses the complex Schanuel
statement specified below. This is a reduction to integer search. It does
**not** give a stopping rule for every negative instance. Section 6 gives a
finite decision in the special case of a finite set of relative phase
tuples.

The distinction from the [strict-band result](../clock_invariance_2026_12_13/free_times.md)
matters. Approximating a prescribed phase to arbitrary accuracy need never
hit it exactly. Here a tangent-space test permits an exact correction of
an approximate hit, including hits on sets with empty interior.

## 1. The timing contract and the two sets

There are \(m\ge1\) ordered readings, with arbitrary real times
\(0\le t_1<\cdots<t_m\). There is no upper bound on the waiting time.
The motors have constant signed speeds, with an allowed box containing a
neighborhood of zero. Test the strict optical guards at the exposures only.
Use algebraically encoded screen data, tolerances and hardware constraints
in the circle, slope and length coordinates of the
[sampled graph](../theory/global_inverse_completeness.md). This includes
the October and December angular priors, each with its own optical constraints.

Write \(e(x)=\exp(i x)\) componentwise, with \(x\) in radians, and
\(\mathbb T=S^1\). Append a row for the initial phase, so \(N=3(m+1)\).

* \(K\subset\mathbb R^N\) consists of \(x=(x_0,\ldots,x_m)\) with
  \(x_i=x_0+t_i v\), \(v\in\mathbb R^3\), and the stated order on the
  times. Here the speed is temporarily unrestricted. This is a
  semialgebraic cone under **positive** dilations. The zero-speed stratum
  is allowed.
* \(W\subset\mathbb T^N\) consists of initial phases in the allowed prior
  and instantaneous rotations at each reading, for which **one common
  choice** of the twelve static settings passes the optical equations,
  propagation guards and all the coordinate bands. It is semialgebraic by
  projection. Initial phases are constrained even if the first reading
  occurs later. For \(t_1=0\) prescribed, impose that equality in \(K\).

The question is exactly
\[
                        \exists x\in K,\qquad e(x)\in W.                 \tag{1}
\]
Given a realization, multiply all times by the same sufficiently large
positive constant and divide \(v\) by it to enforce the speed box. An
arbitrary initial lift is legitimate because the phase prior lives in
\(W\). This argument would fail for a fixed duration or a nonzero lower
bound on every motor speed.

## 2. One finite test

Choose \(U\in {\rm GL}_N(\mathbb Z)\) and \(0\le k\le N\).
Use \(U\) additively on radians and multiplicatively
on the torus, writing \((z^U)_a=\prod_j z_j^{U_{aj}}\). Define
\[
  A=\{u\in\mathbb R^k:(0,u)\in UK\},\qquad
  B=\{w\in\mathbb T^k:(1,w)\in W^U\}.                            \tag{2}
\]
Here \(0\) and \(1\) are the additive and multiplicative identity blocks
of length \(N-k\). This branch selects a connected subtorus and its
linear tangent space at the identity. **There is no winding vector in
the test.** We will use arbitrary positive real dilations of the cone,
which makes homogeneous rational relations sufficient.

Decompose \(A,B\) into finitely many connected smooth real analytic
semialgebraic pieces over the real algebraic numbers. Use pieces locally
open in a nonsingular real algebraic locus, refining at singular loci and
sign boundaries. Such decompositions can be made by separating sign
conditions, taking smooth loci of the algebraic pieces, descending in
dimension on the remaining loci, and taking connected components. For
\(B\) the ambient equations are written in real and imaginary parts,
including the circle equations. This convention ensures that the defining
polynomial differentials cut out the tangent spaces at every point of
each piece.

Accept the branch if for some pair of pieces \(A_0,B_0\) both conditions
hold.

1. No rational linear hyperplane contains \(A_0\). Explicitly there is no
   \(b\in\mathbb Q^k\setminus\{0\}\) with
   \(b\cdot u=0\) throughout \(A_0\).
2. For some \(u\in A_0,\ w\in B_0\), the following real spans fill the
   free coordinates.
   \[
        T_u A_0+\mathcal T_w B_0=\mathbb R^k,\qquad
        \mathcal T_w B_0=\{(\dot w_j/(i w_j))_j:\dot w\in T_w B_0\}.
                                                                        \tag{3}
   \]
   The test does **not** require \(w=e(u)\).

When \(k=0\) both conditions reduce to nonemptiness of the two pieces.

**Effectivity of the first condition.** Find the linear span of \(A_0\)
by repeatedly asking by real quantifier elimination for a real algebraic
sample point outside the linear span obtained so far, starting with zero span.
There are at most \(k\) samples. Put their coordinates in a common
number field. Expanding the equations on \(b\) in a rational basis
of this field gives a finite rational linear test. The second condition
is a semialgebraic rank test. All these steps terminate for each fixed
branch.

There is an important reason to test the whole analytic piece in the
first condition. On a connected real analytic manifold, the zero set of
a nonidentically zero analytic function is nowhere dense. Consequently,
if condition 1 holds, the points with \(u_1,\ldots,u_k\) rationally
independent are dense in \(A_0\), by Baire's theorem. Condition 2 is open
on \(A_0\times B_0\). Both can thus be realized at the same \(u\). This
argument also covers a singleton whose coordinates satisfy the required
independence.

## 3. A successful test implies an exact hit

Take \(u,w\) as just obtained. Every tail of the ray
\(\lambda\mapsto e(\lambda u)\) is dense in \(\mathbb T^k\). In fact the
average of each nonconstant character along the ray tends to zero by
direct integration since \(b\cdot u\ne0\) for nonzero integral \(b\).
Trigonometric approximation then gives the Haar average of every continuous
function, hence visits to every open set at arbitrarily large times.
Choose positive reals \(\lambda\to\infty\) with \(e(\lambda u)\to w\).

Choose smooth local coordinates \(a(p)\) on \(A_0\) at \(u=a(0)\) and a
local lift \(b(q)\) in radians of \(B_0\) at \(w=e(b(0))\). Choose
\(n_\lambda\in\mathbb Z^k\) with
\(\delta_\lambda=\lambda u-b(0)-2\pi n_\lambda\to0\). Solve the following
equation for small \(p,q\).
\[
 \delta_\lambda+
 \frac{a(s p)-a(0)}{s}-(b(q)-b(0))=0,\qquad s=\lambda^{-1}.
\]
The quotient extends smoothly at \(s=0\) with value \(Da(0)p\), by the
integral of the derivative along the segment. At zero parameters the
derivative in \(p,q\) is onto by (3). Fix all but a nonsingular minor
and apply the implicit function theorem with parameters \(\delta,s\).
For all sufficiently large members of the sequence there are solutions
tending to zero. They give
\[
   \lambda(0,a(p/\lambda))\in UK,\qquad
   e(\lambda(0,a(p/\lambda)))=(1,e(b(q)))\in W^U.
\]
The first inclusion is exactly where positive homogeneity enters.
Inverting \(U\) proves (1).

If a numerical witness with rigorous enclosures is desired, one can search
in parallel over positive rational dilations, local charts
and rational boxes for a regular square system after fixing the other
local coordinates to nearby rationals. Work with the equation
\(e(\lambda a(p'))=w(q)\) in local circle charts, so local logarithms are
unnecessary. The solutions just constructed retain a nonsingular minor.
The implicit function theorem permits perturbation of each successful
real dilation to a nearby rational one. Regular chart neighborhoods and
a sufficiently small interval
inverse-function test will certify a root. This certifies existence at
contact without rounding the solution out of a closed band. Projected
static settings can also be represented by semialgebraic selection after
refining the pieces to charts of the selection. No bound on the required
dilation or precision is asserted.

## 4. Why some test must succeed, assuming complex Schanuel

The external number-theoretic input used **only for completeness** is
the following statement (SC). For rationally linearly independent complex
numbers \(Y_1,\ldots,Y_h\),
\[
    {\rm trdeg}_{\mathbb Q}\,\mathbb Q(Y_1,\ldots,Y_h,
                            \exp Y_1,\ldots,\exp Y_h)\ \ge h.
\]
See the [December 11, 2026 preprint](https://github.com/openai/math/tree/main/preprints/Schanuels-conjecture-December-11-2026)
reporting a proof. The dependency is explicit here. The following
argument also uses the separate differential-field theorem of
[Ax (1971)](https://doi.org/10.2307/1970774), in the form of
[Pila, Theorem 3.5](https://people.maths.ox.ac.uk/pila/ODG.pdf#page=7).

Suppose (1) holds. The subgroup
\[
 L=\{a\in\mathbb Z^N:a\cdot x=0\}
\]
is saturated. Extend a basis of \(L\) to a unimodular row basis \(U\).
Then \(Ux=(0,u)\) with \(u_1,\ldots,u_k\)
rationally independent. The torus slice with first coordinates \(1\)
is the closure of the ray of transformed phases. A single point on that
ray may have additional torsion relations. Let
\(w=e(u)\) and take the pieces containing \(u,w\). Condition 1 holds.
We prove condition 2 at these same points.

**Differential lemma.** Set \(X_j=i u_j\), and
\[
 F=\overline{\mathbb Q}(X_1,\ldots,X_k,w_1,\ldots,w_k)\subset\mathbb C,
 \qquad d={\rm trdeg}_{\overline{\mathbb Q}} F.
\]
In the space of field differentials \(\Omega_{F/\overline{\mathbb Q}}\),
the \(k\) forms
\[
                 dX_j-dw_j/w_j \quad(1\le j\le k)             \tag{4}
\]
are independent over \(F\). These are algebraic differentials. An
arbitrary field derivation need not differentiate the complex exponential
as an analytic function.

For a proof let the rank be \(s<k\). By (SC) on \(X_1,\ldots,X_k\)
we have \(d\ge k\). The annihilator of (4) is an \(F\)-space of
derivations of dimension \(\ell=d-s>0\). A derivation in it is determined
by its values on \(X\), because \(Dw_j=w_j DX_j\).
Choose a basis of derivations normalized to have the identity matrix on
\(\ell\) selected \(X\) coordinates. They commute. Indeed their brackets
still annihilate (4), by the product rule, and vanish on the selected
coordinates. Let \(E\) be their common field of constants and \(n\) the
rational rank of the \(X_j\) modulo \(E\).

Choose \(n\) of the \(X_j\) independent modulo \(E\). Their matrix of
derivatives still has rank \(\ell\) because every other column is a
rational combination of these. Ax's differential theorem applied to
the chosen \(X_j,w_j\) gives
\[
                         {\rm trdeg}_E F\ge n+\ell .
\]
On the other hand choose \(k-n\) independent integral rows \(a\) with
\(a\cdot X\in E\). Then the corresponding monomials \(w^a\) belong to
\(E\), since their logarithmic derivatives vanish.
These \(a\cdot X\) are rationally independent,
and their exponentials are \(w^a\). Thus (SC) gives
\({\rm trdeg}_{\overline{\mathbb Q}} E\ge k-n\). Adding yields
\(d\ge k+\ell\), contradicting \(\ell=d-s\). This proves the lemma.

**Passage to real tangents.** By duality in (4), as \(D\) varies over
field derivations, the vectors
\((i D u_j-Dw_j/w_j)_j\) span \(F^k\). Differentiating the local
algebraic equations for \(A_0\) gives \(Du\in (T_u A_0)_{\mathbb C}\).
Likewise the real and imaginary coordinates of \(w_j\) are
\((w_j+w_j^{-1})/2\) and \((w_j-w_j^{-1})/(2i)\), so both lie in \(F\).
Differentiating their local equations gives
\((Dw_j/(i w_j))_j\in(\mathcal T_w B_0)_{\mathbb C}\).
Multiplication by the nonzero complex scalar \(i\) does not change
the complexified spans. Their sum is therefore \(\mathbb C^k\), and
the original real sum is \(\mathbb R^k\). This is (3).

Combining Sections 2–4 gives an equivalence under (SC). In particular
the criterion does not assume that every actual hit is transverse in
the original ambient torus. Rational relations of the actual lift are
removed **before** testing transversality.

## 5. A computable boundary certificate without the number theory

The branch \(U=I,\ k=N\) has no rational restrictions. For a common
static scanner suppose that all but at most two of the target phase sets
contain smooth two-dimensional patches of the three-torus. The exceptional
sets need only contain a single admissible point each. Assume that the
initial phases have an open allowed sector and the first time is free.
Then a single constant-speed scanner can hit every closed target in order.

Indeed choose a nonzero velocity \(v\) transverse to the finitely many
chosen patch tangents, and \(0<t_1<\cdots<t_m\). A local parametrization
of \(K\) by initial lift, velocity and times supplies variations
\[
             (a,\ (a+t_i b+c_i v)_{i=1}^m).
\]
One may interpolate any two exceptional three-vectors by \(a+t_i b\).
For each other row the direction \(c_i v\) together with the patch
tangent spans all three components. The initial phase patch supplies all
initial variations. No nontrivial rational linear equation holds on an open
parameter patch of \(K\). To see this vary each \(t_i\) independently and
then vary \(v,x_0\). The density and dilation proof in Section 3 applies
directly to these parameter charts, even if they have redundant
coordinates. This consequence uses no (SC). It covers exact boundary
sets with empty interior. It imposes no restriction on how long the
motors may have to run.

## 6. Finite relative phase sets with unrestricted initial phases

The [finite relative phase theorem](finite_phase.md) completes the
arithmetic under (SC) when the allowable phase differences from the first
reading form a finite set after projecting out static hardware. After
subtracting the first row of a physical lift, the matrix of elapsed
angles has rank at most one. When its exponentials are algebraic, (SC)
forces either commensurate speeds or commensurate elapsed times. The
linked note tests both possibilities by integer linear algebra. It uses
turns and transposes the matrix convention of the present note.

## 7. Remaining obstruction

In general the relative phases need not form a finite set. The tests in
Section 2 range over rational linear subspaces, encoded by unimodular
integer matrices of unbounded height. Real dilation removes the winding
offsets. It does not bound the complexity of the rational relations that
may be needed. No bound or terminating negative search over these
subspaces has been proved here. Empty \(W\)
always certifies impossibility, and the earlier strict-band test still
settles a positive margin without this search. The outstanding question
is exact attainment on the remaining contact sets.
