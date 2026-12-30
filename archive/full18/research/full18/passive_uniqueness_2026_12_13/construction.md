# Constructing a rational inverse from one polynomial

This is an algebraic consequence of [Theorem 1](README.md). It is a finite symbolic procedure, with an enormous upper bound. The inverse polynomial has **not** been expanded. All times in this note are on the consecutive seventeen-position grid.

## 1. Compressing the remaining coordinates

Let \(X\) be the first nine paired positions in chronological order, and \(V\) the sixteen real coordinates from positions ten through seventeen. Work over \(\mathbb C\) with the record variety \(Y\). By the [nine-position minor](extra_exposure.md), \(X\) consists of eighteen algebraically independent functions. Thus
\[
       K=\mathbb C(X)\subset L=\mathbb C(Y)=K(V)
\]
is a finite separable extension. Let \(f=(f_1,\ldots,f_b)\) collect the scalar entries of \(p_0,r_1,G_1,G_2,G_3,g,d\), the six initial face components, and the cosine and sine of each advance. Theorem 1 gives \(f_i\in L\).

For a generic linear combination \(z=c\cdot V\) we have \(L=K(z)\). Indeed any two distinct \(K\)-embeddings of \(L\) differ on some component of \(V\). Equality on \(z\) is a proper linear condition on \(c\), and there are finitely many pairs. Rational \(c\) suffice. One deterministic search uses \(c=(1,l,\ldots,l^{15})\) with \(l\) running over nonnegative integers. Each pair forbids at most fifteen values by the polynomial root bound. This is a symbolic selection independent of an observed workpiece.

## 2. A derivative formula for all the requested quantities

Introduce indeterminates \(T=(T_1,\ldots,T_b)\) and \(S\). Form the norm polynomial
\[
 \mathcal P(X,S,T)=
 \prod_{\sigma:L\hookrightarrow\overline K}
    \left(S-\sigma(z)-\sum_i T_i\sigma(f_i)\right)
             \quad \in K[S,T].
\]
All embeddings fix \(K\). The product is the monic minimal polynomial of \(z+T\cdot f\) over \(K(T)\), since its conjugates already differ at \(T=0\). Clear denominators and remove common factors in \(X\), giving a primitive irreducible polynomial \(P\). Multiplication by a nonzero function of \(X\) does not affect the formula below. Differentiate
\(P(X,z+T\cdot f,T)=0\) at \(T=0\). All denominators are the same:
\[
 \boxed{\displaystyle f_i=
       -\frac{P_{T_i}(X,z,0)}{P_S(X,z,0)} .}                    \tag{1}
\]
The denominator is generically nonzero by separation at \(T=0\). This derivative is taken in an artificial polynomial variable. The apparatus never measures a derivative. It supplies just the first nine pairs and the one linear combination from the remaining eight exposures. Formula (1) is a rational function of these nineteen scalars.

This construction also gives a useful identity at exceptional fibers. The undivided derivative relation
\[
         P_S(X,z,0)f_i+P_{T_i}(X,z,0)=0
\]
holds on the whole graph in the indicated variables. A nonzero evaluated denominator determines those quantities for every explanation, even if some explanations lie on prior faces. A zero denominator yields no conclusion. For proposed data outside the model, physical replay and consistency are still required.

## 3. Computing the polynomial without knowing the inverse

Use the following lifted graph. The free hardware coordinates before the unit-circle constraints are
\[
       p_0,q_0,G_{1:3},g,d,\ u_j(0),\ (\cos\omega_j,\sin\omega_j)_{j=1}^3 .
\]
There are 21 scalar coordinates, with three circle equations. Introduce \(H_1,r_1\) by \(H_1^2=G_1-q_0^2\), \(H_1r_1=q_0\). At each of \(m=17\) rows take the following equations.

- Generate the faces from the preceding row by the three rotation matrices, omitting this step in the first row.
- Use the two new glass equations \(H_j^2=G_j-q_{j-1}^2\) for \(j=2,3\). The first glass root is shared.
- At each prism use \(Q=q+(H-Z)u,\ Q^2+Z^2=1\) and
\[
 \alpha(H-u\cdot q)=3+u\cdot p,\qquad
 Z(y-p-\alpha q)=(3+\ell-\alpha H)Q .
\]
Here \(p,q\) enter the stage and \(y,Q\) leave it. The last \(y\) is the corresponding paired output. The scalar \(\alpha\) is internal axial travel divided by \(H\).

Take the component through the physical germ. The number of quadratic equations is
\(3+3+6(m-1)+2m+9m=17m\). The number of equations of degree at most three in the last display is \(9m\). Each introduced unknown is generically finite over the preceding data, since all ray divisions hold off proper algebraic subsets. Hence the component has dimension 18 and the expected codimension. The affine Bézout degree bound gives
\[
                    D_m=2^{17m}3^{9m}
\]
as an upper bound on its degree. Passing from each initial slope vector to a signed magnitude and a circle parameter is only a change of local coordinates at a nonzero generic face.

Take the product of the graph with free \(T\), adjoin \(S=z+T\cdot f\) by one quadratic equation and project linearly to \((X,S,T)\). The image closure is an irreducible hypersurface of dimension \(18+b\), since \(X,T\) are independent and \(S\) is algebraic over them. Its defining equation is exactly the primitive \(P\) of §2, up to scale. Cartesian product with affine space preserves degree, intersection with a quadric increases the bound by at most two, and this generically finite linear projection cannot increase degree. For the last assertion, generic complementary linear sections of the image can be lifted to linear sections of the graph, with at least one point above each generic intersection. Thus
\[
                       \deg P\le 2D_{17}.                       \tag{2}
\]
This is a very crude total-degree bound for a universal polynomial, distinct from an instantaneous sign-test degree or a lower bound on work.

An explicit way to find \(P\) is to search total degree upwards for the first linear relation among the monomials in \(X,S,T\) on this graph. Substitute the exact forward equations and \(S=z+T\cdot f\). Use rational input variables for the six initial face entries, the three half-angle step tangents, the three squared indices, \(p_0,q_0,g,d\) and free \(T\). Clear common denominators. Reduce powers of the roots from last to first with the five quadratic equations per tick and the shared \(H_1\). The [independence lemma](independent_roots.md) guarantees that the remaining squarefree monomials form a basis. Indeed the lemma even proves independence after extending the base to separate slope magnitudes and phases, which contains the initial-vector field. Equating ordinary polynomial coefficients in every surviving basis component now gives linear equations over \(\mathbb Q\).

The first relation space is one-dimensional, since the image ideal is generated by one irreducible hypersurface equation. Thus a rational-number normalization exists. This argument works also for a trial \(c\) that fails to separate the conjugates, by taking the primitive equation of the image for that trial. Test \(P_S(X,z,0)\) for nonvanishing as a function by the same reduction. If it vanishes identically try the next \(l\). If nonzero, (1) holds by differentiation regardless of primitivity of \(z\). There is a successful trial by §1 and the search for each equation terminates by (2).

The dependence of the equations on the amplitudes, phases, speed steps and source coordinates is formal throughout this procedure. It uses no example records. The degree bound and the full root tower explain why a direct expansion could be prohibitively expensive.

## 4. A deterministic error test if a smaller equation is found

For an observation interval box, linearly enclose \(X,z\). If interval evaluation encloses the common denominator away from zero, interval evaluation of (1) encloses the listed quantities of **every** physical fit in the box. Intersect with physical ranges and use the positive-root readout of Theorem 1. Components crossing a phase cut must be treated as circular intervals or split. An empty necessary enclosure proves infeasibility. A nonempty one still requires the actual optical constraints. This test is conditional on having evaluated a suitable polynomial and proved its denominator margin.
