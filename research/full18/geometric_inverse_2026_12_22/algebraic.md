# A global decision for implicit drawings without a supplied winding cap

Research draft, 22 December 2026. [Compiler](algebraic.py) · [Two-active rank certificate](rank_two.py) · [Three-active rank certificate](rank_three.md) · [Local geometric inverse](jets.md)

## Problem and result

The input is an exact planar set \(C\) specified by a nonconstant polynomial \(P(X,Y)=0\) of total degree \(d\), optionally intersected with finitely many polynomial regions \(Q_j(X,Y)\ge0\). Use real algebraic data, rational for the compiler. We ask for **equality of sets** with a strictly traversable finite window in the coupled December model, allowing a common translation and arbitrary signed real motor rates. No clock, ordering, minimum separation or lower speed bound is needed. This is a different input from pixels with positive error.

- With **one or two** active wedges there is a complete finite real-algebraic decision. In the two-active case a primitive integer direction with components at most \(640d\) suffices. The angular extent of the observation is still a continuous unknown. This restriction is derived from the input degree, independently of the number of points in the drawing.
- With **three** active wedges a direction bound of \((1536d)^2\) suffices unless a translated two-dimensional phase subtorus maps entirely into \(P=0\) under analytic extension. Its defining primitive normal can be taken with components at most \(1536d\). We compile a second polynomial query which excludes that possibility when false. If the bounded direction query is negative and the plane query affirmative, this reduction returns **unresolved**.
- For fixed relation and coset the latter collapse is exceptional in the optical parameters by [the rank argument](rank_three.md). Genericity cannot justify rejecting an exceptional candidate in an existence problem. The plane query is only a necessary condition for the residual possibility.

Thus a clock-free algebraic curve admits a bounded symbolic question in settings where no polynomial-in-bits turn cutoff exists for arbitrary finite clouds at positive error. The distinction is exact membership on an entire arc of an algebraic curve. A zero allowance on a **finite point set** makes a continuous trace a singleton. It does not convert a photograph into this kind of input.

## 1. Two independent active phases have two-dimensional reach

We use the analytic extension in phase. Strict positivity of the angular denominators and radicals holds everywhere in the December prior. Travel need only be positive on the actual observed arc. The calculations of [the angular bounds](../window_inverse_2026_12_22/extent.md) and [the original transfer](../realizability_2026_12_22/check_transfer.py) justify continuation without asserting physical feasibility of the entire torus.

At a slot with incident position \(p\), transverse momentum \(q\), refractive index \(n\), face \(u=r e\) for a rotating unit vector \(e\), and nominal next distance \(G\), put

\[
 h=\sqrt{n^2-|q|^2},\quad W=q/h,\quad I=h-u\cdot q,\quad
 S=\sqrt{I^2-(1+r^2)(n^2-1)},\quad k=(n^2-1)/(I+S),\quad b=r k.
\]
\[
 Q=q+b e,\quad z=h-k,\quad V=Q/z,\quad
 L=(3+u\cdot p)/(1-u\cdot W),\quad E=p+LW,\quad p'=E+(3+G-L)V.
\]

Here \(S=z-u\cdot Q\) and \(W-V=-k(W+u)/z\). Differentiate in radians. Normalize a derivative column by the **value** of its originating positive kick magnitude \(b\) at that point. For a new face the normalized angular derivatives are

\[
 Q_* = e^\perp+\frac{r(e^\perp\cdot q)}{S}e,\qquad
 p'_*=(3+G-L)DV(Q)Q_*
       -\frac{e^\perp\cdot E}{z(1-u\cdot W)}(W+u).
\]

Indeed \(dk=-k\,dI/S\) when \(r,n\) are fixed, and \(dL=r(e^\perp\cdot E)/(1-u\cdot W)\) for the new angle. For an earlier normalized perturbation \((p_*,q_*)\), write \(A=p_*+L\,DW(q)q_*\). Then

\[
 Q_* = q_*+\frac bS e\,((W+u)\cdot q_*),\quad
 p'_* = A-\frac{b(e\cdot A)}{z(1-u\cdot W)}(W+u)+(3+G-L)DV(Q)Q_* .
\]

The slope derivative in any medium with axial momentum \(H\) is \(w/H+q(q\cdot w)/H^3\). A passive plate transports the derivative by the sum of the flat glass and air flights, keeping its actual glass index.

Choose the two active angles \(0,\pi/2\) in physical order and normalize position columns additionally by the positive detector distance \(D\). The [interval calculation](rank_two.py) propagates these formulas for each possible placement, enclosing tilt tangents by ±0.035, radii by 0.325, indices by [1,1.55], all launch offsets and lengths by the original intervals. A normalized derivative remains bounded even as the originating kick tends to zero. The rational lower bounds on the determinant exceed 0.392, 0.353 and 0.428 for placements 12, 13 and 23 respectively. The original determinant thus has strictly positive sign at these phases for every genuinely two-active setting. The image of the analytically continued torus contains an open set by the inverse function theorem.

For three active slots the last two columns at \((\pi,0,\pi/2)\) give a normalized determinant larger than 0.219 by [the separate check](rank_three.py). Neither full phase torus can land entirely in a nonzero polynomial zero set.

## 2. A bounded algebraic relation on the phase torus

Fix any settings and use unit complex coordinates \(w_j\) for the active rotations. A face has Laurent degree one in the sum-of-absolute-exponents norm. All fixed settings are scalars here. Work over the Laurent polynomial ring with complex coefficients. Form a finite free algebra by adjoining in physical order

- the axial momentum \(h_i\) by its monic quadratic after any earlier active kick, with a fixed positive constant beforehand,
- the kick scalar \(k_i\) at an active face by
  \[
       (1+r_i^2)k_i^2-2I_i k_i+(n_i^2-1)=0.
  \]

The leading coefficient is a positive constant. An inactive face uses the unchanged air momentum and zero transverse kick. For a flat glass plate use the existing incident **air** axial momentum as its outgoing axial momentum. All radicals can be evaluated on the physical analytic branch. No field irreducibility or choice of signs on other sheets is required.

Assign transverse momentum entering a stage weight \(w\), initially zero. Use that same weight for the glass axial momentum. Put \(a=1\) at an active stage and zero otherwise. Incidence and kick have weight at most \(w+a\), output transverse momentum at most \(w'=w+2a\), output axial at most \(w+a\). Reduction by the monic relations never increases weight. For position numerator \(A\) and common denominator \(D_0\) both of weight at most \(H\), initially zero, form

\[
 B=A I+(3D_0+u\cdot A)q,\quad D_1=D_0 I,\qquad
 A'=Bz+(GD_1-u\cdot B)Q,\quad D'=D_1 z.
\]

The new numerator and denominator have weights at most \(H+2w'\). The same holds with an added camera translation. Substitution of the final spot into \(P\) and clearing the denominator gives an element \(g\) of weight at most \(dH\), with the same zero set on the physical sheet since the cleared factors are positive.

Let \(s\) be the algebra rank, two per adjoined quadratic as a multiplicative factor. The characteristic polynomial \(A(T)\) of multiplication by \(g\) is monic of degree \(s\). Its coefficients have Laurent degree at most \(sdH\). Indeed a matrix entry from basis monomial \(i\) to \(j\) costs at most \(dH+w_i-w_j\) in Laurent weight. The basis-weight differences cancel on each permutation in a principal minor. Cayley–Hamilton gives \(A(g)=0\), in particular after evaluation on the chosen sheet.

| Active count | Maximum \(H\) | Maximum \(s\) | Bound \(2sdH\) |
|---|---:|---:|---:|
| 2 | 20 | 16 | \(640d\) |
| 3 | 24 | 32 | \(1536d\) |

## 3. Descending through resonances

Assume a nonstationary straight phase arc starts at \(\phi\) and has nonzero direction \(v\). If it lies on \(P=0\) over any positive interval, the chosen analytic evaluation of \(g\) vanishes on the whole extended line, by analyticity. Begin with its ambient torus. More generally let \(U\) be a connected translated subtorus containing the line.

If the chosen \(g\) does not vanish identically on \(U\), restrict the coefficients of \(A\) to \(U\) and take the **lowest** power of \(T\) whose coefficient is not identically zero there. Divide away all lower powers of \(T\) as a common factor. Evaluated at \(g\) the remaining polynomial still vanishes on \(U\), first on the open dense set where \(g\ne0\), then everywhere by continuity. Its constant term is a nonzero Laurent restriction vanishing along the line. This step handles other sheets on which \(P\) vanishes identically. It must be repeated after each restriction.

Group Laurent terms representing the same character on \(U\), absorbing the coset phases into their coefficients. Since a nontrivial linear combination of complex exponentials with distinct real frequencies cannot vanish identically on an interval (differentiate to obtain the Vandermonde system), two distinct retained characters have equal frequency on \(v\). The difference \(m\) of their original exponent vectors satisfies

\[
               m\cdot v=0,\qquad 0<\|m\|_1\le2sdH .
\]

It is independent of the previously found normal rows because the two characters differ on \(U\). Intersect with the corresponding translated character kernel through \(\phi\) and take its connected component through \(\phi\). This retains the line and lowers dimension by one. At the first cut one can take the primitive normal.

Full-torus vanishing was excluded in Section 1. In dimension two the first cut leaves a rational direction with primitive components at most \(640d\). In dimension three a second independent cut leaves the primitive cross-product direction of two bounded rows, hence component size at most \((1536d)^2\). The only alternative is identically vanishing \(g\) already on the first translated plane. A stationary scan always uses a singleton arc. The result concerns the direction of the **spot-producing active phases**. Any inactive plate can be held stationary.

## 4. The two global polynomial questions

[algebraic.py](algebraic.py) implements both using the [coupled optical compiler](../window_inverse_2026_12_22/compiler.md).

1. In the first query a common chart angle ranges over a closed arc described by its midpoint and one cosine cutoff, including singleton and full circle. Signed direction digits are shared over the whole arc. Every phase must realize a strict physical spot in the drawing and every drawing point must be realized on the arc. A scan lasting more than one primitive period can be shortened to one period with exactly the same set. Arbitrary short arcs and speed rescaling are included.
2. The optional exception query requires three active wedges and a strict home point on the drawing. It tests whether **all** relative phase tuples satisfying one common nonzero bounded character equation land on \(P=0\). Only the positive travel guards are dropped for the analytic continuation, leaving the angular branch unchanged. The clips need only hold at home. A nonprimitive normal adds components, so it cannot hide any genuine exception since the primitive normal is also available.

An affirmative first query realizes the drawing. A negative first query excludes it at counts through two. At three it excludes the full class if the second query also fails. A positive exception query alone does not certify any physical trajectory. An exhausted decision budget proves nothing.

Example of the exact compiled questions for the unit semicircle in the right half-plane, using terms of the form [x exponent, y exponent, rational coefficient].

~~~python
from research.full18.geometric_inverse_2026_12_22.algebraic import compile_smt

circle = [[2, 0, 1], [0, 2, 1], [0, 0, -1]]
clips = [[[1, 0, 1]]]
through_two = compile_smt(circle, clips, at_most=2)
through_three = compile_smt(circle, clips, at_most=3)
exception = compile_smt(circle, clips, at_most=3, exception=True)
~~~

The compiler emits real-arithmetic SMT formulas. We checked parsing of both query types. A full elimination for free hardware is not demonstrated. This result is a research proof and finite reduction, independent of the numerical scores.
