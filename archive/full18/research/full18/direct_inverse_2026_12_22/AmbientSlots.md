# Sharp transverse coefficients with a global screen bound

23 December 2026 · [Physical construction](SnellSharp.md) · [Analytic estimates](SharpRate.md) · [Physical model](inverse_theorem.md)

Measure phase length in the three motor coordinates, including any optically inactive coordinates. Use the December Snell family, a reduced strip \(B=[0,1]w+V\), a thin nonconstant image and the actual nonzero winding of its normalized curve. Here **\(A\) bounds the screen map on the whole flat three-torus** using the analytic continuation of the optics. This bound can be larger than the best bound measured along paths inside the allowed phase set.

With \(P=1/\|\chi\|\), \(r=L/P\), \(c=D/P\), write
\[
   C_r=\frac{\Delta_\perp}{A D\sqrt{1-r^2}/r}.
\]
Use \(C_\rho\) for the same expression with \(\rho=L/W\) in the denominator. As in [the general theorem](SharpRate.md), sharp means the least uniform leading coefficient as the specified ratio tends to one from below. The phase set and hardware may vary.

| Hardware class | Limit | Sharp leading coefficient |
|---|---|---|
| At most three active wedges | \(r\to1^-\), fixed \(c>1/2\) | \(\displaystyle\max_{j\in\mathbb Z,\ 1\le j<2c}\frac{j}{\sqrt{j^2+1}}\sqrt{1-\frac{j^2}{4c^2}}\) |
| At most three active wedges | \(\rho\to1^-\), \(D<W\) | \(\sqrt{3/8}\) |
| At most three active wedges | \(r\to1^-\), unrestricted \(c\) | \(1\) |

All three lower bounds use strictly valid settings with the same single active wedge. With **exactly two** active wedges the leading coefficient is zero even without bounding \(c\), whenever the limiting regime exists. This is a uniform vanishing result, including hardware approaching inactivity. With **exactly three** active wedges all transverse variation is identically zero.

## 1. Projecting the phases onto the active slots

Let \(s\) be the number of active wedges and let \(\Pi:\mathbb R^3\to\mathbb R^s\) retain their coordinates. The analytic screen is independent of the omitted coordinates. A flat face has no rotating slope, and an index-one tilted face divides one straight flight into two without altering its endpoint. Clearance conditions can still depend on the omitted coordinates. We retain the original strip throughout.

The projection \(\Pi V\) is nonzero, since otherwise the screen is constant along each torus fiber and its normalized winding there is zero. In fact a continuous lift along a constant screen path is constant because the nonconstant analytic curve projection has discrete fibers on the normalization.

The space \(\Pi(V+\mathbb Rw)\) is **one-dimensional** by [the physical rank theorem in §1](SnellSharp.md). For two active wedges, any two independent active directions would already project the strip onto a set containing an open patch in the two active angles. Thinness would force the screen Jacobian determinant to vanish throughout this patch and then on the whole active torus. This contradicts the [uniform two-angle rank result](../geometric_inverse_2026_12_22/rank_three.md) and its [interval calculation](../geometric_inverse_2026_12_22/rank_two.py), which keep passive glass plates. For three active wedges the rank theorem also excludes the translated two-dimensional subtori. The continuation imposes no requirement of forward travel outside the strip.

In particular, if \(s=3\), the projection retains every coordinate, so \(V\) is a line and \(w=0\) by perpendicularity. All transverse pairs in the cover coincide, giving \(\Delta_\perp=0\). We now treat the remaining hardware.

As \(\Pi V\) is rational, write \(\Pi(V+\mathbb Rw)=\mathbb R m\) for a primitive integer vector \(m\in\mathbb Z^s\). Define
\[
 e=\frac{\Pi^\mathsf{T}m}{\|m\|^2},\quad
 t=e\cdot x,\quad a=\|\operatorname{proj}_V e\|>0,\quad
 h=\|w\|,\quad b=|e\cdot w|/h
\]
with \(b=0\) if \(h=0\). On \(B\) one has \(\Pi x=tm\), so the spot is \(Q(t)\) for a continuous one-periodic function \(Q\) obtained by moving just the active phases. Its Lipschitz bound is \(A\|m\|\).

The real lift has the form \(g(x)=f(t)\). Each level of \(t\) in \(B\) is convex and has constant screen value, hence constant real lift. A line in \(V\) gives a continuous choice of \(x\) for every real \(t\). The normalized circle point at \(t+1\) equals that at \(t\). Indeed the two projected analytic arcs coincide by periodicity, so at regular points they have the same image germ and thus the same point of the maximal normalization. Continuity gives the equality at the remaining points, as in [the proof for crossings](rigidity.md). Equivalently one can use uniqueness of the normalized lift on a nonconstant analytic line. Reverse \(m\) if necessary to obtain
\[
 f(t+1)=f(t)+n,\qquad n\in\mathbb Z,\quad n\ge1,\qquad
 \chi=n\operatorname{proj}_V e,\qquad P=1/(na).
\]
Here the formula for \(\chi\) follows on the spanning lattice because \(e\cdot\lambda\) is integral for each \(\lambda\in V\cap\mathbb Z^3\) by primitivity of \(m\). Nonzero winding excludes \(n=0\). No injectivity assumption on \(Q\) enters this argument.

## 2. A chord estimate that uses the global bound

Set \(u=h/P\) and \(q=b/a\). Transverse displacement changes \(t\) by at most \(bh\) because its component in \(V\) is perpendicular to \(\operatorname{proj}_V e\). Therefore
\[
 \Delta_\perp\le A\|m\| b h,\qquad
 r^2\le\min_{0\le d\le u}\big((1-qd)^2+d^2\big).
 \tag{1}
\]
For the second bound at least one of the \(n\) consecutive increments of \(f\) on intervals of width \(1/n\) in a unit period is at least one. Start at that value of \(t\). Move \(Pd\) in the interval direction with the favorable sign, and \(P(1-qd)\) along the unit direction of \(\operatorname{proj}_V e\). One can choose the starting end of the interval freely and attain any starting \(t\) by movement in \(V\). This chord gains \(1/n\) in \(t\), hence covers the normalized circle. Its squared length divided by \(P^2\) gives (1).

The unconstrained minimum occurs at \(d_*=q/(1+q^2)\). Since \(a\|m\|\le1\), the two cases give the following bounds.

* If \(u<d_*\), then \(1-r^2\ge 2qu-(1+q^2)u^2\ge qu\). Consequently \(C_r\le r\sqrt{1-r^2}/c\le2\sqrt{1-r^2}\).
* If \(u\ge d_*\), then \(r\le1/\sqrt{1+q^2}\). For \(q>0\) this gives \(C_r\le a\|m\|h/D\). For \(q=0\) the transverse variation vanishes by (1).

Thus along any sequence with \(r\to1^-\) and \(C_r\) bounded below by a positive constant, eventually
\[
  0<q\longrightarrow0,\qquad
  C_r\le a\|m\|\frac{h}{D}.
  \tag{2}
\]
In particular \(h/D\) is bounded below. This condition prevents a collapsing interval from falsely contributing a positive leading coefficient.

## 3. The effect of the lattice

**Two active wedges.** The plane \(E=\Pi^{-1}(\mathbb Rm)\) contains \(V\) and \(w\). If \(V=E\) then \(w=0\). Otherwise \(V=\mathbb Rp\) with primitive \(p=(jm,B_0)\) in active and inactive coordinates, \(j\ge1\) an integer and \(B_0\in\mathbb Z\). The lattice of \(E\) is generated by \((m,0)\) and the inactive unit vector. The quotient circle perpendicular to \(p\) has circumference \(\|m\|/\|p\|\), the area of that lattice divided by the length of the primitive period. In a reduced strip we must have
\[
                h<\frac{\|m\|}{\|p\|}\le1.
\]
Otherwise the interval covers the quotient circle and the presentation reduces to the whole plane torus. Since \(D\ge\|p\|/2\), (2) bounds \(\|p\|\). There are finitely many such integer vectors, each determining \(E\) and the line of \(w\) when \(h>0\). Thus a positive \(q\) cannot tend to zero. This rules out a positive limiting contribution even without a bound on \(c\).

**One active wedge.** Here \(\|m\|=1\). Suppose \(c\) stays bounded. On sequences satisfying (2), \(a\) is bounded below, so \(D=c/(na)\) is bounded. Only finitely many rational spaces \(V\subset\mathbb R^3\) have lattice covering radius bounded by this constant. Indeed take any proper span of already chosen lattice vectors in \(V\) and choose a point of \(V\) perpendicular to it at distance \(2D+1\) from zero. A nearest lattice point lies outside that span and has norm at most \(3D+1\). Iteration gives a spanning set chosen from a fixed finite subset of \(\mathbb Z^3\). If \(\dim V=2\), the direction of \(w\) is fixed up to sign for each such \(V\), again contradicting positive \(q\to0\). Dimension three forces \(w=0\).

For the remaining line \(V=\mathbb Rp\), write the primitive vector \(p=(B_1,B_2,j)\) with the active slot last in the notation and with \(j\ge1\). A positive \(q\) requires \((B_1,B_2)\ne(0,0)\). We have
\[
       a=\frac j{\|p\|}\le\frac{j}{\sqrt{j^2+1}},
       \qquad P=\frac{\|p\|}{nj},\qquad
       \frac{h}{D}=\sqrt{1-\frac{(nj)^2}{4c^2}}.
\]
Since \(h>0\), \(nj<2c\). Substitution into (2) proves the fixed-\(c\) upper bound.

When \(\rho=L/W\to1^-\) and \(D<W\), we have \(r\ge\rho\), \(C_\rho\le C_r\) if \(r<1\), and \(c<1/\rho\). At \(r=1\) transverse variation is zero. Thus the bounded-\(c\) argument applies. In the remaining line case \(W=\|p\|\) and \(\rho\le1/(nj)\), so eventually \(nj=1\). Now \(c<1\) and (2) gives the upper coefficient \(\sqrt{3/8}\). The unrestricted upper bound \(1\), including three active wedges, is the [general estimate](SharpRate.md).

## 4. Matching exact Snell examples

Use the [centered axial example](SnellSharp.md) with only slot three active, radius \(R_{\rm spot}=16\) mm, and screen \(F(X)=R_{\rm spot}\exp(2\pi i X_3)\) up to a rigid motion. Its optimum global bound in turns is \(A=2\pi R_{\rm spot}\), by differentiation and integration. For any integer \(j\ge1\) put
\[
 p=(1,0,j),\quad M=\sqrt{1+j^2},\quad V=\mathbb Rp,\quad
 w=h\left(\sqrt{1-\epsilon^2}\,e_2+
             \epsilon\frac{(-j,0,1)}M\right),\qquad 0<\epsilon<1.
\]
Require \(0<h\epsilon M<1\). The integer row \((-j,0,1)\) annihilates \(V\) and changes by \(h\epsilon M\) across the interval, preventing every nonzero quotient return. Thus
\[
 W=M,\quad P=M/j,\quad D=\sqrt{h^2+M^2/4},\quad
 a=j/M,\quad b=\epsilon/M,\quad q=\epsilon/j.
\]
In orthonormal strip coordinates \(s_1\in\mathbb R,\ 0\le s_2\le h\), the lift is \(a s_1+b s_2\). A covering chord must gain at least one turn in absolute value. Once \(h/P\ge q/(1+q^2)\), the chord along the gradient gaining one turn fits in the strip and is shortest by Cauchy–Schwarz. Hence \(r=1/\sqrt{1+q^2}\). For the endpoints of a transverse interval the chord on the screen has length \(2R_{\rm spot}\sin(\pi bh)\), giving
\[
 C_r\ \ge\ \frac{j}{M}\frac{h}{D}
           \frac{\sin(\pi bh)}{\pi bh}.
\]

* For fixed \(c>1/2\) and any \(1\le j<2c\), take \(h=P\sqrt{c^2-j^2/4}\) and let \(\epsilon\downarrow0\). This realizes every term in the stated finite maximum in the limit.
* For \(D<W\), take \(j=1\) and then let \(c\uparrow1\) through values below one. Here \(P=W\) and the limit is \(\sqrt{3/8}\).
* For unrestricted \(c\), take \(j\to\infty\), \(h=j^2\), \(\epsilon=j^{-4}\), starting at \(j=2\). Then \(h\epsilon M<1\), the gradient chord fits, \(h/D\to1\), \(j/M\to1\), and \(bh\to0\). Thus \(C_r\to1\).

These are written sharpness proofs for the three-coordinate metric. Removing optically inactive motors before measuring phase lengths changes the examples and the optimization problem. In the metric retaining only active coordinates, the one-dimensional projection theorem and nonzero winding force a line with zero residual interval after reduction. Transverse variation then vanishes exactly.
