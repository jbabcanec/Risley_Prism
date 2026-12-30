# Maximum shortest covering length for fixed physical phases

23 December 2026 · [Active angle theorem](SnellSharp.md) · [Analytic length comparison](sharp_compression.md) · [December model](inverse_theorem.md)

Fix a reduced phase set \(U=\phi+[0,1]w+H_V\) in the three-slot chart. Measure straight scan length in joint Euclidean turns. For every specified subset of active slots \(S\), the following calculation gives the **maximum over physically valid static settings** of the shortest straight segment inside \(U\) reproducing the whole thin screen image. The maximizing apparatus can have strictly positive travel throughout \(U\). One can therefore maximize over all allowed subsets for a count ceiling. A subset for which no thin image is possible contributes no candidate.

## 1. A finite calculation

Let \(\Pi\) project onto \(S\), \(E=\Pi(V+\mathbb Rw)\), \(h=\|w\|\). Keep the three original coordinates for the length cost, including those dropped by \(\Pi\).

* If \(\dim E>1\), the [active angle theorem](SnellSharp.md) rules out every thin image for this subset.
* If \(E=0\), every spot is constant on \(U\), so the maximum shortest length is zero.
* If \(E\) is a line, choose a unit vector \(v\) spanning it. Define its first return \(\tau=\min\{t>0:tv\in\mathbb Z^{|S|}\}\), taking \(+\infty\) if there is no return. On the cover the active phase is \(\Pi\phi+tv\) where \(t=e\cdot x,\ e=\Pi^\top v,\ x\in V+[0,1]w\).

Set \(a=\|\operatorname{proj}_V e\|\) and \(b=|e\cdot w|/h\) when \(h>0\), or \(b=0\) when \(h=0\). If \(a>0\), a lattice vector of \(V\) projects to a nonzero integer vector in \(E\), so \(\tau\) is finite. The active phase runs over the full circle. If \(a=0\), then \(bh>0\), and the active phase runs over a single interval of length \(bh\), with possible repeats. Define
\[
 t_*=\begin{cases}
       \tau & a>0,\\
       \min(\tau,bh) & a=0 .
      \end{cases}
\]
The maximum shortest length is
\[
 \boxed{\quad
 L_S=\begin{cases}
 t_*/b & a=0,\\[2mm]
 \sqrt{y^2+(t_*-by)^2/a^2},
          \quad y=\min\!\left(h,\dfrac{bt_*}{a^2+b^2}\right)& a>0 .
 \end{cases}\quad}
\]

**Upper bound.** Any chord covering all projected active phases covers the screen. In a reduced set any straight segment inside \(U\) lifts, up to one fixed integer translate, to a chord of the stated strip. Indeed \( (V+[0,1]w)/(V\cap\mathbb Z^3)\to U\) is a homeomorphism, and the inverse path lifts to the cover. Its difference from the given straight lift is a continuous integer vector and hence constant.

For \(a=0\), travel in the residual direction is all that changes the active phase. Start at the correct end to cover the interval or its first full period. For \(a>0\), with transverse distance \(0\le y\le h\) and longitudinal distance \(s\ge0\), the largest gain in \(t\) is \(as+by\). It is achieved by choosing the longitudinal displacement along the projected gradient and the favorable orientation across the interval. A gain \(\tau\) covers the circle. Minimizing \(s^2+y^2\) subject to \(as+by\ge\tau\) gives the displayed clipped projection. This argument also computes the minimum cost to cover the active phases themselves.

## 2. Why exact optics can force the full projected length

We must exclude a shorter segment reproducing the image by retracing. The construction uses a regular polar angle with finitely many repeated spots except for true phase periods. This suffices even in the presence of crossings.

Use a centered axial launch at zero offset, indices \(3/2\), gap 6 mm and screen distance 100 mm. Put the inactive slopes at zero. With active tangents \(\lambda d_i\), \(d_i>0\), expansion of the exact equations at \(\lambda=0\) yields, in complex screen coordinates,
\[
 F_\lambda/\lambda =
     \sum_{i\in S} c_i d_i
          \exp(2\pi i(\phi_i+v_i t))+O(\lambda),\qquad
 c_i=(n_i-1)\left(\sum_{\ell=i}^3 G_\ell+
                              \sum_{\ell=i+1}^3 3/n_\ell\right)>0 .
\]
Here \(G_1=G_2=6,G_3=100\), and entries of \(v\) carry their original slot labels. The kick at zero tangent has scalar \(n_i-1\). The first variation of outgoing transverse momentum persists through subsequent flat entries. Its air slope is that variation and its glass slope is divided by the glass index. Varying flight distances contributes no first-order term at zero incident slope. This proves the expansion, also given in the [earlier rank analysis](../geometric_inverse_2026_12_22/rank_three.md). Analyticity and compactness of the phase torus give the error uniformly with one derivative in \(t\), and all travel is strictly positive for sufficiently small \(\lambda>0\).

Orient \(v\) so some \(v_j>0\). Choose \(c_jd_j=1\) and \(c_i d_i=\epsilon b_i\) for \(i\ne j\), with \(b_i>0\). First study the limiting sum at \(\lambda=0\). For small \(\epsilon\) it stays away from zero, and its continuous polar angle in turns \(\theta(t)\) differs from \(\phi_j+v_jt\) by less than \(1/4\) turn and has derivative bounded below by \(v_j/2\) for every real \(t\). These properties follow by factoring out the dominant exponential and bounding the remaining finite sum and derivative. They persist for the exact normalized screen at sufficiently small positive \(\lambda\), by taking strict margins. The polar angle thus has a real analytic inverse on the entire real line. Write \(R(\theta)\) for the radius at that angle.

Restrict attention to one compact \(t\)-interval of length \(t_*\), chosen to give the prescribed residual image if it is shorter than a period. If there is a full period, one may choose any starting point. Equal screen points require an integer change \(k\) in lifted angle, and \(0<|k|\le v_jt_*+1\) covers all possible nonzero changes on this interval. A zero change gives the same point of the parameter interval.

For each such \(k\) with \((k/v_j)v\notin\mathbb Z^{|S|}\), we want \(R(\theta+k)-R(\theta)\) not identically zero. At \(\lambda=0,\epsilon=0\) the radius is one. Its first variation in \(\epsilon\) at fixed \(\theta\) is
\[
 \sum_{i\ne j} b_i\cos\!\left(2\pi\left[\phi_i-\phi_j+
            (v_i-v_j)\frac{\theta-\phi_j}{v_j}\right]\right).
\]
Motion of the inverse parameter contributes zero since the unperturbed radius is constant. At least one summand changes as a function under the shift \(k\), since \(k(v_i-v_j)/v_j\) is nonintegral for some \(i\). The choices of \(b_i\) annihilating this entire first-order difference therefore form a proper linear subspace. Avoid the finite union of these subspaces in the positive orthant. If there are no forbidden shifts, no choice is needed. For each forbidden shift, fix an angle witnessing nonzero first-order difference. Taking first \(\epsilon>0\) and then \(\lambda>0\) sufficiently small preserves all finitely many strict inequalities, by analytic dependence at the selected angles. This step passes from the leading trigonometric sum to an **actual** scanner.

For those shifts the exact analytic radius differences have only finitely many zeros on the compact angle interval. For each remaining shift, \(k/v_j\) is a true phase period. The lift changes by exactly \(k\) over this period because the small angular correction after removing the dominant exponential is periodic. Injectivity of the lifted angle therefore makes any such repetition a genuine return of the projected phase.

Consequently only finitely many distinct projected phase points share a spot with another projected phase point. Any shorter projected interval misses a relatively open subarc, even if it crosses the starting point of a period. Some point on that omitted arc has no other preimage in the projected phase set. Its spot is missed. Thus the shortest screen-covering chord on this scanner costs exactly \(L_S\), proving attainment. The same proof works when length is measured after omitting inactive coordinates by first reducing the projected phase set.

## 3. A strict separation from the unrestricted analytic answer

Take the primitive period \(p=(2,3,5)\), \(V=\mathbb Rp\), \(w=(1,1,-1)/100\). These directions are perpendicular. The row \((1,1,-1)\) annihilates \(p\) and changes by \(3/100\) across the interval, so the presentation is reduced. Here \(W=\sqrt{38}\) and \(D=\sqrt{38/4+3/10000}<W\).

Every two-slot projection has rank two, since the ratios \(w_i/p_i\) are distinct. Only a single active slot can give a nonconstant thin screen. A longitudinal advance of \(p/p_i\) covers its full rotation, giving \(L_S\le W/p_i\le W/2\). Hence the hardware maximum is at most half the general analytic supremum \(W\). The exact value from §1 is attained in slot one, with \(a=2/\sqrt{38}, b=1/\sqrt3, h=\sqrt3/100, t_*=1\) and \(y=h\). This example depends on holding the allowed set \(U\) fixed. The uniform factor two in \(L\le2D\) is attained by a different set, the full phase circle of one rotating axial wedge.
