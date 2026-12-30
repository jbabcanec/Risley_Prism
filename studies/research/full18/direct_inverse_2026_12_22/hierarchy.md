# A polynomial test for the entire image, with no turn cutoff

**Research derivation, December 22, 2026.** [Counting and identifiability](inverse_theorem.md) · [Geometric compression](compression.md) · [Optical transfer](../window_inverse_2026_12_22/theory.md)

## Main result

Fix the December three-slot coupled Snell prior. Given any nonempty calibrated finite image \(P\), let \(\Delta_k(P)\) be the infimum of symmetric Hausdorff errors of strict scans with at most \(k\) active wedges, including degenerate constant spots. A single family of real polynomial tests \(Q_m(P,e,a,k)\), \(m\ge700\), works simultaneously for every finite observation window, every signed real rate ratio and arbitrarily many revolutions. The inputs are a nonnegative tolerance \(e\) in mm and a nonnegative travel margin \(a\) in mm. No ordering or brightness distribution of the data enters the test.

With \(a=0\) we obtain

\[
 \Delta_k(P)\le e
 \quad\Longrightarrow\quad Q_m(P,e,0,k)
 \quad\Longrightarrow\quad \Delta_k(P)\le e+140000/m .
\]

The right implication actually produces a strict scan at the increased allowance from any satisfying assignment. Thus

\[
 \Delta_k(P)>e\ \Longleftrightarrow\
          \exists m\ge700\quad \neg Q_m(P,e,0,k).
\]

This is a finite exclusion principle for any **positive separation**, including at positive measurement tolerance. The variables in the polynomial formulation are fixed in number. The costs below are worst-case theoretical bounds. The large degrees and transfer constant make this formulation unsuitable as a direct numerical recipe.

There are two additional exact results. For an ideal empty-interior drawing the complete hierarchy characterizes the best achievable clearance on **finite** scans. For arbitrary noisy targets, strict attainment at a prescribed tolerance has an exact countable criterion. The latter need not halt at equality.

## 1. A polynomial enclosure of every straight phase set

Represent a phase by three unit complex coordinates, measuring their arguments in turns. Denote their largest circular separation by \(d_\infty\) in turns. Write the starting phase as \(\phi\) and, in this note only, use total advances \(v\) in **radians**, so that a character sees frequency \(j\cdot v\). Set

\[
 A=A(\phi,v)=\{\phi+t v/(2\pi)\pmod 1:0\le t\le1\}.
\]

We construct a semialgebraic set \(B_m(\phi,v)\) satisfying

\[
 A\subset B_m(\phi,v)\subset\{x:d_\infty(x,A)<1/m\}.
\]

In fact it contains a neighborhood of \(A\) of radius depending only on \(m\). Both inclusions are uniform in the unbounded advances. Time does not appear as a variable in the resulting formula.

### A trigonometric kernel cannot miss a short stretch

Take the smallest positive integer \(p\) such that with \(D=p(m-1)\) and \(\lambda=1/[4(D+1)^3]\) we have \(4^{-p}\le\lambda/8\). This exists with \(p=O(\log m)\) by exponential decay. Use

\[
 K(x)=\prod_{i=1}^3
   \left|\frac1m\sum_{\ell=0}^{m-1}e^{2\pi i\ell x_i}\right|^{2p}
   =\sum_{\|j\|_\infty\le D}c_j e^{2\pi i j\cdot x}.
\]

All \(c_j\) are nonnegative rationals summing to one. In one dimension the coefficients of the normalized sum raised to power \(p\) sum to one and have support of size \(D+1\). Their squared sum is at least \(1/(D+1)\). Consequently \(c_0\ge(D+1)^{-3}\). If any coordinate has circular distance at least \(1/m\) from zero, the geometric sum and \(|\sin(\pi y)|\ge2\,\mathrm{dist}(y,\mathbb Z)\) give \(K(x)\le4^{-p}\).

Consider a mathematical average over the *candidate phase set with its own linear progress*,

\[
 W(x)=\int_0^1 K(x-\phi-t v/(2\pi))\,dt .
\]

This device requires no observed timestamps or empirical sampling law. Outside the open \(1/m\) neighborhood of \(A\), \(W\le\lambda/8\). At **every** \(x\in A\), including either endpoint, one side of a parameter value giving \(x\) has length at least \(1/2\). By evenness and nonnegativity,

\[
 W(x)\ge \tfrac12\int_{-1/2}^{1/2}(1-2|s|)\,K(sv/(2\pi))\,ds
             \ge c_0/4\ge\lambda .
\]

The last inequality holds because the triangular weight has nonnegative Fourier transform. It is twice the convolution of the indicator of \([-1/4,1/4]\) with itself, of integral \(1/2\). Every nonconstant Fourier term therefore contributes nonnegatively even at an arbitrarily high frequency. In particular the lower bound is independent of speed and of how often an individual point was visited.

### A single rational function works at every real frequency

Set \(J(z)=\int_0^1 e^{izt}\,dt\), \(R=128/\lambda\) and \(N=12R\), an even integer. Use the complex rational function

\[
 T(z)=\sum_{j=0}^N\frac{(iz)^j}{(j+1)!},\qquad
 L(z)=\frac{T(z)}{1+(z/R)^N}.
\]

Then \(\sup_{z\in\mathbb R}|L(z)-J(z)|\le\lambda/8\). On \(|z|\le2R\), Taylor's integral remainder is bounded by \((2R)^{N+1}/(N+1)!<2^{-N-1}\), using \(n!\ge(n/\exp(1))^n\). Below \(R/2\) in magnitude, attenuation costs at most \(2^{-N}\) on \(J\), whose magnitude is at most one. Between \(R/2\) and \(2R\), the cost is at most \(|J(z)|\le2/|z|\le4/R\). Beyond \(2R\),

\[
 |L(z)|\le 2^{-N}\sum_{j=0}^N(2R)^j/(j+1)!
       \le 2^{-N}\exp(2R),\qquad |J(z)|\le 1/R.
\]

These bounds imply the claimed error. This approximation has no singularity at frequency zero. It treats equal speeds, arbitrarily close resonances and divergence in one formula.

### The observable phase region

Define
\[
 \widetilde W(x)=
  \operatorname{Re}\sum_j c_j e^{2\pi i j\cdot(x-\phi)}L(-j\cdot v),
 \qquad B_m=\{x:\widetilde W(x)\ge\lambda/2\}.
\]

The uniform error from \(W\) is at most \(\lambda/8\) since the coefficients sum to one. The stated enclosure follows. Moreover \(K\) has Lipschitz constant at most \(6\pi D\) in the max circular metric by the Fourier expansion. The same holds for \(W\). Hence every point within \(\lambda/(48\pi D)\) of \(A\) is in \(B_m\). This last inclusion will handle limiting images even at exact contact.

The apparent exponentials in \(\widetilde W\) are ordinary integer powers of the unit pairs for \(x\) and \(\phi\), using conjugation for negative powers. All denominators are strictly positive. Clearing them leaves a real polynomial inequality with rational coefficients and no trigonometric operations on the unknown \(v\). In particular no reduction of \(v\) modulo one or bound on \(v\) is needed.

## 2. Two constraints on one shared design

Use the [static parameters, translated map and signed axial lengths](inverse_theorem.md). Write \(d_c(x,y)\) for the maximum of the three Euclidean chord distances between matching unit complex coordinates. Quantify a single \(\theta\in\Theta_k,\phi,v\). With \(B=B_m(\phi,v)\), require both clauses.

1. For every \(x\in B\) there exists a phase \(y\) with \(d_c(x,y)\le7/m\), \(g_\theta(y)\ge a\), and \(\mathrm{dist}(F_\theta(y),P)\le e\).
2. For every \(p_0\in P\) there exists \(x\in B\) with \(g_\theta(x)\ge a\) and \(\|F_\theta(x)-p_0\|\le e\).

These are the definition of \(Q_m\). The first clause prevents excursions outside the drawing. The second requires the design to explain the entire drawing. The same static settings and same phase law are used everywhere. Exact vector Snell refractions are enforced by the positive algebraic roots at each face. All norm comparisons can be squared. For a finite input, membership and distance comparisons are disjunctions over the given points. One can universally quantify a single plane point with an implication from membership in \(P\) in clause 2. This avoids introducing separate unknown phases simultaneously for every pixel.

**Necessity for a finite design.** If one actual scan with minimum clearance at least \(a\) fits within \(e\), use its own advances and phases. Each \(x\in B\) is within chord distance \(2\pi/m<7/m\) of an actual phase. Every hit of the scan is itself in \(B\). These facts prove the two clauses.

**Necessity for a limiting design.** Suppose a [phase limit](compression.md) \(U=\phi+[0,1]w+H_V\) has clearance at least \(a\) and image error at most \(e\). There are finite arcs \(A_j\subset U\) converging to \(U\). In turns take \(w+\sum_i j^i b_i\) for an integral basis of \(V\), or the residual arc itself if \(V=0\). For fixed \(m\) choose \(j\) large enough that \(U\subset B_m(A_j)\), using the uniform inner neighborhood proved above. In clause 1 move to \(A_j\). In clause 2 use the exact hits in \(U\). This proves necessity at the original tolerance even when the distance infimum is unattained. In particular if \(\Delta_k(P)\le e\), the compact limit of strict approximants gives \(Q_m(P,e,0,k)\) for **every** \(m\).

**Sufficiency with a stated gap.** Given a satisfying assignment, keep its original finite arc \(A\). Set \(\rho=7/m\le0.01\) and multiply the three tangents by \(1-5\rho,1-32\rho,1-50\rho\) in slot order. By the [transfer lemma](../window_inverse_2026_12_22/theory.md), from any weak phase to any other phase within chord distance \(\rho\) this same change makes travel strict at the new phase and moves the spot by at most \(20000\rho\) mm. For every original phase in \(A\) use clause 1 with that phase as \(x\), transferring from \(y\) to \(x\). For each datum take its witness \(x\) from clause 2 and transfer from \(x\) to a nearby phase of \(A\). This proves both Hausdorff directions with a single strict physical design and error at most \(e+140000/m\). A specified positive clearance \(a\) is not promised after this operation.

### Finite noisy-data certificates

Let \(h_m=140000/m\) mm. Failure of \(Q_m(P,e,0,2)\) proves that **every** lower-count scan misses the tolerance. Success of \(Q_m(P,e-h_m,0,3)\) for \(e\ge h_m\) gives an actual strict design within tolerance. Together they certify a minimum of three. Whenever \(\Delta_3(P)<e<\Delta_2(P)\), both statements hold for all sufficiently large \(m\). The same inequalities apply to successive ceilings. No thresholds tied to the shape are used.

If \(\Delta_k(P)\ne e\), increasing \(m\) and testing both sides eventually decides strict compatibility at \(e\). At \(\Delta_k(P)=e\) this procedure can run forever. At this boundary a fit can be attained or only approached. No failure of a local optimizer has any role in an exclusion.

### Recovering a design and the compatible parameter range

For each ceiling \(k\), let \(s_{m,k}\) be the infimum of the nonnegative allowances \(e\) for which the test at \(a=0\) succeeds. The two implications give the quantitative bound

\[
                 s_{m,k}\le\Delta_k(P)\le s_{m,k}+h_m .
\]

Bisection is valid since the predicate is monotone. Start with zero as a lower bound and any rational upper bound on the diameter of \(P\) as a passing upper bound, using a stationary spot translated to a datum. An upper endpoint \(b\) of a final bracket of width \(\xi\) has a satisfying assignment obtainable by real algebraic sampling after quantifier elimination. Contracting that assignment gives a strict scanner of error at most \(\Delta_k(P)+\xi+h_m\). The static settings and total advances in radians are reported directly. For actual rates choose any duration large enough for all three speed limits. This constructs a design within the prescribed excess error even when no exact minimizer exists.

There is also a simultaneous guarantee for the full inverse. Write \(S_e\) for the set of strict designs fitting \(P\) at \(e\), and \(Z_m(e)\) for the set of outer assignments \((\theta,\phi,v)\) passing both clauses at zero required clearance. Let \(T_m\) scale the three tangents as in the proof. Then

\[
                  S_e\subseteq Z_m(e),\qquad
                  T_m(Z_m(e))\subseteq S_{e+h_m}.
\]

Quantifier elimination with the design coordinates left free describes the whole outer set. In this conversion each tangent changes by at most \(50(7/m)\tan(18^\circ)\). Indices, geometry, camera shift, beam parameters, starting phases and total advances are unchanged. Thus every surviving motion law is realized with the stated extra error. Near a boundary the set at the increased allowance can be much larger than the one at the original allowance.

### Complexity

For rational data the phase predicate has \(O(D^3)\) terms of denominator degree \(O(D^3)\). After clearing denominators the degree is \(O(D^6)\). Coefficient bit sizes are polynomial in \(m\) by the factorial and finite-product formulas. There are a fixed number of real coordinates, so dense polynomial expansion still costs polynomial time in \(m\). The optical equations have fixed size. Fixed hardware angle bounds are algebraic in slope coordinates and can be isolated by constant rational intervals and polynomial equations.

By [Renegar's fixed-variable decision theorem, stated as Theorem 2 here](https://shaull.github.io/pub/AOW17.pdf#page=5), deciding the resulting real sentence takes time polynomial in its expanded encoding size for a fixed variable count. Thus the decision with a promised error gap \(\eta>0\) takes time polynomial in the input bit length and \(1/\eta\) with \(m\ge700\) and \(m>140000/\eta\). The claim is about **inverse physical resolution**. It gives no polynomial bound in the number of precision bits alone. The polynomial degree and constants can be enormous. No practical speed claim is made.

## 3. Exact hierarchy for an ideal drawing

Let nonempty rational finite sets \(P_m\) approximate a nonconstant compact target \(C\) with empty interior, with known rational bounds \(d_H(P_m,C)\le\delta_m\to0\). This is an input representation of the ideal set. It does not presume access to all resolutions from a single photographed frame. For every fixed rational \(a\ge0\),

\[
 \boxed{\quad\Gamma_k(C)\ge a
  \ \Longleftrightarrow\
    \forall m\ge700\quad Q_m(P_m,\delta_m,a,k).\quad}
\]

The forward implication follows from [attainment and compression](inverse_theorem.md). Conversely even an unbounded sequence of successful levels suffices. Keep the original settings before any contraction. Extract a convergent static subsequence and a Hausdorff limit \(U\) of the actual arcs. Translations are bounded by clause 2. For any phase in \(U\), take approximating phases on these arcs and apply clause 1. Its witnesses have the same limit, giving \(g\ge a\) and a spot in \(C\). For any point of \(C\), take approximating data and use clause 2. The witnesses in \(B_m\) are within \(1/m\) of the actual arc and have a subsequential limit on \(U\) producing that point. Thus \(F_\theta(U)=C\) with clearance at least \(a\). Geometric compression provides a single finite phase segment giving the same image and clearance bound. This last step is where empty interior matters.

Consequently strict exact feasibility is equivalent to

\[
 \exists q\in\mathbb N_{>0}\ \forall m\ge700
                    \quad Q_m(P_m,\delta_m,1/q,k).
\]

A strictly positive exclusion gap is equivalent to **one failed finite level at \(a=0\)**. If exactly \(j\) active wedges are required, impose ceiling \(j\) and require at least \(j\) activation products \(r_i(n_i-1)\ge1/q\) inside the same test as the clearance \(1/q\). For any fixed strict exactly-\(j\) realization some such \(q\) exists. These additional closed constraints pass to the limit and are preserved by compression at the same static settings.

## 4. What is left at exact contact for noisy targets

For a fixed \(P,e\), write \(Q_m^M\) for the same test with the extra constraint \(\|v\|_\infty\le M\) in radians. Then at any tolerance, including equality,

\[
 \exists\ \text{strict finite scan through }k\text{ within }e
 \quad\Longleftrightarrow\quad
 \exists M,q\in\mathbb N_{>0}\ \forall m\ge700
                   \quad Q_m^M(P,e,1/q,k).
\]

The forward implication uses the scan's own finite advance and positive minimum clearance. In the reverse implication take a convergent subsequence of the bounded advances and starting phases. The actual arcs converge to the finite arc of their limits. The two clauses pass to that arc as above with the fixed error \(e\). This is an exact logical characterization. It supplies no universal stopping level.

Without the bound \(M\), the tests characterize limiting phase sets at margin \(a\) and allowance \(e\). At positive error a limiting image may contain planar area even when \(P\) is finite. If **any** optimum limiting image has empty interior and positive minimum clearance, compression proves finite strict attainment there. Thus nonattainment requires every optimizing limit to have zero minimum clearance or to contain an open patch. This explains precisely where the zero-error argument ceases to settle contact. See the [previous analysis of exact contact](../window_inverse_2026_12_22/closure.md).
