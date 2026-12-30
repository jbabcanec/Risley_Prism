# Audit of the physical rank and length arguments

I found no counterexample or broken implication in the parts checked below. This review covers the real optical estimates, the plane reduction, the free last wedge, and the physical length and sensitivity arguments. The other complex continuations for planes containing common rotation and the general analytic normalization theorem are dependencies of this review.

## The signed extension

I compared [Nonvanishing.md](Nonvanishing.md) with the [ray tracer](../practical_2026_11_18/timed_trace.py). The tracer uses \(q_0=t/\sqrt{1+|t|^2}\) and \(p_0=b_0+6t\). Its internal multiplier is \(L/h\), and its final air multiplier is \((3+G-L)/z\). The incidence comparison from [extent.md](../window_inverse_2026_12_22/extent.md) works at each physical slot, including a flat plate or index-one slot. Concavity reduces it to the two index endpoints. Independent rational evaluation gave squared slacks exceeding \(0.0008,0.0015,0.00068\) respectively. The optical replay with **--optics-only** also passed.

Differentiating the kick polynomial gives \(dk=-k\,dI/S\) at fixed tangent magnitude. The identity \(S+b\,e\cdot B=zD\) cancels the mixed terms of the transported pairing. At the source, \(Q\cdot T'=zq_t/S\) and \(B\cdot T'=(1+r^2)zq_t/(hS)\) reproduce the correction in (3). In particular the last arm is at least \(20-.707(27.7)=.4161\). With negative lengths one must multiply by the **upper** slope eigenvalue. Recomputing the piecewise affine lower bound gives more than \(15.994\) times the incoming squared norm in slot three and more than \(9.055\) in slots two and three together, even using \(15.9\) for the last transfer in the combined bound. The second air term cannot simply be discarded.

## A shorter rank argument and the last free wedge

For **two active slots**, hold one angle fixed and vary the other through a turn. The two nonvanishing columns have direction degrees \(0\) and \(1\) by the homotopy in [Nonvanishing.md](Nonvanishing.md). Everywhere-collinear columns would have a continuous relative sign in \(\{1,-1\}\), hence equal degrees. This proves existence of a rank-two point without the separate interval determinant. That certificate additionally locates the point at quadrature. For rational three-slot normals the two difference characters have signed degree \(\pm\sum m_i\) in a primitive lattice basis. For an irrational normal, the affine plane is dense in the torus. The three-angle degree argument there uses continuity of the **minor**, with no claim that the original physical patch is dense.

In [FreeLast.md](FreeLast.md) a single polynomial works for every first angle because a regular last-angle arc fills a neighborhood of the local rank-one image. At nonzero incident momentum the discriminant has four simple zeros, so the polynomial identity reaches both kick signs. At \(I=0\) the leading axis ratio \(\mu=h\sqrt{h^2-r^2s^2}/n^2\) decreases strictly for \(s>0\). Cancellation requires precisely \(p=-3W\). In that case \(s+rh<1\) makes the \(z=0\) test nonreal in angle, and the normalized pole vector has square one. The equation for \(s\) has positive leading coefficient \(1+r^2\). Adjoining \(q=0\) still gives a finite set. With \(q\) constant the position derivative cannot track the degree-one last column unless the position is constant. The final opposing-kick test survives signed travel because the chosen perpendicular direction gives positive first air length and \(e_1\cdot p_1<4.27<3/.325\).

## Fixed phases and global sensitivity

In [PhysicalLength.md](PhysicalLength.md) the minimum at transverse displacement \(y\) uses \(\max(0,t_*-by)/a\) for the required longitudinal distance when \(a>0\). The displayed optimizer always has \(by\le t_*\). This also covers \(b=0\). For \(a=0\), even an irrational direction needs only one compact interval of length \(bh\). The shifted-radius proof needs finitely many integer shifts on that interval. A forbidden shift changes at least one cosine with nonzero frequency, so the bad coefficient space is proper even when other frequencies coincide. The finite exclusions persist for sufficiently small strictly positive tangent scale. No uniform lower bound on active tangent size is assumed.

The zero leading coefficient for **exactly two active slots** in [AmbientSlots.md](AmbientSlots.md) admits a quantitative refinement. In its notation, for \(0<r<1\),
\[
 C_r\le 2\sqrt{1-r^2},\qquad
 \Delta_\perp\le 2AD(1-r^2)/r .
\]
The clipped case \(u<d_*\) already gives this. In the other case take \(h,q>0\), since otherwise separation vanishes. Here \(V=\mathbb Rp\), \(p=(jm,B_0)\). Perpendicularity in the active-line plane gives \(q=|B_0|/(j\|m\|)\), with \(|B_0|\ge1\). Reduction gives \(h<\|m\|/\|p\|\le1\). Thus
\[
 C_r\le h/D<2/\|p\|
 \le 2q/\sqrt{1+q^2}\le 2\sqrt{1-r^2}.
\]
The last inequality uses the feasible unconstrained chord. This estimate uses the global Lipschitz hypothesis and retains all three motor coordinates. It gives no assertion of optimality of the factor two. The winding in this calculation is that of the maximal normalization. An arbitrary parametrization covering the same curve several times can change \(P\).
