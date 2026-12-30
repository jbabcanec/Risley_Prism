# Why two active wedges cannot draw some unequal excursions

[Exact implementation](obstruction.py) · [Tests](obstruction_test.py) · [Synthetic data](obstruction_examples.py)

Assume the calibrated December coupled Snell model with three physical slots, a single finite interval of constant signed motor rates, and arbitrary camera translation. The image is a finite unordered set \(P\) at symmetric Euclidean Hausdorff tolerance \(e\) mm. No winding or endpoint information is supplied. An active slot has nonzero wedge slope and index above one, even if its rate is zero. An index-one slot may be flattened because both flight segments are in air with unchanged momentum.

**Criterion.** A long excursion forces both kicks to be large. A visit near the middle then forces the two directions to nearly cancel. Between two such visits, either the relative phase crosses alignment and produces another long excursion, or the entire excursion stays short. At most two intermediate excursions can be explained by cutting the scan at its endpoints. The algorithm proves a minimum of three when it finds three or more separated intermediate excursions and a separate three-active witness is verified. A failed exclusion gives no count.

## Optical inequalities

All decimals in this argument are rational. Use the [extent lemma](../window_inverse_2026_12_22/extent.md) for the initial transverse momentum bound .05, the slope and index caps .325 and 1.55, and the two successive kick bounds \(U=.188,V=.207\). In optical order,
\(q_i=q_{i-1}+b_i u_i\), with unit directions \(u_i\) and \(0<b_i\le U,V\) respectively. The three air axial momentum lower bounds are .998, .971, \(Z=.895\). The corresponding transverse caps are .05, .238, .445. The axial bounds hold in glass with the same incoming transverse momentum too.

The initial position has norm below 7.37 by the componentwise launch bounds \(5+6\tan(2^\circ)\). Before active entrances one and two, flight can cover at most 18 and 36 axial mm. The positions therefore have norms below 8.3 and 16.2. At an entrance position \(p\), write \(H=\sqrt{n^2-|q|^2}\), \(I=H-r u\cdot q\) for slope \(r\). The exit position is \(p+q(3+r u\cdot p)/I\). The lower bounds on \(I\) are .981 and .893, so exit norms are below 8.6 and 18.5. Their axial shifts from nominal are at most 3 and 6.1, since each shift equals the slope vector dotted with exit position.

Let \(T\le239\) be total nominal axial flight, \(F\) its sum of actual positive axial lengths divided by the respective axial momenta, and \(F_i\) the same sum downstream of active exit \(i\). Glass accounts for at most \(6+9.1+3=18.1\) mm. Thus
\(-18.1(1-1/1.55)\le F-T\le239(1/Z-1)\).
Summing the flights exactly gives the translated spot
\[
 X=C+A u_1+B u_2+w,\quad A=b_1 F_1,\quad B=b_2 F_2,\quad
 C=p_{\rm start}+\text{translation}+q_0(T+10),\quad |w|=|q_0(F-T-10)|<1.
\]
For nominal remaining lengths \(20\le D_2\le D_1\le236\), \(D_2\le218\), downstream glass accounts for at most 12.1 and 3 mm. Hence
\[
 D_1-7.4\le F_1\le(D_1+3)/Z,\qquad
 D_2-7.2\le F_2\le(D_2+6.1)/Z.
\]
In particular \(A\le A_* =239U/Z,\ B\le B_*=224.1V/Z\).

At any reference instant \(h\), throughout the scan
\[
 b_1\ge .96 b_{1h},\qquad b_2\ge .78 b_{2h},\qquad
 b_2\ge .91 b_{2h}\quad\text{at alignment }u_1=u_2 .
\]
Indeed \(b=r(n^2-1)/(I+S)\) with \(S=\sqrt{I^2-(1+r^2)(n^2-1)}\) and \(d\log b/dI=-1/S\). Here \(S\) equals outgoing axial momentum minus \(r u\cdot q_{\rm out}\), bounded below by .893 and .750 respectively. These bounds hold between the compared values of \(I\) by monotonicity. The increases of \(I\) are at most \(2(.325)(.05)\) and \(d+2(.325)(.238)\), with \(d=.238^2/(2\cdot.971)\) bounding glass axial variation by difference of squares. At alignment the second increase is at most \(d+.325(.10+.04U)\) since \(u_2\cdot q_1\ge-.05+.96 b_{1h}\) there. Divide each increase bound by the respective lower bound on \(S\) and bound \(\exp(-x)\) below by \(1-x\) or \(1-x+x^2/2-x^3/6\). The code checks these constants over the rationals.

## Computing the thresholds from the image

Center coordinates at the bounding-box midpoint and let \(s\) be the larger coordinate half-span. Require \(s>R_1+e\) to exclude zero or one active slot by the extent lemma. Every point \(p\) satisfies \(|p-C|\le M=A_*+B_*+1+e\) under a two-active hypothesis. To bound \(|C|\), suppose it is at least \(t\). For any selected points with positive denominators, put \(z_p=p/(M^2-|p|^2-t^2)\). Then \(2(-C)\cdot z_p\le1\). If their convex hull contains a centered disk of radius \(\rho>0\), then \(|C|\le1/(2\rho)\). Use the closest supporting edge. Start with \(t=0\) and tighten the unconditional bound whenever the conditional bound is at most \(t\). Denote the resulting upper bound by \(L\).

Some hit has \(A_h+B_h\ge H_0=s-e-1\) by the two extreme points and the triangle inequality. Set \(a=H_0-B_*, b=H_0-A_*\) and require both positive. Then \(A_h\ge a,B_h\ge b\), so \(D_1,D_2\ge D=\max(20,Zb/V-6.1)\). The flight and kick ratios give
\[
 f=.96 Z(D-7.4)/(D+3),\qquad g=.78 Z(D-7.2)/(D+6.1),\qquad g_a=91g/78.
\]
Thus \(A\ge f A_h,B\ge g B_h\) with \(g_a\) replacing \(g\) at alignment. Every alignment satisfies
\[
 |X-C|\ge R_+=fa+g_a b+\min(f,g_a)(H_0-a-b)-1.
\]

Choose a core radius \(r_0\). In any radius-\(e\) disk centered at \(|p|\le r_0\), the relative angle \(\delta\) satisfies
\[
 1+\cos\delta\le\mu=2\left(\frac{L+r_0+e+1}{fa+gb}\right)^2
\]
by \(|Au_1+Bu_2|\ge(A+B)|\cos(\delta/2)|\). Require \(\mu<2\) and \(r_0+e+L<R_+\). Between two such visits without alignment the same cosine bound holds throughout. Indeed the lifted relative angle is affine and stays in a single open turn, within which this sublevel set is an interval. On that interval,
\[
 d_b=\max(V-.96Za/239,U-.78Zb/224.1)\ge |b_1-b_2|,
 \qquad |q_2|\le .05+\sqrt{d_b^2+2UV\mu}.
\]
Use \(z=.971\) if the squared momentum bound plus \(.971^2\) is below 1, otherwise \(z=Z\). All downstream axial momenta are at least \(z\). Put \(A'=A_*Z/z,B'=B_*Z/z\). The law of cosines gives
\[
 |X-C|\le R_-=1+\sqrt{\max(A'-gb,B'-fa)^2+2A'B'\mu}.
\]

## Counting without tracing the curve

Form the union of closed radius-\(e\) disks centered at points with \(|p|>r_0\). For each connected component take \(h\) equal to the largest radius of its **centers**. Count the components satisfying
\[
 \max(R_-+L+e,r_0+2e)<h<R_+-L-e .
\]
A hit of a farthest center's disk must occur outside all core disks, and farther than \(R_-\) from \(C\). The time set outside the closed core disks is relatively open. Each connected interval of it maps into one outer component by continuity and the scan-to-image condition. Distinct components are disjoint compact sets, with even tangent disks joined. No alignment can occur on this interval by the upper threshold, or in the core by construction. If both ends meet core disks the bound \(R_-\) contradicts the far hit. Thus each counted component requires an interval reaching a scan endpoint outside the core, and there are at most two. This uses both Hausdorff directions and allows unlimited winding. Missing observations in the interior cannot simply be discarded.

## Reproduction

Run `python -m unittest research.full18.direct_inverse_2026_12_22.obstruction_test` at the repository root. The generator uses 16,385 samples of the coupled model over 97% of one common period, adds independent bounded coordinate perturbations of at most .01 mm and quantizes at .02 mm. Neither time nor order reaches the lower test. At tolerance .25 mm, three supplied three-active designs give the following deterministic results.

| Motor parameter | Trapped components | Total outer components | Certified symmetric error below, mm |
|---|---:|---:|---:|
| 6 | 6 | 13 | .135 |
| 8 | 8 | 17 | .130 |
| 10 | 10 | 20 | .159 |

Shortening the same generator to 80% of a period at motor parameter 8 leaves 6 trapped components out of 14. The full continuous three-active witness has certified error below .116 mm.

**An open family of images.** If a three-active trace is within \(u<e\) of \(P\) and all lower counts are excluded at \(e\), then every nonempty compact image \(Q\) with \(d_H(P,Q)\le(e-u)/2\) has minimum three at tolerance \((e+u)/2\). Both statements follow by the triangle inequality, without rerunning component detection on \(Q\). For these four examples one may take \(u=.16\), giving perturbation radius .045 mm and tolerance .205 mm. In addition every lower-count trace is more than .09 mm from the continuous three-active witness itself, or more than .134 mm for the 80% example.

Each entire cloud is inside a 93.1 mm disk. A separate interval check proves that a two-active scanner can draw circles through radius 93.6 mm by common rotation and continuous variation of the two equal slopes. These exclusions use geometry beyond the enclosing radius. They prove minimum active count for the given tolerance and prior with supplied upper witnesses. They do not identify the original hardware, prove blind witness discovery, or resolve unknown magnification.
