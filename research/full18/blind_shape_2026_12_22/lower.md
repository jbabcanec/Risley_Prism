# Excluding one or two active wedges from an unordered shape

[Implementation](lower.py) · [Tests](test_lower.py) · [Independent radial obstruction](radial.md)

Let \(P\) be a nonempty finite point set in calibrated screen coordinates. Let \(S\) be the complete spot image of a centered, normally launched scanner over a full shared motor cycle. We ask for symmetric Euclidean Hausdorff distance \(d_H(S,P)\le e\). An active wedge has nonzero face slope and refractive index greater than one. A stationary active wedge still counts. We allow any placement of inactive elements in the December coupled model. The claim requires the known optical origin. Cropping the scan, moving the origin, allowing tilt or giving only a one-sided fit changes the problem.

## Why a mirror must exist

For any orthogonal transformation \(U\) of the transverse plane, the exact spot map obeys

\[
 F(Uu_1,Uu_2,Uu_3)=U F(u_1,u_2,u_3).
\]

Here \(u_i\) are instantaneous face slope vectors. In the [coupled ray recursion](../realizability_2026_12_22/engine/bounds.py), scalar quantities depend on dot products and lengths. All vector updates combine position, direction and face slope with scalar coefficients. Centered normal launch starts with two zero vectors. Thus induction proves equivariance under reflections as well as rotations. A flat plate has no preferred direction. At index one the kick vanishes and the two flights combine to straight propagation over the fixed total axial distance, independent of the face angle wherever travel is valid.

* With zero or one active wedge, the screen radius is constant. A nonstationary full cycle traces a circle. A stationary scanner gives a single point.
* For two active wedges write their angles as \(\phi_i(t)=\alpha_i+2\pi k_i t\) in normalized time, with integers \(k_i\) of either sign, possibly zero. Equal winding numbers produce rigid rotation or a stationary point. Otherwise the relative phase covers a full turn, so there is a time \(t_0\) when both angles agree modulo \(2\pi\). Reflection about this common line sends both slopes at \(t_0+s\) to the slopes at \(t_0-s\). The two time parameters may be taken modulo one because both active phases close. Equivariance gives the same reflection on the screen. This includes the case of one stationary wedge.

Consequently every image with at most two active wedges has some reflection symmetry through the origin. For every isometry \(U\) preserving \(S\),

\[
 d_H(P,UP) \le d_H(P,S)+d_H(US,UP)\le 2e .
\]

This estimate also handles uneven sample density and missing positions as long as the two-sided error bound is satisfied.

## Smallest candidate count

For at most one active wedge, the spread of the observed radii cannot exceed \(2e\), by the reverse triangle inequality. The implementation checks strict failure by integer squaring with sign tests. It also checks for a pair farther apart than \(2e\) and a missing antipode of one of the pair, meaning no observation lies within \(2e\) of its negative. The pair rules out a stationary point. The missing antipode rules out a circle. The extra antipode search is partial. Failure to exclude does not certify a circle fit.

## Exact test for a possible mirror at tolerance

Coordinates and \(R=2e\) are scaled to integers. The final result is invariant under permutation and repetitions of the input points. Use two rational charts

\[
 (c,s)=\sigma\frac{(1-t^2,2t)}{1+t^2},
 \qquad -1\le t\le1,\qquad \sigma\in\{1,-1\}.
\]

These cover every reflection \(H(x,y)=(cx+sy,sx-cy)\). The chart angle is twice the axis angle. The mirror condition \(d_H(P,HP)\le R\) is equivalent to every \(p\in P\) having some \(q\in P\) with \(\|Hp-q\|\le R\), because \(H\) is an involutive isometry.

For \(p=(x,y)\), \(q=(a,b)\), put \(z=\|p\|^2+\|q\|^2-R^2\). The pair condition is

\[
 A t^2+2Bt+C\le 0,\qquad
 A=z+2\sigma(xa-yb),\quad
 B=-2\sigma(xb+ya),\quad
 C=z-2\sigma(xa-yb).
\]

Multiplication by \(1+t^2>0\) introduces no extraneous solutions. The sweep starts at \(t=-1\). If a point \(p\) has no partner at the current parameter, all its pair polynomials are positive there. The next possible parameter is the least root strictly to its right, among all those polynomials, including tangencies and the chart endpoint. No root through \(+1\) proves exclusion on the rest of the chart. Otherwise restart at the root itself. At a parameter where every point has a partner the mirror test passes. Since each pair contributes at most two isolated roots, each chart takes at most \(2|P|^2+1\) parameter checks. An identically zero pair satisfies its constraint everywhere.

Roots are represented by \((a+\sigma\sqrt{b})/d\), using \(d>0\), \(b\ge0\). Comparing two roots reduces to the sign of \(u+v\sqrt{b}+w\sqrt{c}\). First find the sign of \(u+v\sqrt{b}\) by comparing magnitudes only when terms have opposite sign. If the \(w\sqrt c\) term opposes it, compare squared magnitudes, again reducing to a one-radical sign. No tolerance is needed to recognize equalities.

The search uses a spatial grid. For a rational approximation to \(t\) within \(1/M\), the reflected spot moves by at most \(2\|p\|/M\) since the chart has derivative norm \(2/(1+t^2)\). Choosing \(M>2\max\|p\|/\max(1,R)\) makes the nearest nine bins of width \(2\max(1,R)\) sufficient. Candidate pairs are checked at the exact algebraic parameter. Search can choose the most restrictive of several witnesses.

An exclusion proof stores only the chosen point indices on the two charts and a binding to the problem. The verifier recomputes all roots for each witness, independently of the spatial grid. It discards only partners whose radial difference already exceeds \(R\), using exact integer bounds. At each step the witness must exclude the current parameter and advance strictly. Both charts must terminate in exclusion.

The mirror decision is exact for the stated necessary condition. A mirror is insufficient to establish feasibility with two wedges. The [annular test](radial.md) can additionally reject symmetric patterns. Conversely, a lower bound of three and a separately verified three-wedge path establish a minimum count of three under the model.

~~~python
from research.full18.blind_shape_2026_12_22 import lower

cloud = [(0, 0), (1, 0), (1, 2)]
proof = lower.exclude(cloud, ".4", 2)
assert proof and lower.verify(cloud[::-1], ".4", 2, proof)
~~~
