# Calibrated extent and when a third active wedge is necessary

[Bound and certificate](extent.py) · [Interval checks of reach](test_extent_family.py) · [Exact registration](translation.py)

Let \(r(P)\) be the radius of the smallest closed disk containing a nonempty finite image \(P\), in millimetres. Under the December prior every scan with at most \(k\) active wedges satisfies

\[
                   r(P)\le R_k+e
\]

if it reproduces the image at symmetric Hausdorff tolerance \(e\). The bound is independent of the camera translation, launch parameters, window length, relative phases and signed motor rates. The constants below are rounded **up**. The tests in the code use exact fractions.

| Active count ceiling | Universal upper bound on scan radius in mm | Radius reachable in mm, at least |
|---|---:|---:|
| 1 | 50.222 | 34 |
| 2 | 104.756 | 77 |
| 3 | 196.941 | 142 |

The two columns are bounds on the largest attainable enclosing radius. Their difference is unresolved. A target outside a bound rules out the entire corresponding count range. A target inside a bound can still be impossible. A large calibrated image with a verified three-active design and \(r(P)>104.756+e\) has **minimum three**. Artificially enlarging an uncalibrated drawing would change the design question.

## A common reference drift

Write \(q_0\) for incident transverse optical momentum. The two ±2° tilt caps imply \(\|q_0\|<0.05\). The wedge tangent satisfies \(r\le U=0.325\) and the index satisfies \(1\le n\le1.55=N\). The tilt bound follows using \(\pi<22/7\), \(\sin t\le t\), \(\cos t\ge1-t^2/2\). The slope bound follows from \(\tan^2(18^\circ)=1-2/\sqrt5\). Flatten any tilted index-one slot, preserving the spot and combining its two flight segments.

Let \(j\) count active kicks already applied. Take
\[
 M=(0.05,0.238,0.445,0.6935),\quad Z=(0.998,0.971,0.895,0.720),
 \quad C=(1.051,1.157,1.390).
\]
We prove \(\|q-q_0\|\le M_j-M_0\), \(\|q\|\le M_j\) and air axial momentum at least \(Z_j\). At the next active kick \(j=0,1,2\), the incident scalar \(I=\sqrt{n^2-\|q\|^2}-a\cdot q\) with \(\|a\|\le U\) exceeds

\[
 \frac{n+1}{2C_j}+\frac{(1+U^2)C_j(n-1)}{2}.
\]

Indeed move \(U M_j\) to the right in the lower bound for the square root and square. It suffices to check \(n=1,N\) since \(\sqrt{n^2-M_j^2}\) is concave on this interval and the right side is affine. These and the remaining comparisons are performed over the rationals in **radius**.

For \(D=I^2-(1+\|a\|^2)(n^2-1)\) this gives \(D>0\) and \(I+\sqrt D\ge(n+1)/C_j\) by the quadratic formula. The kick \(a(n^2-1)/(I+\sqrt D)\) has norm bounded by \(U C_j(N-1)\), strictly less than \(M_{j+1}-M_j\). Subtracting the kick scalar from the incoming glass axial momentum leaves a positive value since \(Z_j>C_j(N-1)\). The unit air momentum identity and \(M_{j+1}^2+Z_{j+1}^2<1\) complete the induction.

In any medium of index at most \(n_*\), with axial momentum \(H\), the transverse displacement per axial millimetre differs from the **same vector** \(q_0\) by at most

\[
 B(j,n_*)=\frac{M_j-M_0}{Z_j}+M_0\max(1/Z_j-1,1-1/n_*).
\]

This follows by adding and subtracting \(q_0/H\), using \(Z_j\le H\le n_*\). At physical slot \(i=1,2,3\) the glass flight precedes the kick and the air flight follows it. Both lengths along the axis are positive and sum to exactly \(3+G_i\), even when the exit plane is tilted. Hence one can use their maximum drift error. The common disk center is the entrance spot plus \(q_0\) times the total nominal axial flight, plus the camera translation. It is independent of the phases. An upper bound for the radius is therefore

\[
 R_k=\sum_{i=1}^3 L_i\max\big\{B(\min(k,i-1),N),B(\min(k,i),1)\big\},
 \qquad L=(18,18,203).
\]

The target-to-curve inequality adds \(e\). Failing the radius test is equivalent to failure of the exact finite registration question for a translated singleton at \(R_k+e\). The bounded implementation can decline to evaluate a costly disk intersection. It excludes a count only after proof.

## Whole intervals of minimum counts

Fix \(k\) active wedges in the last \(k\) positions. Set index 1.54 there, leave other slots as air, choose a 190 mm screen distance, 6 mm gap and a centered axial source. For aligned wedge tangents independently in \([0,0.32]\), the strict interval trace in [test_extent_family.py](test_extent_family.py) verifies all travel and refraction guards in one box for each count. A common rotation preserves every guard by equivariance. At equal zero tangents the aligned spot is zero. At common tangent 0.32 the positive axial-plane transverse coordinates exceed 34, 77 and 142 mm respectively. By continuity every intermediate positive radius is achieved at some common positive tangent. One full co-rotation then draws that circle. No monotonicity assumption is needed.

Consequently for \(k=2,3\) and any radius \(r\) between \(R_{k-1}+2e\) (strictly above) and the corresponding guaranteed reach, **every** finite target of Hausdorff distance at most \(e\) to that circle has minimum \(k\). The upper bound is realized by the circle. The lower bound follows from \(r(P)\ge r-e>R_{k-1}+e\). Smaller circles can have several different active realizations. In particular any radius through 34 mm can be drawn with one, two or three active wedges. Absolute speed and historical count cannot be inferred from those shapes.

The separation also holds on open neighborhoods of noncircular motions. For any strictly valid scanner of count \(k>1\) with scan diameter above \(2R_{k-1}+4e\), a target within \(e\) has diameter above \(2R_{k-1}+2e\). Such a target needs at least \(k\) wedges. Strict margins persist under small perturbations of the scanner and of a target strictly inside tolerance. The same argument works for any realization, including a partial scan.

The interval tests additionally check a common free-window construction at all three counts. Distinct signed rates, nonzero beam slopes and nonzero source displacement are allowed. At \(e=1\) mm the certified two-active example spans more than 153 mm horizontally and the three-active example more than 284 mm, with two-sided certified errors below 0.392 and 0.663 mm. These are deterministic checks of the theorem with supplied witnesses. They are separate from blind discovery performance.
