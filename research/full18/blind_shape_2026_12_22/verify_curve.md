# Certifying a recovered scanner from an unordered pattern

[Verifier](verify_curve.py) · [Unit tests](test_verify_curve.py) · [Acceleration bound](../geometric_2026_12_22/pathproof.md) · [Interval ray kernel](../realizability_2026_12_22/engine/bounds.py)

Let \(P\) be a nonempty finite set of planar locations in mm. Each location can be supplied as exact rational or decimal text. Python floats have the meaning of their shortest decimal representation. The set has no traversal order, implied edges, brightness weights or timestamps. Multiple copies of the same location are ignored.

For a proposed 18-vector \(x\) in the December model, let \(C=\{F_x(t):0\le t\le T\}\). A proof requires \(T>0\) and \(T\nu_i\in\mathbb Z\) for all three motor rates. The proposed period can be a multiple of a smaller period. The verifier checks the prior, all continuous transmission and forward-travel conditions, and the following Euclidean bounds.

\[
 d(C,P)=\max_{0\le t\le T}\min_{p\in P}\|F_x(t)-p\|_2 \le e,\qquad
 d(P,C)=\max_{p\in P}\min_{0\le t\le T}\|p-F_x(t)\|_2 \le e .
\]

The first bound rules out stray arcs between the observed spots. The second ensures the scanner reaches every spot within tolerance. Their maximum is the symmetric Hausdorff distance. The proof supplies a feasible scanner. Minimal wedge count requires a separate lower bound or a restriction on the model.

Even a perfect circle of radius \(R\) paired with \(n\) uniformly spaced samples of itself has nonzero Hausdorff error \(2R\sin(\pi/(2n))\), attained midway between adjacent samples. The finite-set tolerance must account for sampling gaps. If a separate argument bounds the distance from the true target to \(P\) by \(b\), the recovered curve is within \(e+b\) of that target. For example a known bound on pixel quantization may be added in this way when its assumptions are satisfied.

## Continuous enclosures

The checker uses integer arithmetic with one coordinate unit \(1/S=2^{-88}\) mm. It rounds the cloud coordinates down and charges a Euclidean rounding radius of 2 units whenever any cloud coordinate needs rounding. Strict directed ray evaluation at a rational time encloses each coordinate of the physical spot. Take the integer midpoint of its enclosing interval, rounded down, and the ceiling of the Euclidean radius needed to reach every corner of that rectangle.

On an arc of duration \(h\), let \(p,q\) be the rounded endpoints with error radii \(a,b\) in these units. The scanner-specific acceleration bound \(M\) from the coupled ray recursion gives

\[
 \|S F_x(t_0+sh) - (p+s(q-p))\|_2
 \le \max(a,b)+\lceil M h^2/8\rceil,\qquad 0\le s\le1.
\]

Here \(M\) already includes the factor \(S\). Project the interpolation remainder onto the direction of the error and apply the scalar second derivative bound. The input rounding radius added to this estimate gives \(w\). Every distance to a cloud location changes by at most \(w\) when replacing the true objects by this chord and the rounded cloud, using the same chord parameter for the physical spot.

The acceleration recursion can prove strict travel simultaneously for all phases. Otherwise the verifier checks strict ray enclosures over the actual time interval. If the global acceleration estimate is unavailable, a valid interval ray rectangle gives a substitute enclosure. The maximum distance from any point of that rectangle to any point on the chord is attained at a corner and an endpoint by convexity. Inconclusive intervals are subdivided. Phase closure makes the last endpoint identical to the first.

## Both distances on a chord

Let \(z=q-p\), \(A=z\cdot z\), \(B_i=z\cdot(P_i-p)\), and \(D_i=\|P_i-p\|_2^2\) for rounded cloud locations \(P_i\). Then

\[
 f_i(s)=\|p+sz-P_i\|_2^2=A s^2-2 B_i s +D_i .
\]

**Cloud to trajectory.** The minimum of \(f_i\) on \([0,1]\) occurs at \(B_i/A\) clipped to this interval, with a constant distance if \(A=0\). At that parameter the physical spot is within the ceiling of the square root plus \(w\). Every cloud location needs at least one verified arc. The checker retains its best available bound.

**Trajectory to cloud.** The maximum of \(\min_i f_i(s)\) on \([0,1]\) can occur at either endpoint or where the lowest affine function \(-2B_i s+D_i\) changes. On each such piece the squared distance is convex. The verifier sorts by increasing \(B_i\), discards higher parallel lines, and builds the lower envelope by comparing successive intersections with integer products. A newly inserted line removes a preceding one if the intervening breakpoint would be no later than the preceding breakpoint. All possible maxima are evaluated with exact rational arithmetic and the distance is rounded up. Adding \(w\) gives a bound along the entire physical arc.

A grid indexes candidate locations in the chord bounding rectangle expanded by \(\lfloor eS\rfloor+w\). Exact projection also discards candidates whose distance from the chord exceeds this radius. Any omitted location can only increase the computed trajectory-to-cloud upper bound when removed. The reverse test still requires an explicit witness for every location. For \(k\) candidates the envelope takes \(O(k\log k)\) integer operations. In dense regions a chord may need all the locations.

The initial mesh aims to limit the curvature cost to one sixteenth of the allowance. Unresolved forward arcs are bisected. A second pass refines only the arcs that could still witness a missing reverse location without undoing the accepted forward bounds. The limits are 100,000 visited intervals and depth 18. Failure to certify, including resource exhaustion, is inconclusive.

## Replay

~~~python
from research.full18.blind_shape_2026_12_22 import verify_curve

proof = verify_curve.certify(points, eps, x, period)
if proof is not None:
    assert verify_curve.verify(points, eps, x, period, proof)
~~~

Use the field order in [engine.proof.FIELDS](../realizability_2026_12_22/engine/proof.py). The period is measured in seconds and rates in turns per second. The JSON-compatible evidence stores both bounds and their maximum as rational strings in mm. Replay reconstructs every bound, including strict ray checks, and requires an exact match to the complete evidence. It needs only the Python standard library.

~~~powershell
python -B -S -m unittest research.full18.blind_shape_2026_12_22.test_verify_curve -v
~~~
