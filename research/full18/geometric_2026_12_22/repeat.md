# An exact decision for continuous periodic paths

[Checker](repeat.py) · [Tests and exact thresholds](test_repeat.py) · [Source of the archived positions](../guarantee_2026_11_30/real_scans/README.md)

Suppose the proposed path is continuous and periodic and the scan lasts at least one period. Its initial phase is arbitrary. The scan can contain many turns and can stop partway through a turn. It need not close at the last observation. The target \(\gamma:[0,n]\to\mathbb R^2\) linearly joins the given vertices in order. Use a continuous nondecreasing surjection onto each curve's parameter interval from a common parameter interval. Either side can pause. Require separation at most \(e\) everywhere in Euclidean distance or in the coordinate maximum norm.

**The test uses no optics and no observed times.** It decides existence in this class of continuous periodic paths in \(O(n^2)\) arithmetic operations with \(O(n)\) auxiliary entries. Shorter scans, nonperiodic trajectories, point-only constraints, unordered sets and alternative interpolations of the measured data have different feasible sets. A complete turn by just one motor need not complete a period of the spot.

## An overlap is necessary

Write the duration as \(mT+r\), where \(T>0\) is a period, \(m\ge1\) and \(0\le r<T\). When \(r=0\), the target endpoints must be within \(2e\) by the triangle inequality.

Otherwise consider scanner intervals \([0,r]\) and \([mT,mT+r]\). They trace identical paths. Cut the target at matched parameters \(a,b\) corresponding to \(r,mT\), choosing any preimages in case of pauses. Then \(0\le a\le b\le n\). The prefix \(\gamma|_{[0,a]}\) and suffix \(\gamma|_{[b,n]}\) admit an order-preserving continuous matching within \(2e\).

To see this even with pauses, restrict the two original matchings to these subintervals. Shift the second scanner parameter back by \(mT\). At a common scanner time the preimages on the two matching domains are closed intervals. Their product is a rectangle. Join its lower-left and upper-right corners. These diagonals are ordered coordinatewise with increasing scanner time. Their union is a continuous monotone path connecting the two domain starts to their ends. Indeed the intervals of coordinate sums of the diagonals cover the entire sum range, by following the two continuous nondecreasing time maps or taking the intermediate value of their difference along each line of fixed coordinate sum. Each sum selects a unique point of the ordered diagonals. Each coordinate varies by at most the change in sum. Composing with the original target parameters gives the claimed matching. Both target points lie within \(e\) of the same scanner position.

## Exact reachability with freely chosen cuts

Define the region of admissible pairs by
\[
 \mathcal F=\{(s,t):\|\gamma(s)-\gamma(t)\|\le2e\}.
\]
The test seeks a continuous coordinatewise nondecreasing path inside this region from \((0,b)\) to \((a,n)\). Edge \(i\) corresponds to parameters \([i,i+1]\). If \(a\) is on edge \(i\) and \(b\) on edge \(j\), then indices can be chosen with \(i\le j\). Only start edges meeting the ball around the first vertex and end edges meeting the ball around the last vertex are possible.

First ignore the order constraint \(a\le b\). Seed every free part of the left boundary. Sweep the cells in increasing row and column order. Each cell cuts \(\mathcal F\) in a convex set because the difference of the two positions is affine. The reachable part of each free boundary interval is a suffix of that interval. If any left point is reachable, all free top points are reachable. With only a bottom input, the top is clipped to parameters at least the earliest reachable bottom parameter. Exchange the two coordinates to obtain the rule for the right side. Straight segments in the convex cell realize all these transitions. A monotone path must enter through the left or bottom, so these rules are exhaustive. Closed intervals retain tangencies and shared vertices.

Let \(a_*\) be the first reachable exit on the top boundary. Reverse the vertices and perform the same sweep. Reversing the direction of each matching path and applying \((s,t)\mapsto(n-t,n-s)\) gives a bijection between the two problems. Thus, if the first reversed exit is \(u_*\), the **latest reachable** original start is \(b^*=n-u_*\). The diagonal is always available before enforcing the cut order.

**The two extrema are jointly attainable.** Choose a path \(P\) from \((0,b_1)\) to \((a_*,n)\) and a path \(Q\) from \((0,b^*)\) to \((a_2,n)\). Then \(b_1\le b^*\) and \(a_*\le a_2\). Parametrize each by \(r=s+t\). A constant sum along a monotone path fixes both coordinates, and each coordinate is 1-Lipschitz in the sum. At \(r=b^*\) the horizontal coordinate of \(P\) is at least that of \(Q\), which is zero. At \(r=n+a_*\) it is at most that of \(Q\), since the vertical coordinate of \(Q\) is at most \(n\). Both paths cover the intervening sums. By continuity they intersect. Follow \(Q\) to an intersection and \(P\) thereafter. This yields a monotone path from \((0,b^*)\) to \((a_*,n)\). Hence a matching with ordered cuts exists **if and only if \(a_*\le b^*\)**, even when both cuts lie in the same edge.

For example, consider the collinear path \(0\to-2\to4\). At \(e=1\) a cut at 2 on the last edge meets both endpoint tests. But a suffix starting there cannot match the prefix's excursion to \(-2\). In fact, when \(e<3/2\) the prefix must end beyond 1 to reach within \(2e\) of 4. The suffix would then remain beyond 1. At \(e=3/2\) both cuts may lie at 1. Hold the suffix there until the prefix reaches 1 and then hold the prefix while the suffix traverses to 4. The directions and interior points of the edges matter.

## Exact comparisons and cost

After scaling coordinates and \(2e\) to integers, Euclidean free intervals solve
\[
 A z^2-2Bz+C\le0,\qquad 0\le z\le1,\qquad
 A=\|d\|^2,\quad B=(p-u)\cdot d,\quad C=\|p-u\|^2-(2e)^2
\]
for fixed vertex \(p\) and segment \(u+zd\). For \(A>0\) both endpoints before clipping are \((B\pm\sqrt{B^2-AC})/A\). Along a given edge the denominator is constant. The checker compares numerators using sign checks before squaring, preserving exact equality. For the coordinate maximum norm, intersect the two linear intervals with a common positive integer denominator. A constant segment is either wholly free or absent.

If \(a_*\) lies on edge \(i\) and the reverse sweep exits on edge \(k\), its original start is on edge \(j=n-1-k\). For \(i<j\) the order is automatic. For \(i>j\) only a shared vertex with \(i=j+1\) can work, with both local exit parameters zero. For \(i=j\) the common denominator \(D\) is invariant under reversal. Write the two local exits as \((m-\sqrt{c})/D\) and \((h-\sqrt{f})/D\) in sweep order. In the original orientation the second cut is locally \(1-(h-\sqrt{f})/D\). The order test is \(m-\sqrt{c}\le D-h+\sqrt{f}\). Squaring only after checking signs makes the comparison exact even at equality.

Each sweep visits at most \(n^2\) cells and stores two rows. Reachable endpoints are selected from existing boundary endpoints. No nested radicals accumulate. The common scale has bit length at most the sum of input denominator lengths, and the integer tests have bounded degree, so bit cost is polynomial in the rational input size.

For compatibility with the saved exclusion counts, the receipt code uses a sparse variant when at most eight start edges are eligible. For each such edge \(j\), seed just its left interval and allow exit columns up to \(j\), skipping columns beyond the last eligible one. An exit before column \(j\) succeeds immediately. In column \(j\), an exit beyond the entire free start interval fails immediately. Otherwise, restrict the reversed sweep to starts and exits on edge \(n-1-j\). The intersection proof applies with both cuts confined to the same edge. These passes cover every ordered pair because any shared vertex admits a common edge choice. Above eight starts the code uses the two unrestricted sweeps. Either method is quadratic. The verifier replays the input digest and cell counts from scratch.

## A converse for a relaxed class

If the target endpoints are within \(2e\), move both to their midpoint by adding a linearly interpolated correction along the target. The result is closed and within \(e\), so it can serve as one period of an arbitrary continuous motion.

If a matching of the prefix and suffix exists with \(a\le b\), take the pointwise midpoint of their matched positions as the trajectory over time \([0,1]\). It is within \(e\) of either. Over \([1,2]\) follow the middle target piece from \(a\) to \(b\), adding the affine interpolation of the offsets needed to start at the last midpoint and end at the first. Both offsets have norm at most \(e\). Convexity gives the same bound in between, even for \(a=b\). Repeat the first segment on \([2,3]\). This is a valid scan of duration 3 and period 2. This construction imposes no Snell equations or motor limits.

## Measured polylines

The archived protocol takes the first copy of each trace and omits the first sixteen startup positions. No sampling step is used. The table bounds the best continuous error over **arbitrary periodic paths observed for at least one full period**, in micrometres. The checker excludes the lower endpoint and proves existence at the upper endpoint in this relaxed class. The lower bounds therefore apply to every periodic optical scan covering a full period. The upper endpoints need not be achievable by prisms.

| Trace | Vertices | Euclidean error (µm) | Maximum coordinate error (µm) |
|---|---:|---:|---:|
| Limaçon | 128 | (41.264, 41.265] | (29.658, 29.659] |
| Trifolium | 128 | (29.781, 29.782] | (22.556, 22.557] |
| Rose 1 to −10 | 704 | (55.197, 55.198] | (39.068, 39.069] |
| Rose 1 to 10 | 703 | (41.665, 41.666] | (32.817, 32.818] |

The bracket widths express resolution of the calculation on these particular digitized polylines. They say nothing about measurement precision. In particular, uncertainty in the measured vertices and interpolation between them may dominate these widths.

Run the exact checks from the Wedge root.

~~~powershell
python -B -S -m unittest research.full18.geometric_2026_12_22.test_repeat -v
~~~

Use **fits(points,eps)** for a Boolean decision. For valid inputs **reject(points,eps)** returns a replayable exclusion exactly when the decision is false, and **relaxed_fit(points,eps)** gives the reason for existence exactly when the decision is true. Use **verify(points,eps,cert)** for exclusion receipts. The allowance is in mm. All four functions take the optional keyword argument **metric="axis"** instead of the default **metric="euclidean"**. Existence applies only to the unrestricted continuous periodic class.
