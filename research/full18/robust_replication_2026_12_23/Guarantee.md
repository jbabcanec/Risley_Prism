# A single programmable three-prism design for connected drawings

**Result.** In the ideal coupled vector-Snell model below, the same three moving prisms can reproduce **every nonempty compact connected drawing inside the closed 8 mm radius disk**, to every positive symmetric Hausdorff tolerance. All three motors run forward, each within 20% of its own mean speed. The scan closes, with equal integer turns. Duration and waveform complexity are free. The input need not give a traversal, timestamps, angular speeds or a generating scanner.

For a nonempty finite cloud \(P\) in this disk and any \(e\ge0\), the following conditions are equivalent.

1. Some continuous beam trace, from any optical system, has symmetric Hausdorff error at most \(e\).
2. Join pairs of points of \(P\) separated by at most \(2e\). That graph is connected.
3. This fixed three-prism design has a closed, smooth, all-forward scan at error at most \(e\) under ideal real-valued control.

Thus the exact minimum error for this design is half the longest edge of a Euclidean minimum spanning tree, or zero for a singleton. This optimum is also a lower bound for every continuous, unblanked single spot. The digital implementation below reserves extra error for finite commands. The separate [count theorem](Count.md) addresses how many prisms are necessary. No uniqueness of a generating scanner follows.

## 1. Geometry and its formal verification

The distance is the greater of the two worst nearest-point distances between the target and the entire continuous trace. If the graph is disconnected, the closed \(e\)-balls of the distinct components form disjoint compact unions. The trace has to lie inside their union and meet each of them. Connectedness precludes this.

For a connected graph, traverse a spanning tree out and back, using straight chords. Every point of each chord is within \(e\) of one of its ends. Every target point is visited and convexity keeps the path in the disk. A singleton can be held. The smallest threshold for graph connectivity is the largest edge length of any minimum spanning tree, by replacing an edge across its cut if a smaller threshold sufficed.

For compact connected \(C\), take a finite \(\delta\)-net **in** \(C\). Its graph is connected at \(2\delta\) since \(C\) itself witnesses the two-way distance. The constructed polygon contains every net point and stays within \(\delta\) of the net. This gives error at most \(\delta\) to \(C\) in both directions, even for a connected set with no parametrization by a curve. If the supplied cloud is within a known distance \(\eta\) of the real image, add \(\eta\) to a verified cloud error by the triangle inequality.

[UniversalFit.lean](UniversalFit.lean) proves the geometric equivalence for a compact connected trace in any real normed space, including equality, as well as the polygon and compact waypoint statements. See the [26 checked theorem reports](UniversalFit.log). It also proves a separate finite-cover result on compact detectors. With observation noise at most \(\eta\) and model error at most \(\delta\), a uniform finite search with sufficiently accurate scores exists for any tolerance above \(\delta+2\eta\). The worst-case margin is sharp for unrestricted families. Compactness alone gives no practical way to build those covers. The rest of this note gives a direct construction for a specific optical design. The optics, interval implementation and motor proof are separate from the Lean theorems.

## 2. Optical design and equations

Use a centered axial beam and three consecutive flat-entry, tilted-exit prisms. Each is 3 mm thick on axis, with tangent \(8/25\) (about \(17.74^\circ\)) and index \(31/20\). Air gaps are 4 mm and the final detector offset is 200 mm from the nominal last exit. Use a single registration of the optical origin. All values lie within the [December prior](../proof_search_2026_12_03/TARGET.md). This construction assumes ideal interfaces without aperture clipping, a point source ray, exact calibration and programmable motors.

Write \(D(t)=((1-t^2)/(1+t^2),2t/(1+t^2))\) for a unit complex direction. Let

\[
 b=(1.745741,-1.559870,0),\quad z=(a,b'),\quad
 d=(a,b',-a-b'),\quad Q=[-0.1,0.1]^2 .
\]

Here \(b'\) denotes the second chart coordinate and each decimal is rational. In the frame before common rotation use the three face vectors \(u_i=(8/25)D(b_i)D(d_i)\), with complex multiplication. Denote the screen position by \(f(z)\).

For entry position \(p\) and transverse optical momentum \(q\), initially zero, compute the following for each face using its own \(u\) and its following gap \(G\).

\[
\begin{aligned}
H&=\sqrt{n^2-q\cdot q},\quad I=H-u\cdot q,\quad
D_* = I^2-(1+u\cdot u)(n^2-1),\\
k&=(n^2-1)/(I+\sqrt{D_*}),\quad q'=q+ku,\quad Z=H-k,\\
L&=H(3+u\cdot p)/I,\quad A=3+G-L,\qquad
p'=p+Lq/H+Aq'/Z .
\end{aligned}
\]

The glass momentum \((q,H)\) has norm \(n\). The outgoing momentum differs by \(k(u,-1)\), normal to the tilted plane. Imposing unit outgoing norm gives the displayed root, with outgoing normal dot product \(+\sqrt{D_*}\) against \((-u,1)\). The formula for \(L\) intersects the plane and \(A\) finishes the axial travel. This is exact refraction on the forward branch. Every simultaneous rotation \(s\) rotates the spot by \(R_s\), since all scalar factors use rotation-invariant products and the initial position and tilt vanish.

## 3. A verified inverse over a disk

[optics.py](optics.py) evaluates the equations. [certificate.py](certificate.py) encloses the map and its derivatives with integer endpoints in units of \(2^{-64}\). Products and reciprocals round outward, and integer square root encloses radicals. First derivatives use the chain rule on a \(32\times32\) covering of the entire chart, including boundaries. A second directional derivative check uses one box for the full chart and tangent components in \([-1,1]\). These are enclosures over continua.

Let \(J=Df\), let \(W\) have rows \((1,0),(0,1),(-1,-1)\), and use

\[
 B=10^{-6}\begin{pmatrix}-6613&-4816\\7631&-4782\end{pmatrix}.
\]

The following strict inequalities are checked before accepting a drive. Norms \(2\) and \(\infty\) mean Euclidean and maximum-coordinate norms.

| Quantity | Verified bound |
|---|---:|
| Each of \(H,I,D_*,Z,L,A\), in its own units | \(>0.85\) |
| \(\det J\) | \(>0\) |
| \(\Vert f(0)\Vert_2\) | \(<10^{-5}\) mm |
| \(\Vert f(z)\Vert_2^2\) on the boundary of \(Q\) | \(>64\) mm² |
| \(\Vert I_2-BJ\Vert_{\infty\to\infty}\) | \(<0.34\) |
| \(2\Vert WJ^{-1}\Vert_{2\to\infty}\) wherever \(\Vert f(z)\Vert_2\le8\) | \(<0.0222\) per mm |
| \(\Vert J\Vert_{\infty\to2}\) | \(<270\) mm |
| \(\Vert D^2f[v,v]\Vert_2\) for \(\Vert v\Vert_\infty\le1\) | \(<2800\) mm |

For the inverse bound, a box is skipped only if its **lower** squared screen radius exceeds 64. The inverse row norms use the adjugate divided by a positive determinant lower bound. The third row checks the sum of both coordinates. The forward estimate uses the sum of the two column norms.

The map \(z\mapsto z-Bf(z)\) is a contraction in difference on the convex square. Thus \(f(z)=f(w)\) forces \(z=w\). The intersection of \(f(Q)\) with the 8 mm disk is closed in that disk by compactness. It is relatively open there because no preimage is on the boundary and \(J\) is nonsingular. It contains \(f(0)\), so connectedness of the disk proves coverage. The inverse is smooth locally and unique throughout the disk. For any target \(y\) there, the iteration

\[
 z_{j+1}=\operatorname{clip}_Q(z_j-B(f(z_j)-y))
\]

converges from every point of \(Q\), since clipping is nonexpansive in the maximum norm and the true solution is a fixed point. No fit initialization or angular branch selection is needed.

## 4. Turning the drawing into motor angles

Use the common phase \(s\) in radians. Traverse the closed polygon \(Y(s)\) at at most \(0.9\) mm per radian, over an integral number of turns. There is no upper bound on duration. For smooth ideal control one can use the integral of a nonnegative smooth bump of unit integral on each edge, with all derivatives flat at the ends. Lengthen each interval until its maximum speed meets the bound and pad at the start point to a whole turn.

\[
 z(s)=f^{-1}(R_{-s}Y(s)),\qquad
 \theta_i(s)=s+2\arctan b_i+2\arctan (Wz(s))_i .
\]

The screen spot is exactly \(Y(s)\). The rotating target has speed at most \(8+0.9=8.9\). Each correction has derivative magnitude at most \(0.0222\cdot8.9=0.19758<0.2\). Thus all motors turn forward. Since the target and common phase close and the inverse is single-valued, every correction returns to its original value. At one mean turn per second, instantaneous speed stays below 1.2 turns per second, within the 3.5 ceiling. A common slowdown preserves the image. This proves the ideal theorem including exact threshold contact. Other motion families can have different minima.

## 5. Finite command files with continuous error bounds

[planner.py](planner.py) tests the graph with integer distances after clearing denominators. It uses a spatial grid of side \(e\). Each cell is a clique, and only cells within two indices per axis can neighbor each other. It never joins two cells without an actual edge. The planner does not optimize elapsed time.

[drive.py](drive.py) accepts a geometric allowance \(e\) and an implementation reserve \(r>0\), both in mm. To meet a prescribed total budget, choose them with \(e+r\) within it. The field runs also allow a subset of target points as waypoints, checking that every original point is within \(e\) of one. Chords of length at most \(2e\) stay within \(e\) of the original set. These two errors occupy opposite directions of the Hausdorff test, so their maximum is used.

* Divide a turn into \(n=\max(8,\lceil\sqrt{256/r}\rceil)\) steps of \(h=2\pi/n\) radians. Each edge gets at least its length times \(n/5.652\) steps, rounded up. This enforces \(0.9\) mm per radian because \(2\pi>6.28\). Pad to an integer number of turns.
* A numerical contraction proposes integer knots in units \(10^{-12}\). The verifier recomputes the exact schedule. It checks the square, all three lifted coordinate differences, the wraparound edge and a residual at every knot at most \(r/8\). Enclosures for the rotation use Machin's identity with alternating-series bounds for \(2\pi\) and Taylor remainder bounds after quadrant reduction.
* For the linear interpolant \(z_L\), the test enforces \(\Vert Wz_L'\Vert_\infty\le0.1\). On each step the vector \(f(z_L)-R_{-s}Y\) has second derivative norm at most \(2800(0.1)^2+8+2(0.9)<38\). Its deviation from chord interpolation is at most \(38h^2/8\), by applying the scalar interpolation error bound to every unit projection. This costs at most \(3r/4\). All corners occur at knots.
* Periodically smooth \(z_L\) by convolving with the probability density \(15(1-u^2)^2/16\) on \([-1,1]\), scaled to half-width \(w=\min(3/n,r/216)\). The smoothed coordinates remain in the square and retain the three derivative bounds by convexity. They move at most \(0.1w\) in maximum norm. Added screen error is at most \(27w\le r/8\). The formula in `angles` evaluates this convolution by integrating the change in slope around the nearest knot. No second knot lies inside that integration window. The motor commands are at least twice continuously differentiable.

Combining the three bounds gives two-way error at most \(e+r\). Every file carries the integer commands. The checker recomputes tighter bounds from the actual residuals. A numerical proposal can fail the test or exceed its knot budget. A failed proposal implies no impossibility result. The fixed precision compiler is separate from the arbitrary-precision existence theorem.

**Physical limits.** The certificate refers to the exact mathematical interpolant. A numerical preview or a motor controller introduces its own errors. These trials used stored publication masks and optical computation. No bench motor tracking, acceleration, torque, aperture, detector blur or calibration tolerances were measured. The solution can retrace strokes many times, so it does not recover brightness, timing, stroke order, the source apparatus or its actual ratio.
