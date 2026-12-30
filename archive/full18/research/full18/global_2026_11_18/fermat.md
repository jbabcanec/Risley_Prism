# Eliminating both launch angles with a convex optical path problem

Fix the twelve mechanical optical coordinates (three ordered speeds, wedges, initial phases and indices), the two distances \(g,d\), and the transverse source \(b\). One exact screen spot determines **at most one incident beam direction over the entire angle prior**. A seven-segment convex problem produces a candidate even outside the transmitted domain. Its rational dual gives exclusions across unknown mechanical parameters and the entire four-dimensional geometry prior. No estimate of the two launch angles enters the construction.

## One spot

Use the six interface planes of [the coupled model](../theory/physical_vector_inverse.md), in physical order. Write their equations \(a_j\cdot x=h_j\) with axial coefficient one. Their normals are \((0,0,1)\) at flat entries and \((-u_x,-u_y,1)\) at tilted exits. The endpoints are \(x_0=(b,0)\) and \(x_7=(y,15+2g+d)\). The ordered segment indices \(m_i\) are \(1,n_1,1,n_2,1,n_3,1\). Consider the value

\[
 V=\min_{x_1,\ldots,x_6}\sum_{i=0}^6 m_i\|x_{i+1}-x_i\|_2,\qquad a_j\cdot x_j=h_j.
 \tag{1}
\]

This is a second-order cone program. A finite trial path exists at every stack, and a bound on its objective bounds every vertex's distance from the source. Consequently a minimizer exists. Consecutive vertices may coincide. The first segment always has length at least 6.

For each segment choose a momentum \(p_i\) in the closed ball \(\|p_i\|\le m_i\), with \(p_j-p_{j-1}=\lambda_j a_j\) at interface \(j\). Then

\[
 D=p_6\cdot x_7-p_0\cdot x_0-\sum_{j=1}^6\lambda_jh_j
   =\sum_{i=0}^6 p_i\cdot (x_{i+1}-x_i)\ \le V .
 \tag{2}
\]

At any minimizer the convex first-order conditions supply these momenta with equality. The norm has a nonempty subdifferential at zero, and the objective is finite and continuous on the full vertex space, so the affine restriction creates no qualification issue. For each nonzero segment the optimal \(p_i\) is its unit direction times \(m_i\). Tangential continuity in (2) is exactly Snell's law at a plane. A physical transmitted trace is therefore a global minimizer. To infer a physical ray from (1), check the original traversal, root signs and native angle bounds. Unrestricted minimization can also return a path touching a plane intersection or taking a wrong-way segment.

The minimizing **launch** \(q=p_0\) is unique even then. The midpoint of two minimizing paths is feasible. Equality in the triangle inequality for the sum implies equality separately on the first segment, so the two initial vectors point the same way. Both have axial displacement 6, which makes the vectors identical. Write this single-valued map as \(q=\Lambda(b,g,d,\text{optics};y)\). With exact data, evaluate it at **one** timestamp and check that ray against the original physical graph at **all** timestamps. This gives an exact alternative inverse on sixteen coordinates on every strict physical stratum. It is an alternative to the existing elimination of the two source offsets. The two reductions cannot simply be subtracted from the dimension twice.

## Hard-error stability across all launch angles

For two minimizing paths in the same stack, let \(v_i,v_i'\) denote the segment vectors and \(p_i,p_i'\) optimal momenta. Including zero segments, expansion and \(\|p_i\|,\|p_i'\|\le m_i\) give

\[
 (p_i-p_i')\cdot(v_i-v_i')\ \ge\
 \frac{\|v_i\|+\|v_i'\|}{2m_i}\|p_i-p_i'\|^2 .
\]

Sum over the seven segments. Every internal term vanishes since vertex differences are tangential and momentum jumps are normal. If \(x=\|q-q'\|\), \(w=\|p_6-p_6'\|\), \(B=\|b-b'\|\), \(E=\|y-y'\|\), and both screen endpoints are at distance at least \(L\) from the last exit plane, this yields

\[
 6x^2+Lw^2\le Bx+Ew.
 \tag{3}
\]

At fixed spot \(x\le B/6\). At fixed source \(x\le\sqrt{E/3}\) since \(w\le2\). For \(L>0\), completing the square gives \(x\le E/(2\sqrt{6L})\) at fixed source. These inequalities also apply when the path to the nominal reading is nonphysical. For coordinate error \(\epsilon\), take \(E=\sqrt2\epsilon\) between nominal and true spots. The exact distance from an endpoint to the last exit plane is \(|d-u_3\cdot y|/\sqrt{1+\|u_3\|^2}\). For example, a hard-error spot square contained in the radius-9 disk gives \(L>44\) over the full distance and wedge priors. Then launch displacement due to spot error alone is at most \(\epsilon/\sqrt{528}\) at fixed source and mechanics. It is a Euclidean bound on direction cosines. Native angles follow from \(\beta_j=\operatorname{atan2}(q_j,q_z)\).

## A rational certificate for a single spot

Supply any six transverse trial hits, an initial dual momentum and six scalar normal jumps. Lift each hit to its plane. If necessary contract all momenta and jumps by a common factor so each ball constraint holds. An upper bound \(U\) on the trial length and the dual value \(D\) certify \(0\le V-D\le G=U-D\). At an optimal path the first segment alone costs at least \(6\|q-p_0\|^2/2\) in this gap. Thus the whole-prior launch for the *nominal* spot lies in a ball about \(p_0\) of radius \(\sqrt{G/3}\). Add the appropriate bound from (3) for noisy data. An inaccurate numerical proposal gives a larger certified set.

The verifier can also prove the nominal minimizer strictly physical. For a minimizing segment of length \(\ell>0\) let its unit direction be \(s\) and its dual proxy \(w=p_i/m_i\). The segment gap is at least \(m_i\ell\|s-w\|^2/2\). Its displacement differs from \(\ell w\) by at most \(\sqrt{2UG/m_i}\), since \(m_i\ge1\) implies \(\ell\le U\). This displacement inequality includes zero-length segments. Starting at the known source, intersect the line in direction \(w\) with the next plane. If the current location has uncertainty radius \(r\) about \(x\) and \(a\cdot w>0\), the next radius is bounded by

\[
 \frac{\|a\|}{a\cdot w}\big(r+\sqrt{2UG/m_i}\big).
\]

Indeed the error passes through the projection \(I-wa^T/(a\cdot w)\), of norm \(\|w\|\|a\|/(a\cdot w)\). A positive \((h-a\cdot x)/\|a\|-r\) lower-bounds the segment length. That length lower bound and the gap bound certify the optimizing momentum's axial sign and its normal signs at both bounding planes. Applying this at every segment proves existence and strict traversal for that reading. A certificate for one spot concerns one timestamp.

## Cross-sample exclusion over unknown hardware

The first segment has exact length \(6/q_z\). For **any** compatible physical system and any dual certificate valid at sample \(k\),

\[
        (p_{0k}+(G_k/6)e_z)\cdot q\ \ge\ 1 .
 \tag{4}
\]

The positive unit launch \(q\) is the same at every sample. If a convex combination of the cap normals on the left has squared norm strictly below one, no such beam exists. This uses all three momentum components and needs no angle estimate or beam grid. For fixed cap normals, a strictly excluding combination of at most four suffices whenever the cap inequalities themselves admit no unit vector: the closest point of their convex hull separates the hull from the open unit ball if its norm is at least one. If the hull enters the open ball, use Carathéodory's theorem and, for rational normals, approximate its convex weights by rational weights while preserving strictness. Ignoring the native angle prior here gives a safe outer test.

**Why corners cover continuous unknown geometry.** At fixed indices and slopes the value \(V\) is jointly convex in \(b,g,d,y\). Interpolate two endpoint and plane-offset vectors and their minimizing vertices. The interpolated path is feasible because the plane heights and endpoints depend affinely on these variables. Convexity of segment norms bounds its length. \(D\) in (2) is affine in the same variables for a fixed dual. Thus \(V-D\) at any point of a polytope is bounded by the corresponding convex combination of its corner upper bounds, even if each corner uses a different trial path. For several samples one may use the *same* barycentric weights for the common geometry. Independent screen errors cost at most \(2\sqrt2\epsilon\) per gap by moving the last primal endpoint and using the unit dual ball there. A box of all four geometry coordinates requires only sixteen corners for this bound.

**Varying mechanics.** The rational verifier also permits \(\|\Delta u_j\|\le du,\ |\Delta n_j|\le dn,\ |\Delta g|\le dg,\ |\Delta d|\le dd\). At a corner keep proposed transverse vertices and lift them to the actual planes. Height changes cost at most \(j\,dg+\|x_{xy}\|du\) at tilted exit \(j+1\), \(j\,dg\) at its entrance, and \(2dg+dd\) at the screen. Add the two endpoint changes to each nominal segment norm and use the upper index. Use the same proposed initial momentum and scalar jumps on the perturbed normals. Transverse dual drift is at most \(\sum|\lambda_j|du\) over tilted planes passed. The axial dual coordinates stay fixed. A single common contraction, using upper momentum norms and lower indices, puts every dual in its ball. Formula (2) then gives a uniform lower bound using the terminal transverse drift times \(\|y\|\), the terminal axial momentum times the screen height error, and the absolute normal jumps times their plane-height errors. Equations (1)–(4) now cover the entire specified optical region. The initial dual momentum after this contraction is independent of geometry when the same index and slope error bounds are used. An upper gap may replace the actual gap in (4) because \(q_z>0\).

There is a qualitative completeness statement for the launch-consistency test. On the full compact parameter box and any bounded set of screen endpoints, an axis-vertex trial path gives a common upper action bound. Minimizing vertices are therefore uniformly bounded. For varying planes and endpoints, lifting a previous minimizer's transverse vertices gives the upper semicontinuity bound; compact limits of minimizers give the lower bound. Uniqueness of the initial momentum and first length at least 6 then give continuity of \(\Lambda\), including at nonphysical configurations. On a compact class where the exact nominal launch directions are inconsistent at every point, sufficiently small boxes and sufficiently accurate primal and dual proposals eventually exclude everything for zero measurement error. At a point use two differing unit launch directions: their midpoint is strictly inside the unit ball. Vanishing proposal and box error preserve this strict cap witness on a neighborhood. Compactness supplies a finite cover. This argument gives neither a practical cell count nor exclusion when a common nonphysical launch survives, and positive noise still requires an actual strict cap margin.

## Positive noise without a Cartesian product of sample alternatives

Fix the same sixteen non-beam coordinates and allow a closed screen square \(Y_k\) at each time. The set

\[
 A_k=\{\Lambda_\perp(\xi;y):y\in Y_k\}
\]

is compact. It can include launches of nonphysical minimizing paths. Every physical explanation requires one transverse launch in **all** of the \(A_k\). Subdivide each \(Y_k\) independently into smaller squares. For each tile, evaluate a primal and dual at its center, add the noise displacement from (3) for its halfwidth, and enclose the two transverse coordinates in a rectangle. A sample is represented by the **union** of its rectangles. Testing the intersection of these unions preserves the quantifiers: different samples may choose different tiles, but must use the same beam.

The [rectangle checker](launch_cover.py) uses only rational endpoints. With \(M\) rectangles across all samples, it takes \(O(M^2\log M)\) time and \(O(M)\) additional space. If an intersection exists, it occurs at the left edge of one of the rectangles: choose one containing rectangle from each sample and take the largest left edge. At each such abscissa, sweep the vertical intervals for coverage by every sample, counting distinct samples and retaining contacts at endpoints. This proves the test and avoids enumerating tuples of one tile per observation.

This gives finite exclusion at **fixed positive noise** whenever \(\bigcap_k A_k=\varnothing\). Take tiles of coordinate halfwidth \(h\) and center proofs with launch error at most \(e\). At fixed source, the worst-case additional launch error is \(w(h)=\sqrt{\sqrt2 h/3}\), or the linear bound in (3) wherever a last-flight lower bound is available. Every retained rectangle point is within \(\sqrt2(e+w(h))+e\) of a point in the exact transverse set for that sample, since the tile center itself has a minimizing launch. Small gaps can be achieved by accurate primal and dual proposals, including at plane contact; rational approximations followed by a common dual contraction suffice for rational planes. If successively finer intersections stayed nonempty, compactness would give a limit belonging to all \(A_k\), a contradiction. One can compute as many sample boxes as needed, retaining disconnected angular alternatives. This is completeness for angular inconsistency at fixed mechanics and source. A surviving nonphysical minimizer or multiple compatible optical stacks require the original physical checks. No full-prior timing bound follows.

## What the executable establishes

The replay reads only samples 0 and 150, their clock values and their hard rounding allowance \(1/2{,}000{,}000\) from the archived six-decimal coupled record. At a deliberately chosen competing stack, both nominal spots separately admit a strict physical ray from \(b=0\) inside the original launch-angle bounds. The two single-spot angular enclosures each have native radius under \(0.000007\) degrees at those fixed mechanics and source. Across timestamps the required launch directions disagree.

The finite class proof uses reference speeds \((1/2,-1,2)\) Hz, zero phases, signed wedge slopes \((3/10,3/10,1/20)\), indices \((7/4,7/4,29/20)\), \(g=7,d=100\). At the two times 0 and 7.5 s the orientations are exact coordinate-axis directions. Allow slope-vector displacement \(1/5000\) independently at each prism and sample, absolute index changes \(1/12500\), and changes of both distances \(1/1250\). This includes positive-width neighborhoods in all twelve native optical coordinates: for instance, independent speed changes up to \(1/100000\) Hz and changes of both native wedge and phase angles up to \(1/1000\) degree fit, since \(\sec^2(18^\circ)<10/9\), \(\pi<22/7\), and \(\|e(\alpha)-e(\beta)\|\le|\alpha-\beta|\) in radians. All source offsets and all launch angles range over their original priors. Four source squares and their corners certify the exclusion using equal weights on the two caps. The largest squared norm is below 0.993. This class demonstrates a strictly positive-volume exclusion by a separate optical mechanism. It gives no claim of complete recovery or additional volume disjoint from the speed filter.

Run from the repository root:

~~~powershell
python -B research/full18/global_2026_11_18/fermat_check.py
~~~

The replay uses only the standard library and exact rational arithmetic with square-root bounds. The optional `--generate` flag proposes replacement witnesses with SciPy and writes them after successful replay. The controls cover exact axial propagation, contact between the screen and the last exit at the endpoint, and a deliberately poor dual.

### Removing *both* distance restrictions

The [full-geometry verifier](fermat_geometry.py) extends the same exclusion to the entire \(b\in[-5,5]^2,\ g\in[2,15],\ d\in[50,200]\) rectangle. The optical slope and index widths, both observed samples, and the hard error are unchanged. At each of the sixteen corners of a geometry box the verifier bounds each nonnegative segment defect directly. For nominal dual momentum \(p\), shared contraction \(D\), transverse dual drift \(E\), fixed transverse segment \(r\), and uncertain axial length \(z\in[z_-,z_+]\), a bound on the defect is the maximum at the two endpoints of

\[
 (n+dn)\sqrt{\|r\|^2+z^2}
 -\big(p_\perp\cdot r+p_z z-E\|r\|\big)/D .
\]

The expression is convex in \(z\). This keeps the same axial coordinate on both sides of the optical-action inequality. Bounding the two sides independently had left unresolved geometry near a plane intersection. A smooth cone-barrier calculation supplied improved trial paths there; the verifier accepts only exact rational upper bounds. Summing the segment defects, adding the endpoint noise allowance, and applying the geometry-corner theorem proves all points of each accepted box share the exclusion.

The binary splits cover the original rectangle. Exact replay of the [saved evidence](fermat_geometry.json) gives **392 accepted boxes, zero unresolved**, and a rational upper bound of \(999967731/10^9<1\) on the largest squared norm used by (4). Thus the class is impossible with *any* beam or geometry in the original prior. Only times 0 and 7.5 enter the proof. Independently translating each reference speed by an integer multiple of \(2/15\) Hz leaves those two orientations identical. The original speed bounds contain respectively 53, 52 and 53 such centers, giving 146,068 distinct triples with the same positive-width exclusion, clipped at prior faces. The other 198 readings cannot restore a system already excluded by those two. The rest of optical space still needs coverage. Run the following command from the repository root.

~~~powershell
python -S -B research/full18/global_2026_11_18/fermat_geometry.py
~~~
