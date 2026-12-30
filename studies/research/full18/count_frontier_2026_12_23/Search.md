# From a drawing to a closed two-prism program

## Fixed hardware and controllable radius

Use the [December optical ranges](../proof_search_2026_12_03/TARGET.md) and the exact transmitted branch. Slot one is flat air. Slots two and three have index 1.55 and wedge tangents 0.30 and 0.32222 respectively. Each nominal thickness is 3 mm, both gaps are 4 mm, the final screen is 200 mm downstream and the beam is centered and axial. A single translation of the camera is permitted. The speed ceiling is 3.5 turns per second. These are design parameters, shared across the twelve runs.

Use an integer \(N\) ticks per mean turn. Both prisms rotate forward close to opposite orientations. In turns, for mean progress \(s\), set
\[
 \theta_2=s-1/4+u(Ns)/(5N),\qquad
 \theta_3=s+1/4-u(Ns)/(5N).
\]
Here \(u\) is a smoothed periodic interpolation of integers \(j_i\), with adjacent differences at most one including the last-to-first seam. A period has an integral number of turns. The two rates stay in \([0.8,1.2]\) of their common mean. In the centered model, simultaneous rotation rotates the entire spot. Thus one coordinate chooses a bearing and the differential rotation controls a mostly radial displacement. Near cancellation the radius changes rapidly with this second coordinate. No paraxial approximation is required, and exact cancellation is unnecessary.

## A finite graph that selects the waveform

At vertex \((i\bmod N,j)\) compute the coupled spot for \(s=i/N,\ u=j\). Keep states inside a buffered neighborhood of the target. From a state the next phase is \(i+1\bmod N\) and the integer control can change by \(-1,0,1\). Negative offsets are intentional. No winding limit is needed. For fixed registration and finite control range there are \(V=N(2J+1)\) states and at most \(3V\) edges.

**Exact graph criterion.** A closed walk inside the permitted graph visits a representative for every target if and only if a single strongly connected component with a directed cycle has a representative for each target. Necessity follows by walking between any two visited vertices in either order. For sufficiency visit the representatives consecutively by directed paths and close the tour. With a nonempty target and one distinct representative, use a nontrivial cycle. This can be checked by a linear graph traversal plus the cost of collecting the target labels. It is exact for the specified finite graph. Buffering and gridding are separate issues.

The implemented planner uses the component containing the all-zero control cycle. It computes costs in both directions to this cycle, chooses a state close to an uncovered point, and follows the two cost maps to form an excursion. Repeating until covered and waiting at zero control between excursions produces a closed walk. Inserting the wait is safe because the entire zero-control cycle passed the filter. Each additional excursion covers at least one uncovered point. The current weighted search has finite iteration and extraction budgets. It can fail to propose a solution. Independent replay accepts or rejects the output.

[program.py](program.py) reads only original, unadjusted calibrated coordinates and the supplied allowances through [atlas.py](atlas.py). It uses no published count, motor ratio, order, timestamps or earlier fitted settings. All twelve field commands were independently regenerated from those inputs. A near-axis pixel provides the camera registration when the origin cycle fails the planning buffer. Only T1 used this option, at its original zero-based point index 2296. The grid for proposals uses a pitch-dependent distance transform and direct nearest-neighbor queries near the boundary. Neither floating-point search nor any support heuristic can turn a failed trial into an impossibility certificate.

## A continuous certificate from the integer commands

Extend the knot values periodically and linearly to \(g\). They are 1-Lipschitz per tick. With a kernel radius \(w\) in ticks use
\[
 u(x)=\int_{-1}^1g(x-wv)\frac{15}{16}(1-v^2)^2\,dv .
\]
This is at least twice continuously differentiable, periodic and 1-Lipschitz. The derivative controls the motor speed. At \(w=1/64\) every point assigned to its nearest knot \(i\) has \(|u(x)-j_i|\le 1/2+1/64=33/64\). The whole time cell is nonempty and these cells cover the scan. A larger \(w=1/2\) also works. If \(U\) has this even kernel density, \(\mathbb E|x-i-wU|\) is convex on \([-1/2,1/2]\) in \(x-i\). At either endpoint it equals \(1/2\) for \(0<w\le1/2\). This bounds \(|u(x)-j_i|\) by \(1/2\). The simpler small-kernel argument is used in the Lean motion proof.

For each distinct \(j\), [certify.py](certify.py) encloses all relative rays using the project's outward integer interval tracer at 80 bits. The phase box half-width is \(33/(64\cdot5N)\) turns. The strict tracer checks both Snell radicands, incidence, axial output and traversal at every stage. The first slot is optically inert. Removing the common rotation preserves the scalar guards and rotates the output by the same amount. This is valid because the beam is centered and vertical.

Let \(p_j\) be a dyadic midpoint of the relative spot enclosure and \(a_j\) the outward radius about it. The common phase changes by at most \(\pi/N\) radians within a cell. Each actual spot in the cell is within \(a_j+\|p_j\|\pi/N\) of the exactly rotated midpoint. The integer calculation adds sine and cosine interval widths times \(\|p_j\|\) and two grid units for the last truncation. Take the maximum pad over visited phase-control pairs. Equal pairs can share an enclosure even if their neighbors in time differ.

Let \(B\) be those representative points. Every time is near a representative and every representative corresponds to at least one time. The two-way error between \(B\) and the true trace is at most the pad. The checker asks a tree for one match per point in each direction, then checks every proposed distance using exact integer squared distances and an upper square root. The tree need not find a truly nearest point to produce a sound upper bound. Add the pad and two grid units for the input conversion. Test \(400H_{\rm upper}^2\le R^2\) with rational arithmetic. Malformed controls, reversal, a bad seam, unsafe rays or excess error fail replay.

The two-active command files and the triple-active files from the earlier experiment represent different optical models. The two-active commands use fixed equal means and avoid changes of direction. At a mean of \(f\) turns per second, the maximum acceleration is bounded by \(2N f^2\,15/(80w)\) turns per second squared. For \(N=4096,w=1/2\) this gives \(3072 f^2\). A lower mean speed reduces this demand quadratically and lengthens the cycle inversely. Nothing here measures aperture losses, torque, tracking error or intensity.

## A broader search without enumerating all edge subsets

The earlier [finite-menu proof](../robust_replication_2026_12_23/Count.md) reduces unrestricted duration with a prescribed integer vector of mean turns \(h\) to a finite directed phase grid. The grid is modulo \(5M\) with moves \(d\) satisfying \(|d_i-5h_i|\le |h_i|\). The earlier argument enumerated all subsets of edges. The following replacement requires at most polynomially many linear feasibility calls as a function of graph size.

Given the allowed vertices and a set of acceptable vertices for each target, form a matrix \(A\) whose rows impose vertex flow balance and the signed drift constraints
\[
 \sum_a x_a(d_{ai}-5h_i)=0.
\]
A feasible support must be weakly connected and carry nonnegative flow solving \(Ax=0\), strictly positive on all its edges. It must visit at least one representative for every target. Work separately on each weak component. Reject components missing a target. Within each surviving component:

1. If all edges can be positive, finish. Otherwise determine which edges \(a\) permit \(Ax=0,\ x\ge0,\ x_a\ge1\).
2. Remove all edges failing this test and split again into weak components. Repeat on each.
3. An accepted rational flow can be scaled to integers and repeated to make the number of edges divisible by \(M\). Its Euler circuit has the required total advances and integral duration.

Every valid circuit survives the pruning in its component. Conversely, if every edge passes the individual test then the sum of those rational solutions is strictly positive on the whole component. Weak connectivity and flow balance give an Euler tour. A split requires rechecking, because two disconnected circulations with opposite drift could have balanced each other previously. Each unsuccessful nonempty component that recurses loses at least one edge. There are no more than \(O(E^2)\) individual feasibility calls over the entire search. Integer multiplicities can be kept compressed. Printing a full tour can be far more expensive.

[support.py](support.py) implements the pruning with exact rational phase-I simplex and a positive-certificate replay. The implementation has no polynomial simplex pivot bound. The oracle-call count permits a polynomial-time linear programming subroutine in principle. [test_support.py](test_support.py) includes comparison with brute-force subset enumeration and a disconnected drift trap.

**Unknown common hardware.** For the theoretical positive-gap search there is also a way to avoid enumerating arbitrary vertex validity and hit patterns. Fix a placement, grid and one mean vector from the prescribed menu. Use a common finite-dimensional vector of static hardware plus translation. Include a shared pair for the sine and cosine of the grid angle, fixed as the first positive primitive step of \(5M\) equal divisions. Select it by imposing \(z^{5M}=1\), positive imaginary part, and maximal real part among such roots. The last comparison uses one additional universally quantified complex variable. This selects the intended root for every integer \(M\ge1\).

Each vertex-validity or vertex-to-target hit predicate has only a fixed number of local algebraic ray variables, which can be eliminated separately. Grid powers have degree \(O(M)\) and coefficient bit size polynomial in \(M\). Use a sign-invariant decomposition for the union of the resulting polynomials in the common static variables. Include lower-dimensional cells. On each cell all the allowed vertices and hit lists are constant. Run the graph algorithm once per cell. Fixed-dimensional real algebraic decomposition and polynomial-time linear programming thus give a theoretical polynomial bound in the **numerical grid size**, the input bit length and the menu size for fixed optical dimension. This uses the same fixed-dimension principle as the [constant-rate compiler](../window_inverse_2026_12_22/compiler.md). It does not imply polynomial dependence on the bit length of inverse slack or mean turns.

The grid-to-continuum transfer and strict-travel perturbation still require positive slack. The sign decomposition has not been implemented here. The cheap polar construction is a direct sufficient test that succeeds on the archived images. It supplies no global negative conclusion if it fails. There is no universal practical runtime claim.
