# Exact radial structure and the shape of a full traversal

Research draft, 22 December 2026. The first result concerns **open and closed arcs with any real rates**. It uses a centered normal beam and two active wedges. The last result allows the full December hardware range, including a tilted or displaced beam, with bounded integer turn counts. The arguments use the ordered coupled vector Snell equations. No paraxial approximation is used.

## Metric and assumptions

For a prescribed polyline \(P\) and a continuous physical scanner arc \(C\), use a continuous, order-preserving traversal of each from start to finish. Either traversal may pause. Require the Euclidean distance between the paired positions to be at most \(\epsilon\) at every instant. This is the oriented continuous Fréchet test. Every optical travel sign must hold strictly throughout the scanner arc. The two traversals must both be onto. An arbitrarily long detour between two measured spots can fail this test.

A polygonal target joins successive supplied vertices by straight segments. All statements about measured traces below use that explicit interpolation, with the original screen origin, order and scale. No closing segment is added. The measurements alone do not establish the intervening beam trajectory.

## 1. Two active prisms have equal radial peaks and equal radial troughs

**Theorem.** Suppose the source is on axis with normal launch, and at most two of the three prisms have nonzero angular kicks. Use the [December ranges](../realizability_2026_12_22/regular/Regular_Clocks.pdf), with the third prism a parallel plate or index one. All prism positions in the stack are allowed. For two active prisms write \(\phi,\psi\) for the instantaneous angles of the first and second in optical order, in radians. The squared screen radius is a function strictly increasing in \(c=\cos(\psi-\phi)\). Thus at constant motor speeds every nonconstant radial trace has one common value for all interior maxima and one common value for all interior minima. This holds for arbitrary starting phases and relative rates. A single active prism or constant relative angle gives constant radius.

### Exact position formula

Use complex notation for transverse vectors. At the first active prism the ray is on axis. Its outgoing transverse momentum is \(p e^{i\phi}\), with \(p>0\). At entry into the second active prism its position is \(a e^{i\phi}\), where \(a\ge0\). Between the active exits there are at most two 15 mm gaps and one 3 mm parallel plate before entering the second active glass. Thus \(a\le33p/.971\), with the axial bound checked below.

Let \(r,n\) be the second active tangent and index. Set
\[
 H=\sqrt{n^2-p^2},\quad I=H-rpc,\quad
 S=\sqrt{I^2-(1+r^2)(n^2-1)},\quad
 k=\frac{n^2-1}{I+S},\quad b=rk,\quad z=H-k .
\]
The transverse position at the tilted exit is \(E e^{i\phi}\), and the outgoing momentum is \(p e^{i\phi}+b e^{i\psi}\), where
\[
 E=\frac{aH+3p}{I}.
\]
Let \(D\) be the total air separation downstream of the second exit, measured from the untilted vertex planes. It includes the final screen distance and is at least 20 mm. If there is another glass plate downstream put \(d_0=3\), \(H_0=\sqrt{n_0^2-1+z^2}\) for its thickness and axial momentum. Otherwise put \(d_0=0,n_0=1\). An index-one tilted prism acts as a parallel plate for position and direction wherever traversal is valid. Then
\[
 Y=\frac{D-rEc}{z}+\frac{d_0}{H_0},\qquad
 C=A e^{i\phi}+B e^{i\psi},\qquad
 A=E+pY,\quad B=bY .
\]
The term \(rEc\) is the actual exit displacement along the axis. The formula continues analytically even when an intermediate travel guard fails. The proof uses this continuation for bounds only.

### Uniform scalar bounds

Write \(U=.325>\tan18^\circ\). For a step with incoming transverse magnitude at most \(q\), the kick \(k\) is at most \(K(n-1)\) if
\[
 \sqrt{n^2-q^2}>
 \frac{n+1+(1+U^2)K^2(n-1)}{2K}+Uq .
\]
Indeed at \(K(n-1)\) the quadratic \((1+r^2)k^2-2Ik+n^2-1\) is negative for \(n>1\), so its smaller root is below the trial value. At index one the kick is zero. The left side is concave in \(n\), the right side affine, so check \(n=1,1.55\). Use \((q,K)=(0,1.051)\) and \((.188,1.157)\) for the two active prisms. The rational checks give
\[
 p<.188,\quad b<.207,\quad k<.637,\quad H>.971,\quad
 I>.909,\quad z>.895,\quad S>.750 .
\]
For these inequalities, the first air axial component is above .971, \(z\) is positive and \(z^2\ge1-(p+b)^2\). Also \(S=z-u\cdot q'\) for the second slope and outgoing momentum. We have \(H/I\le.971/.909\) and
\(E\le36p/.909<7.5\), using \(a\le33p/.971\).
Consequently \(zY\ge D-rE>17\), \(A,B>0\) for every \(c\in[-1,1]\).

### Derivative sign

Primes denote differentiation in \(c\). Implicit differentiation of the kick quadratic and direct differentiation of the exit formula give
\[
 k'=\frac{p b}{S},\quad E'=\frac{prE}{I},\quad
 Y'=-\frac{rEH}{Iz}+k'T,\qquad
 T=\frac{D-rEc}{z^2}+\frac{d_0 z}{H_0^3}\in[0,Y/z].
\]
Here \(H_0\ge z\). In \(A'\) the term \(E'\) cancels most of the negative flight derivative.
\[
 A'=-\frac{p b E}{Iz}+p k'T,\qquad
 B'=-\frac{b r E H}{Iz}+\frac{p r b}{S}Y+b k'T.
\]
Take the maximum of the positive and negative contributions in each row. Using \(A\ge E,\ A\ge pY,\ B=bY\) gives
\[
\begin{aligned}
 |A'|/A&\le \max\{p b/(Iz),p b/(S z)\},\\
 |A'|/B&\le \max\{p E/(I zY),p^2/(S z)\},\\
 |B'|/A&\le \max\{b r H/(I z),b r(1+k/z)/S\},\\
 |B'|/B&\le \max\{r E H/(I zY),p r/S+p b/(S z)\}.
\end{aligned}
\]
The sum of the four upper bounds is below .46. Hence
\[
 \frac12 (|C|^2)'= A B + A'(A+cB)+B'(B+cA)
 > .54 A B >0 .
\]
This proves strict monotonicity even if \(C\) vanishes at opposition. For nonzero relative speed, every interior radial extremum of a physically traversed arc therefore occurs at alignment or opposition. The continuation is used only to compare radii. Physical validity is still required at every point of the observed arc.

## 2. A lower bound without exposure times

Let \(f\) be the radius along the target polyline, or its negative. Choose a subarc with endpoints \(l,r\), an interior point \(i\) attaining its maximum on that subarc, and another point \(g\) anywhere on the target. Put
\[
 h=\frac12\min\{f(i)-f(l), f(i)-f(r), f(g)-f(i)\}.
\]
**Every admissible two-active centered fit requires \(\epsilon\ge h\).** If \(\epsilon<h\), the scanner must attain a maximum of the corresponding signed radius strictly inside the matched subarc, since the radius changes by at most the Euclidean error. That maximum is at most \(f(i)+\epsilon\), yet some scanner position has signed radius at least \(f(g)-\epsilon>f(i)+\epsilon\). This contradicts the theorem. Constant radius is already ruled out by the first two inequalities. Pauses in either parameter cause no gap in the argument.

A line segment has its largest radius at an endpoint and smallest radius at the orthogonal projection onto the segment, clipped to its endpoints. The [rational checker](closed_radial.py) inserts these minimum points between the vertices. It compares squared radii exactly, searches subarcs and rounds the resulting lower bounds down. Position \(2j\) is vertex \(j\) after the start-up exclusion. Position \(2j+1\) is the radial minimum point on edge \(j\).

| Archived polyline | Vertices | Sign of radius | Positions \(l,i,r,g\) | Necessary Euclidean error, rounded down |
|---|---:|---|---|---:|
| Limaçon | 128 | Positive | 151, 156, 231, 150 | 29.24 µm |
| Trifolium | 128 | Positive | 117, 146, 171, 38 | 38.69 µm |
| Rose \(1:-10\) | 704 | Negative | 276, 311, 350, 91 | 77.69 µm |
| Rose \(1:10\) | 703 | Negative | 1022, 1063, 1106, 113 | 59.00 µm |

These numbers apply to the [archived first copies after removing 16 start-up rows](../guarantee_2026_11_30/real_scans/README.md). Run the check from the Wedge root.

~~~powershell
python -B -S research/full18/geometric_2026_12_22/closed_radial.py
python -B -S -m research.full18.geometric_2026_12_22.closed_checks
~~~

The lower bounds exclude a 10 µm Euclidean fit in this subclass. They also exclude 10 µm **per coordinate**, since that would imply Euclidean error at most \(10\sqrt{2}\) µm. The bounds do not exclude a displaced or tilted source, a translated target, three active prisms, or a different interpolation of the measured positions. No assertion about the actual optical bench follows from the centered subclass alone.

## 3. Bounded turns follow from the target in the centered two-active class

Suppose now that **both paths are closed**, the scanner completes integer turns \(k_1,k_2\) in the two active slots, and the target polygon is matched for a single traversal. Its radius has maximum \(M\), minimum \(m\) and total variation \(V\). Write \(L\) for the polygon length, and suppose \(\Delta=M-m>4\epsilon\).

**Theorem.** Without supplying any motor ratio or upper limit on the number of turns, every feasible scanner in this class satisfies
\[
 1\le d=|k_2-k_1|\le\frac{V}{2(\Delta-4\epsilon)},\qquad
 |k_j|\le\frac32\left(\frac{L}{\tfrac34(M-\epsilon)-2\epsilon}+d\right)
 \quad(j=1,2).
\]

The true scanner radial range is at least \(\Delta-2\epsilon\), so \(d>0\). Over one complete traversal there are \(d\) full relative rotations. The target must follow the \(2d\) alternating extrema in cyclic order. Consecutive matched target radii differ by at least \(\Delta-4\epsilon\), which proves the first bound.

For the absolute turn counts consider each arc around alignment with relative angle within \(\pi/3\) of zero. Its duration as a fraction of the scan is \(1/(3d)\). The logarithmic derivative bounds from section 1 give
\[
 A(c)\ge e^{-.46/2} A(1)>\tfrac34 A(1),\qquad
 B(c)>\tfrac34 B(1)
\]
on these arcs since \(c\ge1/2\). The projection of the spot on **either** rotating unit vector is at least \((A+B)/2>3(M-\epsilon)/8\). Consecutive instants a half-turn of that motor apart have opposite unit vectors. Thus the matched polygon positions consume more than \(a=\tfrac34(M-\epsilon)-2\epsilon>0\) of length per pair. Summing over the disjoint alignment arcs, including an arc wrapping past the start by cyclic continuation, gives \(L\ge d\lfloor2|k_j|/(3d)\rfloor a\). This implies the displayed bound.

If \(m>\epsilon\), the oriented polygon's winding around the origin equals \(k_1\) or \(k_2\). Indeed the straight homotopy along the matching avoids zero. In the frame of the first rotor the complex factor is \(A(c)+B(c)e^{i\delta}\), \(\delta=\psi-\phi\). Its imaginary part has the sign of \(\sin\delta\), it is positive real at alignment, and at opposition it is real and nonzero. Consequently one positive relative rotation has winding zero or one, according as this latter real value is positive or negative. The common first rotation contributes \(k_1\). This can greatly shorten the integer search.

The turn caps are computed using algebraic numbers for rational input and can be rounded outward. The third, inactive rotor may be set to zero rate for a flat plate. An index-one tilted plate has the same transmitted path as a flat plate for every valid ray. Replacing it by a flat plate preserves all other interfaces and retains strictly positive plane-to-plane travel. In particular an unrestricted inactive speed need never be enumerated. The cap is a sufficient finite reduction for closed motor cycles. It does not cover a screen trace closing accidentally at two different motor configurations.

## 4. An exact test for arbitrary hardware at bounded integer turns

**Theorem.** Fix a finite list of integer turn triples, or allow every triple with \(\max_j |k_j|\le K\). The full December hardware feasibility question with continuous order-preserving Fréchet tolerance against a rational polygonal path is decidable exactly, including contact at the stated tolerance. All three wedges may be active, and the source offsets and launch slopes are unknown. For fixed model dimension this procedure has polynomial cost in the number of edges, the numerical value of \(1+K\) and the input bit length, with potentially very large exponents. In the two-active centered class, section 3 supplies such a cap when its conditions hold.

A signed triple prescribes the complete rotations over the scan. Arbitrary initial phases absorb a change of starting point on a closed trajectory, so an oriented closed polygon comparison can start at its first vertex. If a deadline is absent, any integer triple can be slowed enough to meet the common 3.5 Hz motor limit. Require a primitive nonzero triple by testing its integer gcd when that is the specified convention. The same method permits any connected subarc of this cycle by including its endpoints among the unknowns, imposing physical guards only between them. A cap on the integer triple is then an extra hypothesis. The section 3 deduction of a cap uses complete cycles.

### Parameterization and geometric constraints

Represent one turn by four consecutive rational quarter-circle charts. On a quarter use
\[
 z=i^j\frac{1+iu}{1-iu},\qquad j=0,1,2,3,\quad 0\le u\le1.
\]
The ordering is the order of \(t=j+u\in[0,4]\), with matching endpoints identified between charts. The orientation of wedge \(j\) is its initial slope vector multiplied as a complex number by \(z^{k_j}\). A negative exponent uses the conjugate. The powers give rational functions of degree \(O(1+K)\) with positive denominators. The parameter is a monotone change of the physical angle, permitted by the metric. It does not change relative motor rates.

Use the [positive Snell branch and strict flight equations](../realizability_2026_12_22/engine/algebraic.md). Keep each initial wedge as a two-vector satisfying the tangent cap, including zero. For a given \(t\), the local ray variables are fixed in number. The physical test, the screen point \(C(t)\) and any fixed number of screen inequalities can therefore be expressed in real algebraic formulas with a bounded number of variables. Require strict travel and transmission for every \(t\) on the arc. Once this holds, the screen map is continuous.

### One segment

For an oriented target segment from \(p\) to \(q\) define
\[
 I(t)=\{s\in[0,1]: |C(t)-p-s(q-p)|^2\le\epsilon^2\}.
\]
These are compact intervals when nonempty, including singleton intervals. Their endpoints \(\ell(t),h(t)\) vary continuously on an interval of nonempty fibers, by the quadratic formula and clipping to \([0,1]\). For \(p=q\) a nonempty fiber is simply \([0,1]\).

A subarc \([a,b]\) can match this entire segment exactly within the tolerance if and only if

1. \(a\le b\), \(0\in I(a)\) and \(1\in I(b)\).
2. For all \(a\le t\le u\le b\) there are \(s\in I(t)\) and \(v\in I(u)\) with \(s\le v\).

The second test includes \(t=u\), enforcing nonemptiness. Necessity follows from the order of traversal. For sufficiency the continuous nondecreasing function \(s(t)=\max_{a\le w\le t}\ell(w)\) starts at zero, stays below \(h(t)\) by the second test, and reaches some \(s(b)\). At \(b\) pause the scanner matching parameter and finish the remaining part of the segment. Convexity permits this final advance. This also proves the statement for \(a=b\). Thus no quantification over arbitrary functions is needed.

### A finite list of cut positions

Write \(p_0,\ldots,p_N\) for the vertices. Fix the hardware and let \(V_i=\{t:|C(t)-p_i|\le\epsilon\}\) on the physical scan interval. Each \(V_i\) is a finite union of closed intervals and points. Collect the start of each component of every \(V_i\) and both domain endpoints into one ordered list \(S\).

Any valid matching has nondecreasing cut times \(t_0,\ldots,t_N\) at its vertices. The first and last times are the endpoints. For interior \(i\), let \(l_i\) be the left end of the component containing \(t_i\). Keep the endpoints and replace interior times sequentially by
\[
 t'_i=\max\{t'_{i-1},l_i\}.
\]
Then \(t'_i\in S\), \(t'_i\le t_i\) and \([t'_i,t_i]\subset V_i\). The new arc from \(t'_i\) to \(t'_{i+1}\) can wait at \(p_i\) up to \(t_i\) if it reaches that time, follow the old match up to the new end, then finish the segment there by convexity. If \(t'_{i+1}<t_i\), the whole new arc can wait at \(p_i\) before advancing to \(p_{i+1}\) at its end. Thus all cuts can be taken from \(S\). Conversely the one-segment matches concatenate. Reachability on the layered graph with vertices \((i,t)\), \(t\in S\cap V_i\), and the one-segment tests as edges decides feasibility for these hardware parameters.

### One decomposition for all hardware

The number of vertices in the polygon must not become the number of independent real variables in the global decision. Eliminate the local quantifiers separately in each vertex and segment predicate. Each has a fixed number of real variables including the common hardware parameters and two free cut coordinates \(a,b\). Include the all-times physical predicate. Make a common sign-invariant cylindrical algebraic decomposition with the hardware variables first, followed by \(a,b\). Include all vertex tests in **both** \(a\) and \(b\), domain endpoint tests, \(a\le b\), and the one-segment predicates.

Over each hardware cell the vertex components in the \(a\) coordinate have fixed order, including simultaneous starts. Each candidate cut is a section, indexed for example by the left end of a specified vertex component. Over the section of a first cut, the second cut remains identifiable by its vertex and component index in the \(b\) coordinate. The extra subdivisions arising from the first cut do not change the identities of the vertex components. Coincident starts are identifiable since every vertex predicate is present. Hence all edges and the answer of the finite graph are constant on the hardware cell. Test one sample per cell, retaining lower-dimensional cells to account for equality and degeneracies.

There are \(O((1+K)^3)\) possible triples. For each triple the polynomial powers can be expanded with coefficients of polynomial bit length in \(1+K\). All local eliminations and the common decomposition operate in fixed dimension. Standard fixed-dimensional real quantifier elimination and cylindrical decomposition bounds apply, followed by polynomial graph reachability. See S. Basu, [Algorithms in Real Algebraic Geometry, Theorems 2.4 and 2.18](https://www.math.purdue.edu/~sbasu/raag_survey2011_final.pdf). The numerical dependence on the turn cap matters when that cap is supplied in binary. A tolerance left as an extra real parameter likewise gives a semialgebraic feasible set, whose finite lower endpoint is algebraic with an exact inclusion test.

This is a decision procedure in principle. The finite scalar checks in this directory verify the derivative inequalities and radial exclusions. They do not implement global real-algebraic decomposition or formally verify the general arguments.
