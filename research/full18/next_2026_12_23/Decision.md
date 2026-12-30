# Exact contact with two programmable motors and unbounded duration

**Research result, 23 December 2026.** A finite decision procedure exists for the closed, absolutely continuous two-motor model below, with the original non-strict error test. The duration is unrestricted. A feasible drawing has a witness with a bounded number of turns. No error gap enters the bound. The number of operations in a fixed-dimensional real-algebraic implementation is polynomial in the input size for fixed mean directions and fixed optical complexity. This is a complexity result, with potentially very large constants.

[Source of the earlier gap model](../robust_replication_2026_12_23/Count.md) · [Exact affine implementation](loops.py) · [Lean selection and projection](Turn.lean) · [Lean sorting](Sort.lean)

## The precise decision

The finite nonempty target consists of calibrated rational points. Take an algebraic allowance \(e\ge 0\) given by a polynomial and isolating interval. Use one common translation, [the December hardware ranges](../proof_search_2026_12_03/TARGET.md), ideal coupled transmitted rays and strictly forward travel. Use symmetric Hausdorff error for the whole unblanked trajectory. One common hardware choice applies to all visits.

For each allowed slot pattern fix a finite menu of integer mean directions. In turns, a closed program with a chosen direction \(h\) is absolutely continuous on \([0,N]\), with **any** positive integer \(N\), arbitrary initial phases and
\[
 \theta_i(N)-\theta_i(0)=Nh_i,\qquad
 |\theta'_i-h_i|\le |h_i|/5\quad\text{almost everywhere}.
\]
A motor with zero mean stays fixed. Duration in seconds can be stretched to satisfy the 3.5 Hz ceiling. Speed discontinuities are permitted. A regularity or acceleration constraint would change the decision problem. The [field programs](README.md) have separate smoothed witnesses.

**Conclusion.** For at most two active slots, existence at error \(\le e\) is decidable exactly. Within a translated closed disk of radius 8 mm, if the three-slot menu includes \((1,1,1)\), the exact minimum in the convention \(1,2,3,\infty\) is also decidable. This includes a menu containing just equal forward means at each count. A minimum in this model concerns reproduction. The historical installed count can differ.

## 1. Reduce the clock to a scalar graph

Inactive index-one tilted slots can be flattened by straight flight, as in [the window analysis](../window_inverse_2026_12_22/theory.md). A stationary active slot keeps its freely chosen phase. Zero moving active slots give a point. One moving active slot visits its whole circle. Both cases use a real-algebraic predicate, requiring every ray to be admissible and covered and every point to be hit.

For two moving active slots write \(a,b\) for their nonzero signed means and \(p=1/5\). Use real lifts of the phases and define
\[
 s=\tfrac12(\theta_1/a+\theta_2/b),\qquad
 y=\tfrac12(\theta_1/a-\theta_2/b).
\]
Each normalized velocity is in \([1-p,1+p]\). The average clock increases at speed at least \(1-p\). The ratio of the absolute difference to the sum of these velocities is at most \(p\), by taking the opposite corners of that box. Thus \(y(s)\) is \(p\)-Lipschitz, and \(s\) advances by \(N\) with the **real** value of \(y\) returning to its start. Conversely any such graph gives a program by using \(s\) as time and setting
\[
 \theta_1=a(s+y),\qquad \theta_2=b(s-y).
\]
The velocities satisfy the original bands and have the prescribed totals. Integer shifts in either \(s\) or \(y\) preserve the optics. Repeat a closed program periodically and start at an integer value of \(s\). A different start does not change its image. No extremal speed or arbitrary time assignment to pixels is assumed.

## 2. Safety and one-turn relations

Temporarily fix the hardware, translation and a positive clearance \(\gamma\) for all strict ray guards. A feasible compact trajectory has a common positive clearance by continuity, including intermediate denominators. Non-strict guards stay non-strict. The safe set \(S\) in the two phase coordinates requires these guards and distance at most \(e\) from at least one target. The hit set \(H_i\subset S\) also requires distance at most \(e\) from target \(i\). These are closed and periodic. Fixed clearance is important here. At the end quantify the common positive clearance together with the hardware.

Let \(R(x,y)\) mean that a safe \(p\)-Lipschitz graph over one unit of \(s\) goes from \(x\) to \(y\). Store starts in \([0,1]\). The lifted window \([-1,2]\) contains every such graph. Translate both endpoints by the same integer for other starts.

Cylindrically decompose one turn into event times and open slabs, with the \(s\) coordinate first. On each slab every connected component of a safe vertical fiber is a closed interval with continuous endpoints, possibly a singleton. Its two endpoint functions have one-sided limits. Take those limits at the ends of the slab. Closedness includes these limiting intervals in the event fibers. A continuous section cannot change between separated components inside a slab. At an event it may switch only at a common endpoint height of consecutive sections, meaning a single height belonging to both limiting intervals. Extra vertical segments present solely at an event cannot be traversed instantaneously. All contacts, isolated points and the period seam are retained.

### One band

For a closed band with bounds \(L,U\) over \([r,t]\), the exact condition for a section is
\[
 L(u)-U(v)\le p|u-v|\qquad\text{for all }u,v.
\]
Necessity follows by comparing section values. The function \(\sup_u (L(u)-p|u-v|)\) lies between the bounds and is \(p\)-Lipschitz. The [Lean proof](Turn.lean) permits duplicate time indices. Prescribed endpoint heights can therefore be added as singleton constraints.

After testing the internal inequalities, the resulting relation is a **zone**
\[
 x\in I,\quad y\in J,\quad |x-y|\le p(t-r),
\]
where the cap at either end \(b\in\{r,t\}\) is
\[
 \left[\max_u(L(u)-p|u-b|),\quad
       \min_u(U(u)+p|u-b|)\right].
\]
Use the whole band for these extrema. End samples alone can miss an interior bottleneck.

### Many bands

For consecutive zones \((I,J,v)\) and \((K,L,w)\) with the last arguments denoting allowed changes, let \(M=J\cap K\). Discard an empty \(M\). Write \(M^{+d}=M+[-d,d]\). The composite is
\[
 ( I\cap M^{+v},\quad L\cap M^{+w},\quad v+w).
\]
The shared height must lie in the three intervals \(M,[x-v,x+v],[y-w,y+w]\). Pairwise overlap is equivalent to common intersection, including equality. This is also proved in [Turn.lean](Turn.lean). Union the alternatives and discard empty and duplicate zones at each slab.

There is no need to enumerate itineraries. For any prefix ending at \(t\), a lower or upper endpoint of its initial cap comes from a constituent cap at time \(u\), expanded by \(pu\). An endpoint of its final cap comes from such a cap expanded by \(p(t-u)\). Include the initial clipping interval in that catalogue. This follows by induction from the formula above. In the initial cap, expanding an already inherited final cap back toward the start can give a looser bound with a longer detour. It is redundant because the same source already constrains the initial cap by the direct distance. Equivalently, for a fixed itinerary put all caps at their actual times and apply the one-band selection theorem to that finite list, discarding infeasible lists. Every surviving endpoint is one of the direct expansions. With \(m\) constituent caps there are at most \(O(m^4)\) distinct zones per prefix. The width is fixed per prefix.

## 3. Why arbitrarily many turns reduce to one-turn loops

This is the step that removes both an unknown horizon and the need for a tolerance gap.

1. **Sort the lifts.** Split a closed \(N\)-turn graph into its \(N\) one-turn graphs \(y_j(s)\). At each \(s\), sort their real heights, retaining multiplicities. Every order statistic is \(p\)-Lipschitz since changing every entry by at most \(d\) changes each order statistic by at most \(d\). Its value is always one of the original safe values. The endpoint lists differ by a permutation, so **each sorted graph closes in one turn**. Every original hit lies on at least one such graph whose start is an original turn-boundary value. The [Lean proof](Sort.lean) chooses the rank of the last copy of a specified hit and handles ties.
2. **List possible loop starts.** The diagonal \(F=\{x:R(x,x)\}\) is the periodic union of the nonempty intervals \(D_j=I_j\cap J_j\) from the one-turn zones. Any two starts in the same interval communicate both ways. Divide their separation into steps of size at most \(p\). Each step is an allowed turn in that same zone.
3. **Connect intervals.** Build an undirected graph with one vertex per \(D_j\) in the unit window. For each pair compare lifts with the second interval shifted by \(-1,0,1\). Join overlapping lifts. For disjoint lifts join them if their nearest endpoints have an allowed transition **in both directions for that lift**. More distant translates cannot bridge a gap larger than \(p\).
4. **Label vertices.** Give \(D_j\) label \(i\) if some one-turn loop starting in \(D_j\) visits \(H_i\). Choose \(x\in D_j\) and a hit \((\tau,z)\in H_i\). Check the one-turn section from \(x\) through that hit back to \(x\) by splitting the slab at \(\tau\) and inserting the singleton gate \(z\). At an event use that event directly. Include \(\tau=0,1\).
5. **Accept exactly when one component has every label.** A component may use a different loop and start for each label. All loops and transitions must use the same hardware, clearance and translation.

**Proof of necessity for the graph test.** All sampled start heights of a closed tour lie in the lifted diagonal by sorting. Between their smallest and largest values, consider a gap \((c,d)\) of \(F\). The cyclic sequence crosses this gap both ways. For an upward crossing section \(Y\), take one-turn loops \(A,B\) at \(c,d\). The section \(\min(\max(Y,A),B)\) is safe and \(p\)-Lipschitz, and goes from \(c\) to \(d\). At each time it selects an existing safe value. It works even when the two loops cross in the interior. A downward crossing gives the reciprocal transition. Consequently every such gap is joined. Overlaps account for the rest of the finite interval union between the two extremes. Projecting back to interval vertices puts all required labels in one component.

**Sufficiency and duration.** Choose a root height. For each label take a simple graph path to its interval, walk inside the intervals, use the indicated forward transitions, execute the hit loop, then use reciprocal transitions to return to the very same real height. Lift the whole route along the path, translating by integer amounts as required. Each return is a new forward traversal in time. Concatenate these excursions. If the graph has \(V\ge1\) vertices and there are \(n\) targets, the result uses at most \(12nV\) turns. Each leg crosses at most \(V-1\) edges and needs at most five steps inside each of at most \(V\) unit-window intervals. The hit costs one turn. No timing bound on the original witness was needed.

## 4. Effective real-algebraic decision

A phase angle is represented by a point on the unit circle together with a bounded lift chart. Subdivide at quadrants. In each chart, order is algebraic. Addition uses multiplication of unit complex numbers and a finite carry test at the chart seam. Division by five chooses the fifth root with the specified lift. Thus comparisons of the bounded linear forms of angles above use polynomial relations. Heights are **not** treated as real algebraic numbers of turns. In particular this argument uses no algebraicity of an inverse tangent in turns. Optical phases use integer circle powers and the [guarded Snell graph](../window_inverse_2026_12_22/compiler.md). This is where the finite mean menu matters.

For clarity about the polynomial bound, use sign-invariant cylindrical decomposition with the hardware, registration and clearance first. All variable counts in each of the following stages are fixed.

* Produce the safe stacks and their event and band descriptions over each base cell. Ordered root functions can be named by their defining polynomials and derivative signs, refining for coincidences. Use one-sided closure to specify limiting endpoints. The number and description size of cells are polynomial for fixed dimension.
* Using only a constant number of copies of such functions at a time, test each band's internal pair inequality, name its two caps by extremum formulas and compare all potentially shifted endpoints. Apply fixed-dimensional elimination and refine the base using the resulting sign tests. Use the zone catalogue bound in Section 2. The discrete sweeps use these comparisons and introduce no itinerary-sized block of real variables.
* Over the same base determine diagonal intervals and the finite edge tests. For each label and each named vertex, run a separate calculation with extra parameters \(x,\tau,z\) for one hit only. The split at \(\tau\) and singleton endpoints give the same fixed-depth construction. Project each successful cell back to the base. Refine together by all these projected tests **before** checking components. This keeps a single common design and avoids one simultaneous real variable per target.
* Enumerate base cells and permitted menus. Accept if any base cell passes. The same cells specify the feasible hardware region. A real-algebraic sample and the envelope construction give a mathematical witness.

This argument uses the fixed-dimension polynomial bounds for real-algebraic sign decompositions and elimination, with a fixed number of decomposition stages. If mean integers vary, the polynomial bound counts their **magnitudes** through the circle powers. There is no asserted polynomial dependence on the binary length of unrestricted winding ratios. The full symbolic optical compiler and the complexity argument have not been formalized in Lean.

## 5. Minimum through three in the registered disk

If the graph on target points at distance at most \(2e\) is disconnected, no continuous unblanked spot can cover it within \(e\). For connected data inside a translated closed disk of radius 8 mm, the prior [three-prism construction](../robust_replication_2026_12_23/Guarantee.md) works with equal means, including equality for finite targets. Test one, then two as above. Only if both fail is the minimum three. The disk premise itself is a two-variable real-algebraic feasibility test. This use of the three-prism construction assumes free registration and the stated physical menu. Outside its guaranteed region the first two decisions remain valid, and a failed pair leaves the third decision open.

## 6. Executable scope

[loops.py](loops.py) accepts periodic, piecewise-affine safe bands and arbitrary moving piecewise-affine hit intervals with rational data. Include every relevant lift in the window, and split the safe bands wherever components meet, separate or change slope. The input format and [tests](test_loops.py) give examples. It returns actual lifted knots or a negative decision for that representation. Affine bands permit straight sections between any compatible endpoints. For an interior hit, the code eliminates the two slab endpoints by interval intersection, then intersects the two start constraints. The remaining upper and lower bounds on the hit height are affine in its time. It solves every pairwise inequality on the closed time interval exactly. Even a singleton hit time is retained.

The separate [signed walk implementation](closed.py) uses rational full-turn zones with marks at fixed gates. Round lifted endpoints down to the periodic set of cap endpoints, their translates by multiples of \(1/5\), and any prescribed anchor and its translates. Closed caps and the \(1/5\) step bound survive rounding. Keep the integer tile shift on each edge. A closed walk must have total shift zero. In the anchor's strongly connected component, cycles of both signs allow a walk through a required edge to balance its drift by repetitions and insertions. If one sign is absent, shortest-path potentials in the appropriate sign give nonnegative reduced costs, so only zero reduced cost arcs can participate. The [independent tests](test_closed.py) compare against a first-return grammar.

Neither implementation silently replaces curved Snell bands by chords. For a rigorous optical result a caller would need exact band descriptions or certified inner and outer bounds with appropriate one-sided conclusions. The measured-panel computations use a different, directly verified optical witness route.
