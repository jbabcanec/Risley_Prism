# A global finite inverse for generic open scans, with stability to image error

Research proof · December 22, 2026 · [Exact rank arithmetic](../geometric_inverse_2026_12_22/jets.md) · [Phase compactification](../window_inverse_2026_12_22/closure.md) · [Intrinsic length](seed.md)

Use the coupled December prior, fixed image scale, one free planar translation, one constant signed motor vector and one finite closed observation interval. Work in **total signed turns** rather than seconds. Write \(C\) for a nonconstant three-active image. The distance between images is two-sided Euclidean Hausdorff distance. We permit limits of physical designs, including zero travel at a face. The angular formulas extend analytically across such configurations by the uniform angular margins. All closure arguments can therefore use the larger family where the signs of travel are ignored. Unused index-one slots can be flattened without changing any screen points.

## Statement

Suppose the two endpoints are distinct, exposed regular ends. In a small neighborhood of each, \(C\) consists of a single smooth half-arc terminating at that point. Self-crossings away from those neighborhoods are allowed. Suppose both endpoint graph jets avoid the lower-dimensional exceptions below. These are generic hypotheses within the exposed-end regime. There is no arithmetic condition on the relative rates.

1. **Minimum three is stable.** The infimum of the distance from \(C\) to all scans through two active slots is strictly positive, even with no bound on total turns.
2. **No high-turn escape.** Every sufficiently close three-slot scan has bounded total advances. There is no assumed winding cap in this conclusion.
3. **Global finiteness.** There are only finitely many exact compatible effective designs, including initial phases modulo one, total signed advances, all static optics, launch and registration. We count the analytic continuation also. Physical feasibility filters this finite list. In particular, uniqueness of the original design is not asserted.
4. **Linear stability to the finite list.** There are constants \(K,\eta>0\) depending on the ideal image such that any design with image \(S\) and \(H(S,C)<\eta\) lies within \(K H(S,C)\) of some member of the finite list in local physical coordinates. If \(P\) is a noisy or quantized drawing with \(H(P,C)\le d\), substitute \(e+d\) when the design fits \(P\) at error \(e\). The list includes any nonphysical analytic limits. The bound does not supply numerical conditioning constants for a photograph.

The count result itself needs far less. The [local test](local.md) gives a positive exclusion margin for generic three-active images even without exposed ends or explicit rational independence, using a pointwise nondegeneracy hypothesis. No result here treats arbitrary deletions from the middle of an observed interval as free of penalty.

### Lower counts in effective coordinates

The same finite-list and stability conclusion holds **within a ceiling of two** for generic endpoint jets from placements 12 and 13, and **within a ceiling of one** for generic endpoint jets from placement 1. Replace the 18 rows by 15 or 11 respectively. In the two-active case the dimension bounds for placements 12, 13 and 23 are 15, 15 and 14. Remove the lower-dimensional 23 jet image as well as the smaller counts. In the single-active case the three corresponding dimensions are 11, 10 and 9. Remove the last two. The maximum-dimensional charts use the reduced coordinates in the [local rank calculation](../geometric_inverse_2026_12_22/jets.md). For the single-active case, only the sum of downstream air lengths is retained. An initial flat plate's displacement can be absorbed into the incident position. These eliminations leave compact bounds on the effective parameters and preserve the nonzero slope directions used in the escape argument. The proofs below then apply with those chart dimensions and numbers of moving phases. In particular the number of **effective open-window parameters** including position along the orbit and length of the window is 13, 17 or 20 in the respective maximal charts.

These conclusions do not exclude continuous redundancies in a higher count, recover eliminated physical coordinates, or settle generic cross-placement finiteness for targets in the lower-dimensional strata.

## Endpoint jet test

Use a graph \(Y=g(X)\) at one endpoint, exchanging axes if necessary, and fix its observed abscissa. Normalize the nonzero rate direction by one of its largest components, locally choosing a sign. Equivalently work with the real projective direction. Anchor the phases at the endpoint and eliminate camera displacement in X by that abscissa. The three-active coordinates have dimension 18. They consist of six active slope-vector components, three indices, two distances, four launch parameters, one remaining shift and two rate ratios. The projective charts can overlap. A nonzero speed and regular X derivative are required to compute the jet.

By algebraic differentiation, the map to the value and first 17 spatial derivatives is semialgebraic. All following dimension arguments apply to the continued optics, since the rational rank witness and the dimension count in the [rank proof](../geometric_inverse_2026_12_22/jets.md) do not require travel positivity away from the regular anchor. The 18-row minor has nonzero residue 146991 modulo 1000003 at a rational strictly valid point. There is full rank generically. Remove the closures of the following sets in jet space.

- All lower-count images. They have dimension at most 15.
- Images of rank-deficient points and boundary strata of the 18-dimensional charts. Their dimensions are at most 17 by the semialgebraic rank and dimension bounds.
- Projection to jet space of the **frontier of the graph** of each regular jet map in parameter times jet space. Each graph has dimension at most 18, so its closure minus itself has dimension at most 17, as does its projection. This includes any finite limiting jet as the normalizing X derivative tends to zero, with parameters converging to a singular chart point. One can use a slightly extended open coordinate domain around ordinary prior boundaries or remove those strata explicitly.

For a remaining jet every regular preimage is isolated by the inverse function theorem. A discrete semialgebraic fiber is finite. The genericity assertion uses the full-rank calculation in the original parameter space. At the other endpoint rotating the free initial phases by their total advances is a smooth invertible change of variables. Thus exceptional jets are negligible at either end, subject to the stated hypotheses.

Any nonconstant continued optical trajectory contained in \(C\) and hitting the exposed end must have nonzero X derivative there. Otherwise approach along regular parameter points of the same half-arc, where the X derivative is nonzero by analyticity and the local graph property. Re-anchor at each such point, shifting only the X registration to restore the specified abscissa. The jets converge to the stated endpoint jet. The singular limit is in the excluded graph frontier. The same argument treats a lower-count realization, using the closure of its jet image. A regular hit at an exposed end cannot be in the interior of the parameter interval because X would cross the end. Consequently every realization runs from one end to the other, with no other preimage of either end.

## Why a sequence of faster and faster designs cannot approach this drawing

Take any sequence of images tending to \(C\). Translation stays bounded by boundedness of both the optical spot and the target. Pass to a subsequence with fixed potentially active slots and convergent static parameters, phase references and registration. Set the advances of inactive slots to zero. If the total advances diverge in norm, the [compactification theorem](../window_inverse_2026_12_22/closure.md) gives a limit phase set

\[
                 \phi+[0,1]w+H ,
\]

where \(H\) is a positive-dimensional connected rational subtorus. Uniform continuity implies that its continued optical image equals \(C\). Choose a phase \(\phi+s_0w+h_0\) above an exposed end \(c\). Every straight phase line through this phase tangent to \(H\) stays in the limit. If its screen path were nonconstant, its contact with \(c\) would be interior to that path, contradicting the endpoint lemma. Thus every such line maps constantly to \(c\). They cover the entire coset \(\phi+s_0w+H\).

Every segment \(\phi+h+[0,1]w\), for \(h\in H\), consequently passes through \(c\). At least one segment has nonconstant image since their union is \(C\), and the same holds on an open subset of \(H\) by continuity. In particular \(w\ne0\). If a slot has degenerated leaving at most two active wedges, this contradicts the endpoint test. Otherwise each of these segments has a regular hit at \(c\) and varying \(h\) continuously varies the three nonzero face vectors as a tuple while retaining the same endpoint jet and projective direction. This contradicts the finite fiber. Thus escaping sequences are impossible. This proof works even for analytic continuations, so it also rules out unbounded advances among those exact realizations.

Bounded sequences have ordinary subsequences converging to a finite analytic realization, by continuity on a compact phase interval. The endpoint result rules out any lower-count limit. If no positive lower-count gap or no common local advance bound existed, choosing a sequence of errors tending to zero would contradict one of the two arguments. Finally both endpoint fibers are finite. For each compatible pair of endpoint phase tuples there are only finitely many integer lifts of their difference within the advance bound. These determine the total advances. This proves global finiteness.

### An endpoint-based finite search for ideal data

For a fixed ordered pair of endpoint solutions, at most one winding lift can fit. Two distinct lifts would differ by a nonzero integer vector parallel to the shared direction, forcing a periodic motion. Such a motion cannot cover a full period and still have a regular exposed end. Two different durations with the same terminal phases would differ by at least a period, which is impossible. Thus twice the product of the two endpoint fiber sizes suffices, even without an explicit advance bound.

A cap for a specific exact starting candidate is available if one can evaluate separation from the ideal set. Normalize its signed direction \(v\) to maximum component one, in turns. Reject any outward sign and use the regular continuation just before the start. For a sufficiently small \(0<a<1\), \(F(-a)\) lies outside \(C\) by the exposed-end hypothesis. Let \(\delta\) be a positive lower bound on its distance to \(C\), and let \(B\) bound the derivative of the analytic screen map in the maximum phase norm. The angular denominators have uniform positive lower bounds, so interval subdivision on the compact torus supplies such a \(B\). Choose an integer \(Q>B/\delta\). Partition the unit cube into \(Q^3\) cells. Two of \(0,v,\ldots,Q^3 v\) modulo one lie in one cell. Hence for some \(1\le m\le Q^3\), \(F(m-a)\) remains outside \(C\). The candidate cannot advance even \(Q^3\) normalized turns. Alternatively, just search for a positive integer \(m\) with a strictly exterior point by dovetailing approximate distance evaluations. This bound and the endpoint enumeration concern **exact** input with jet and distance access. Checking a proposed global image and strict travel still requires independent verification. It gives no cutoff for noisy finite sets.

## Stability in the actual set metric

Fix one member of the finite list with curve \(F(u)\), \(0\le u\le1\). Work in a coordinate neighborhood of its 20 effective parameters, including two image shifts. Suppose a sequence with parameter displacement \(t_j>0\) tends to this member but the image error is \(o(t_j)\). Extract a convergent subsequence of normalized parameter directions. Analytic smoothness gives

\[
                   F_j=F+t_j W+o(t_j)
\]

uniformly with one derivative, with \(W\) the variation of a unit direction. At each fixed interior point on the initial exposed arc, distance to the graph is \(o(t_j)\). Therefore \(W\) is tangent there. The normal variation and all its spatial derivatives vanish up to the endpoint by analyticity. Equivalently, the derivative of the graph at fixed abscissa, \(W_y-(F'_y/F'_x) W_x\), vanishes identically on that piece. Thus the complete order-17 jet variation vanishes in the re-anchored coordinates.

At either endpoint the full displacement variation vanishes. In a local tangent coordinate directed inward the image has nonnegative projection near the end, and the curve has strictly positive inward derivative using the inward parameter. An outward first-order motion of the endpoint would violate the scan-to-target bound. An inward motion would violate the target-to-scan bound, since nearby perturbed parameters move farther inward and the remaining compact parameter set avoids that end. The normal component vanishes by taking interior limits. Hence \(W(0)=W(1)=0\).

Since the starting point is fixed to first order, re-anchoring at fixed X requires no first-order phase shift. The nonsingular endpoint jet derivative forces every static, initial-phase, registration and projective-rate variation to vanish. Only multiplication of all total turns by a common scalar remains. This gives \(W(u)=c u F'(u)\), so \(W(1)=0\) and endpoint regularity force \(c=0\). The direction could not have had unit norm. This proves the local lower Lipschitz bound. Compactness of nearby candidates and finiteness of the list then give a common bound to the list by taking the maximum of finitely many constants. The opposite Lipschitz inequality follows directly by comparing the same model parameter and using bounded first derivatives.

These arguments provide a mathematical stability result, with no algorithmic estimate of its useful radius on a specific noisy image. In particular neither recording duration nor absolute rates are determined. Multiplying rates and dividing duration by any compatible common positive factor preserves every screen point.
