# What is distinctive about geometric compression?

Priority assessment · 23 December 2026 · [Proof guide](SingularCompression.md) · [Detailed literature review](compression_review.md) · [Length theorem](sharp_compression.md)

**Assessment complete for the sources searched, 23 December 2026.** Lead with the universal [active angle theorem](SnellSharp.md), the [physical optimum](PhysicalLength.md) and the sharp quantitative stability law. The review found no equivalent result in the checked sources. Treat the full segmentwise factorization as a secondary candidate with higher overlap risk. Jointly analytic chord existence and the individual regular-edge transfer have short derivations from earlier theorems. Historical priority remains unconfirmed. See [the review](Review.md) and [checked statements](compression_verification.txt).

## Optical priority decision

The strongest candidate is the equivalence in [SnellSharp.md, §1](SnellSharp.md), together with the [attained physical length formula](PhysicalLength.md). In the specified three-slot model, every relatively open patch of an affine phase plane with two independent active directions has screen image with interior. This includes every offset, every relative phase lock, and every allowed hardware setting, including nongeneric ones. It implies the exact commensurability test for ideal algebraic arcs. The [global sensitivity constants](AmbientSlots.md) give a further quantitative consequence. They describe the three-coordinate chart. After inactive coordinates are removed there is no remaining transverse direction under nonzero winding.

| Closest optical work checked | What is already there | What the proposed theorem adds |
|---|---|---|
| [Thorlabs, *Risley Prism Scanner*, p. 11](https://media.thorlabs.com/globalassets/family-pages/sharedassets/r/ri/risley_prism_scanner_app_note.pdf#page=11) | Irrational speed ratios in the two-prism discussion fill the allowed region in the long-time limit. | A universal obstruction to collapse for the specified finite-distance Snell screen and every active two-plane, including resonant three-prism motions. |
| [Li, Liu and Sun, Optics Express 25 (2017), 7677–7688](https://doi.org/10.1364/OE.25.007677) | Blind-zone design and a three-prism ray-tracing inverse with control of a selected prism. | A statement about the image of an entire angle patch without prescribing a control solution. A pointwise singularity is compatible with the new theorem. |
| [He et al., §3.1, *A Three-element Risley Prism Continuous Scanning System Based on Linear Constraint*](https://doi.org/10.1088/1742-6596/2617/1/012004) | Constraining the downstream pair to simplify control and analyzing a finite accuracy threshold. | A proof that such a locked pair, with the first wedge free, cannot give a thin two-parameter image for any permitted apparatus. It also covers the other two locking patterns. |
| [Qin et al., Optics Communications 570 (2024), 130915](https://doi.org/10.1016/j.optcom.2024.130915) | Nonparaxial three-element scan formulas and dependence on speed ratios, initial phases and geometry. | The all-planes quantifier, an attained fixed-phase covering cost and a sharp stability result in specified metrics. Comparison used the accessible abstract and preview. |

None of those inspected statements supplies the universal rank obstruction or the sharp coefficients. The defensible wording is “We prove the following result for the specified coupled Snell model.” Avoid priority claims for nonparaxial tracing, closed-form three-element scans, locking two wedges, or area filling by irrational motion. The [project's own earlier rank work](../geometric_inverse_2026_12_22/rank_three.md) proved the full-torus case and generic statements for resonant planes. The new proof removes the exceptional-plane alternative. This distinction should be dated separately from the older results.

The additional search covered variations of *Risley*, *three-element*, *nonparaxial*, *Jacobian*, *rank*, *phase plane*, *noncommensurate*, *irrational speed ratio*, *angular constraint*, *scan area*, *degeneration* and *scan pattern shaping*. The optical comparison used journal records, accessible article text and previews, and the manufacturer’s application note. The pure mathematics comparison also searched full-text preprints for successive fibers, widths of fundamental domains, tight maps, circle-valued Lipschitz estimates, analytic-on-lines factorization and image-covering chords.

## Two revisions after the priority challenge

**The regular edge step has a short proof from earlier results.** In [LineAnalytic.md, §1](LineAnalytic.md), use
\[
             (t,v)\longmapsto F((1-v^2)L(t)+v^2z)
\]
on an open rectangle about the edge \(v=0\). Under the closed-segment extension hypothesis this is separately real analytic, also at zero. [Saint Raymond](https://numdam.org/articles/10.5802/aif.1204/) gives joint analyticity except on a set whose coordinate projections are polar. See also [Pflug, Theorem 15(a)](https://www.impan.pl/shop/publication/transaction/download/product/85215#page=8). The exceptional horizontal projections for the two coordinates cannot cover a nondegenerate interval. At some regular edge point both coordinates are jointly analytic. Take the first coordinate and \(v\) as local coordinates, using the nonzero horizontal derivative. The other coordinate must have zero derivative in the \(v\) direction there and throughout a small neighborhood, since a rank-two point would give interior. Hence it agrees with the original edge graph locally. For small fixed \(v\), one-variable continuation in \(t\) across a compact subinterval in the graph chart transports that identity to the requested center. This also covers the one-sided approach in the original parameter. Thus the edge transfer on its own is a consequence of known separate analyticity. The direct real proof and the full gluing theorem retain their value. The novelty case for this result is weaker than for the quantitative and optical theorems.

**One level distance is already in the literature.** [Han, 2021 preprint, p. 4](https://arxiv.org/pdf/2109.10421#page=4) describes the minimum distance between the boundary copies of a fiber for a chosen fundamental domain. [Han, Definition 5.8](https://arxiv.org/pdf/2310.18093#page=30) takes a supremum over levels. Our shortest full-image chord takes an infimum over levels. The example below shows why this distinction matters. The priority case rests on the sharp stability estimate and attained physical optimization, beyond the introduction of a distance between fibers.

## Claims and closest precedents

| Assertion | Closest result located | Assessment |
|---|---|---|
| A rank-one analytic map lifts to a normalized curve | [Glutsyuk, §2.2, Proposition 2.3 and Corollary 2.4](https://arxiv.org/pdf/1405.5990#page=11) | Established holomorphic lifting theorem. Complexify the finite-dimensional real analytic map and use the real locus and a lift on the convex source. A segment between scalar extrema finishes the compact case. |
| Shared analytic arcs continue through singularities | [Banks, Castillo-Garate, Fontana and Morpurgo, §3, Proposition 4 and Lemma 5](https://arxiv.org/pdf/1211.0044#page=5), crediting [Mohon’ko](https://kms.univer.kharkov.ua/pdf/TF/Title_21_1.pdf#page=1) | Strong prior art, including coprime powers and elimination of retracing. The Mohon’ko comparison uses the journal abstract and the attribution in Banks et al. |
| One scalar suffices for a jointly analytic source and one chord covers its image | [Brudnyi, Theorem 1.3](https://arxiv.org/pdf/1203.2589#page=3) factors a single analytic path. [Esmayli and Hajłasz, Theorem 1.1](https://arxiv.org/pdf/2106.15763#page=1) give metric tree factorizations under rank conditions. | The normalized-curve route already explains the chord. Even the extension of compact chord existence to infinite dimension follows by finite-dimensional polytopes and compactness. The direct [Lean proof](SingularCompression.lean) is independently checkable. No first-formalization claim is made. |
| Continuous map on a convex set, analytic only on each straight segment, with empty-interior image | [Saint Raymond](https://numdam.org/articles/10.5802/aif.1204/) controls joint analyticity away from exceptional sets on open rectangles. [Rainer, Theorem A and discussion](https://arxiv.org/pdf/2311.03014#page=1) explains the role of smoothness in passing from lines to joint analyticity. | [The verified extension](LineAnalytic.md) uses a one-sided rectangle argument and continuation on the actual segments. Its assumptions even allow failure of differentiability on a curved analytic arc. The combined factorization and chord theorem is a candidate contribution. |
| Winding controls the distance needed to cover the normalized circle | [Han, Definition 5.8 and proof of Theorem 1.4](https://arxiv.org/pdf/2310.18093#page=30) | Strong precedent for the distance between consecutive lifted levels, reciprocal Lipschitz scale and counting translates. Even the flat case has a short subdivision proof. The distinction between the level optimizations is real, as shown below. |
| Worst straight length on a fixed reduced phase set equals \(\max(D,W)\), including the ambient attainment test | [Kannan and Lovász](https://www.cs.princeton.edu/techreports/1987/114.pdf) for covering minima and Han for levels | The individual constants are classical. No equivalent statement combining the residual interval, arbitrary thin plane images and the ambient extension obstruction was located. The attainment criterion is the more distinctive part. |
| Transverse spot variation from a lower bound on the shortest full-image chord | [Farré, Landesberg and Minsky, Lemma 3.2](https://arxiv.org/pdf/2306.14296#page=17), [Daskalopoulos and Uhlenbeck, Theorem 5.8](https://arxiv.org/pdf/2010.06551#page=22) and [Greenfield and Ji, Proposition 4.1](https://arxiv.org/pdf/1903.10655#page=6) | The first gives an additive distance comparison for tight lifts. The others concern optimal Lipschitz constants. The [new estimate](SharpRate.md) controls variation on every transverse slice and tends to zero at equality. No equivalent estimate or sharp coefficient was located. |

## A direct test separating the two optimizations

On the square torus let the lifted angle in turns be
\[
 g(u,v)=u+\frac{\epsilon}{2\pi}\sin(2\pi u)\sin(2\pi v),
 \qquad 0<\epsilon<1.
\]
The first partial derivative is positive. In the cyclic cover, the zero and one levels are exactly \(u=0\) and \(u=1\). Their distance is one. Every level and its next translate have distance at most one by horizontal translation. Thus the supremum over levels is one.

Near \(v=0\) the level \(1/4\) is the graph \(u=a(v)\) with \(a(0)=1/4\) and \(a'(0)=-\epsilon\). The chord from \((a(0),0)\) to \((1+a(v),v)\) gains exactly one turn. Its length has right derivative \(-\epsilon\) at zero. The infimum over levels is therefore strictly less than one. For the screen \(e^{2\pi i g}\), that infimum is the shortest covering length. This example distinguishes the functionals on the same map. It does not challenge Han's statement about hyperbolic manifolds.

## Why extending to the ambient torus matters

Take \(V=\mathbb R(1,1)\subset\mathbb R^2\) and \(w=(1/4,-1/4)\). The quotient coordinate \(x_1-x_2\) runs only half a turn, so the strip is reduced. Its diameter is \(D=\sqrt{5/8}\), whereas \(W=\sqrt{2}\). On the strip the natural longitudinal character realizes a full turn in length \(W\). A shortest dual character would require an ambient integer row with \(k_1+k_2=\pm1\). To remove the transverse phase requires \(k_1=k_2\). These equations are inconsistent. The [attainment proof, §6](sharp_compression.md) shows the obstruction applies to every ambient analytic map, including nonlinear ones. The supremum over such maps is approached and never attained for this strip.

## The claim worth putting in an abstract

For an analytic plane observation of a reduced torus strip with empty-interior image, we characterize attainment of the sharp worst covering length by an ambient integer extension. When the reciprocal shortest dual length \(W\) exceeds the intrinsic diameter \(D\), a nonzero-winding map with shortest covering length \(L\) close to \(W\) has transverse variation at most
\[
 \left(\frac{\sqrt3}{2}+o(1)\right)
 A D\,\frac{\sqrt{1-(L/W)^2}}{L/W},
 \qquad L/W\to1^- ,
\]
where \(A\) bounds the screen Lipschitz constant. The coefficient is best possible over the stated class, even for rational trigonometric observations. The [finite inequality](HalfStep.lean), [least asymptotic coefficients](SharpConstants.lean) and [analytic examples](AmbientSharp.lean) are formalized. The rational construction and ambient extension criterion are written arguments. [Exact Snell sharpness](SnellSharp.md) now follows in the three-slot chart for intrinsic sensitivity. The global bound has a different sharp coefficient, and projecting away the inactive angles eliminates transverse variation under nonzero winding.

## Search scope and confidence

The comparison uses targeted web and full-text arXiv searches, inspection of theorem statements, citation trails and the [earlier search log](compression_review.md). Search families included the following.

* Real analytic rank-one factorization, maximal curve normalization, common analytic arcs, retracing, Puiseux normalization in Lean and image-covering chords.
* Analyticity on lines, separate analyticity, joint exceptional sets, arc-analytic maps and continuous maps on convex sets.
* Fiber translation length, distance between consecutive lifted levels, tight maps, cyclic covers, coarse equivariant maps, marked flat tori and chord theorems.
* Covering minima, shortest dual characters, extension to ambient tori, oscillation rigidity and stability near equality. French and Russian indexing supplemented English searches.

The strongest evidence is positive overlap with specific older theorems. Absence of a match is weaker evidence. An earlier result may use a different vocabulary or be absent from these indexes. This review includes no exhaustive MathSciNet or zbMATH citation analysis, patent clearance or external referee assessment. Lean establishes consequences of definitions and assumptions. It cannot date someone else's discovery.
