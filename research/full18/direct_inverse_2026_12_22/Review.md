# Geometric compression and physical Snell optimality

Wedge · 23 December 2026 · [WedgeProofs.zip](WedgeProofs.zip) · [Proof replay](compression_verification.txt) · [Prior work](Priority.md) · [Reproduction script](verify_compression.py)

**The strongest results are now the physical rank theorem and the sharp stability law.** The [priority review](Priority.md) found close precedents for parts of the analysis. It found no equivalent of the combined optical theorem or the sharp stability constants. This is a bounded literature assessment. Historical priority is unconfirmed.

## Physical result in brief

In the December three-slot Snell model, two independent directions of active angles always give screen image with interior on any open phase patch. A thin drawing can therefore depend on only one active angle direction. This permits several moving prisms. A one-parameter synchronized motion can involve all three. A finite drawing or a noisy picture alone does not establish the number installed.

* [Physical theorem and proof guide](SnellSharp.md) covers every phase plane including exact locks, axial and tilted launch, and displacement.
* [Maximum shortest length](PhysicalLength.md) gives an attained hardware optimum for each allowed active subset on each fixed strip. The general analytic answer can overestimate it by a factor of two or more.
* For \(D<W\) and \(L/W\to1^-\), the sharp three-slot coefficient is \(\sqrt3/2\) using intrinsic sensitivity and [\(\sqrt{3/8}\) using global sensitivity](AmbientSlots.md). The lower examples use a single active wedge and count two passive motor coordinates. With only active angles counted, transverse variation is exactly zero under nonzero winding.
* [Ten new Lean checks](SnellSharp.lean) verify the explicit optical example and its sharpness construction. The [new replay](snell_verification.txt) also runs the arithmetic bounds, interval minors and model checks. The general physical classification is a written proof. The original nine-module archive and review below predate this extension.

## 1. How much can a second phase move the spot?

In a reduced phase strip, \(D\) is the intrinsic diameter, \(W\) is the reciprocal of the shortest nonzero dual lattice length, and \(L\) is the shortest segment reproducing the full drawing. Suppose there is nonzero winding and \(D<W\). If \(L/W=\rho\) approaches one, then spot variation between any two phases separated perpendicular to the winding direction satisfies
\[
 \Delta_\perp\le
 \left(\frac{\sqrt3}{2}+o(1)\right) A D\,\frac{\sqrt{1-\rho^2}}{\rho}.
\]
Here \(A\) is a screen Lipschitz bound. The coefficient is best possible over this class. At \(\rho=1\) the transverse variation vanishes exactly.

For example, a proposed smaller leading coefficient of \(0.85\) fails on some analytic example arbitrarily close to equality. The number \(\sqrt3/2\approx 0.8660254\) is an asymptotic coefficient. At a specified finite length ratio, use [the finite bound in §3](SharpRate.md).

| Normalization | Best leading coefficient | Lean result |
|---|---|---|
| \(L/W\to1^-\) with \(D<W\) | \(\sqrt3/2\) | `sharp_winding_coefficient` |
| \(L/P\to1^-\) with \(D/P=c>1/2\) fixed | \(\sqrt{1-1/(4c^2)}\) | `sharp_ratio_coefficient` |
| \(L/P\to1^-\) over all ratios | \(1\) | `sharp_unrestricted_coefficient` |

\(P\) denotes the reciprocal length of the actual nonzero winding vector. [SharpConstants.lean](SharpConstants.lean) proves each constant is the least admissible one in a precisely defined class. The estimates assume a continuous lift, the displacement rules for consecutive levels, a representative bound, and the indicated Lipschitz bound. [SharpUpper.lean](SharpUpper.lean) gives the upper bounds on real inner-product spaces. The matching examples already occur in a plane.

**Most important check.** The first character example uses an intrinsic Lipschitz bound. It would give the wrong lower coefficient if its larger ambient constant were silently substituted. [AmbientSharp.lean](AmbientSharp.lean) supplies a different sinusoidal perturbation and verifies its global bound, periodicity, analyticity, thinness and sharpness witnesses. The rational trigonometric example in [SharpRate.md](SharpRate.md) is a third construction proved on paper.

**Priority risk.** [Han, Definition 5.8 and Theorem 1.4](https://arxiv.org/pdf/2310.18093#page=30) studies distances between successive lifted levels using a supremum over levels. Here the shortest chord uses the infimum. [An explicit example](Priority.md) separates the two on one fixed map. [Farré, Landesberg and Minsky, Lemma 3.2](https://arxiv.org/pdf/2306.14296#page=17) give an additive distance comparison for tight maps. Neither source yields this vanishing transverse bound with sharp asymptotic examples. The integer spacing from a half-integer is the key improvement over the earlier estimate.

## 2. How little regularity does one covering segment need?

Let \(K\) be any nonempty compact convex subset of a real normed space. Let \(F:K\to\mathbb R^2\) be continuous with image of empty interior. Suppose that for every \(p,q\in K\), the function \(t\mapsto F((1-t)p+tq)\) is real analytic on \(0<t<1\). Then
\[
                   \exists a,b\in K,\qquad F([a,b])=F(K).
\]

**The checked theorem allows arbitrary singularities, no common analytic radius, no joint differentiability, and no interior assumption on the source.** Analytic extension through the two endpoints of each segment is unnecessary for this conclusion.

* [LineAnalytic.lean](LineAnalytic.lean), `open_segment_compression`, proves the displayed theorem without assuming a scalar coordinate. It applies the proved closed-segment theorem to contracted finite polytopes and uses compactness to obtain one pair of endpoints.
* Under segmentwise analytic extension through the endpoints, `segment_factor` gives a continuous real scalar and a continuous outer curve on the attained scalar range. Local branches extend to each side and are locally one-to-one. This stronger conclusion works on noncompact convex domains too. [SingularCompression.lean](SingularCompression.lean) defines the exact branch property.
* [LineAnalytic.md](LineAnalytic.md) gives the real-variable proof. [OpenEndpoints.md](OpenEndpoints.md) separately develops an ordinary continuous factorization under the weaker hypothesis and shows where local injectivity can fail. This further argument is written only and is excluded from the grades below.

**Priority risk.** [Glutsyuk, Corollary 2.4](https://arxiv.org/pdf/1405.5990#page=11) gives the key lifting result for jointly holomorphic rank-one maps. [Banks et al., Proposition 4 and Lemma 5](https://arxiv.org/pdf/1211.0044#page=5) treat continuation of two analytic arcs. [Saint Raymond](https://numdam.org/articles/10.5802/aif.1204/) controls the exceptional set for separate analyticity on open rectangles. The [revised comparison](Priority.md) shows how a square substitution also recovers the one-sided regular edge step from known work. The full statement and direct formal proof remain worth reviewing.

## 3. Find, Attempt and Recommend

The Instagram reel identified [Zheng et al., FAR](https://github.com/zeyu-zheng/FAR). This review adapts the [published judging and grading procedure in Appendix A](https://arxiv.org/pdf/2608.16977#page=22) to a fixed set of Wedge claims. We used existing Wedge notes, targeted web and full-text arXiv searches, proof development, fresh-context AI reviews and local Lean checks. The upstream archive-scale OpenCode pipeline was not run. The grades are internal judgments using the rubric, with no endorsement by the FAR authors or an external referee.

| Candidate | Correctness and prior-art challenge | Recommendation |
|---|---|---|
| Sharp transverse law with matching examples and ambient attainment discussion | **PASS**. The upper proof and examples use compatible constants. The ambient and intrinsic examples are distinct. | **TYPE2, provisional.** Lead with the exact coefficients. Present the ambient attainment criterion as a connected written result. |
| Factorization on convex domains from segmentwise analyticity | **PASS** for the checked statement. The regular-edge argument also follows from earlier results. | The initial **TYPE2** recommendation is more tentative after the [priority revision](Priority.md). Assess the complete factorization and endpoint distinction together. |
| Jointly analytic chord existence by itself | Strong overlap with established normalization. | Treat as a corollary with a new formal proof. |
| Open-endpoint compactness argument alone or the half-integer rounding step alone | Useful consequences in their respective arguments. | **TYPE1** in isolation. Include in the larger result. |
| Sharpness in the coupled Snell family | [Now proved in writing](SnellSharp.md) for the stated model, with different answers for the three metrics. | The [new formal checks](snell_verification.txt) cover the matching example. The optical classification awaits independent specialist review. |

TYPE2 here means a plausible standalone mathematics paper for a specialist journal, conditional on novelty surviving expert scrutiny. TYPE1 means an ingredient with limited independent publication value. No TYPE3 claim is supported. The two fresh-context reviews had access to the same research notes, so agreement should not be interpreted statistically.

## 4. Verification record and boundaries

[Lean 4.33.0 replay](compression_verification.txt) · **153 public declarations across nine sources** · all dependencies confined to `propext`, `Classical.choice` and `Quot.sound`. This counts helper lemmas and main theorems. All modules were rebuilt from the listed project source bytes in a fresh directory against the local Mathlib cache. The script checked the files again after the run.

| Source | Checks | Role |
|---|---:|---|
| [Compression.lean](Compression.lean) | 44 | Analytic tools, regular cases and passage from a scalar to a chord |
| [SingularCompression.lean](SingularCompression.lean) | 43 | Singular branches, relative coordinates and the outer curve |
| [LineAnalytic.lean](LineAnalytic.lean) | 8 | Rectangle argument, one-sided transfer, factorization and the open-segment theorem |
| [Rigidity.lean](Rigidity.lean) | 7 | Transverse stability and exact equality |
| [HalfStep.lean](HalfStep.lean) | 6 | Finite half-integer improvement |
| [SharpUpper.lean](SharpUpper.lean) | 8 | Rounded bounds and uniform limits |
| [SharpExamples.lean](SharpExamples.lean) | 22 | Exact cylinder witnesses |
| [SharpConstants.lean](SharpConstants.lean) | 4 | Coordinate correspondence and the three least coefficients |
| [AmbientSharp.lean](AmbientSharp.lean) | 11 | Analytic witnesses for a global Lipschitz bound |

The [portable proof archive](WedgeProofs.zip) includes the nine checked sources, Lean toolchain identifier, replay script, recorded output and independent replay instructions. Mathlib is a separate dependency. From the Wedge root run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/verify_compression.py
~~~

The [length supremum and ambient extension criterion](sharp_compression.md), the full winding classification, and the [coupled Snell reduction](compression.md) remain written mathematics. No new measured-data trial, solver performance claim or recovery of an unknown scanner follows from this replay.
