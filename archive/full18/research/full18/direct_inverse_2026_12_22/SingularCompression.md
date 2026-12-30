# A single segment through an arbitrary thin analytic image

23 December 2026 · [Lean source](SingularCompression.lean) · [Replay](verify_compression.py) · [Checked declarations](compression_verification.txt) · [Research priority](Priority.md)

**The singular case is proved in Lean.** The proof starts from the analytic map and the thinness of its image. There is no input giving the branches, a normalization, a time coordinate, a regular projection, a center for angles or a scan witness.

## Statement checked by Lean

Let \(E\) be a complete real normed vector space, \(F:E\to\mathbb R^2\) real analytic at every point, and \(B\subset E\) have nonempty interior. Assume \(\operatorname{int}F(B)=\varnothing\).

* **Global coordinate.** There is a continuous \(g:E\to\mathbb R\) such that for any \(x,y\in E\), \(g(x)=g(y)\) implies \(F(x)=F(y)\). This assertion uses neither compactness nor convexity of \(B\).
* **Compact domain.** If \(B\) is convex and compact, some \(x,y\in B\) satisfy
  \[
  [x,y]\subseteq B,\qquad F([x,y])=F(B).
  \]
* **Closed domain with bounded representatives.** If \(E\) is proper, \(B\) is convex and closed, and for every \(u\in B\) some \(v\in B\) has \(F(v)=F(u)\) and \(\|v-o\|\le R\), then one such segment has length at most \(2R\). This includes an unbounded phase strip with a bounded representative of each spot.

The compact case with interior already forces finite dimension. The generality of the domain in the global coordinate statement is substantive. The implication for \(g\) runs in one direction. Different passages through a crossing can have different coordinates at exactly the same screen position.

## Where the singular issue is resolved

Consider the cusp \(t\mapsto(t^2,t^3)\). Using only the first coordinate merges \(t\) with \(-t\). For \(t\mapsto(t^2,t^4)\), the two signs genuinely give the same observation. A valid construction must distinguish these possibilities at every singularity and keep the choices consistent as one moves around the source.

| Proof step | Lean declarations | Reason it works |
|---|---|---|
| Move from the observed set to the ambient map | [Compression.lean](Compression.lean), including `planeMinor_zero` | A nonzero planar minor at an interior point produces an open screen patch. Analytic continuation propagates the vanishing minors. |
| Start a branch | `power_chart`, `reduced_arc` | Normalize the leading nonconstant power along one line. Repeatedly divide out even retracing. |
| Reach a neighborhood, including its singular center | `propagate`, `local_arc`, `embedded_param` | Continue the selected arc along segments. Coprime exponents and parity determine which sides can coincide. Compact interval inversion gives a continuous local parameter. |
| Align the parameters | `make_window`, `develop_relative`, `glue_relative` | Signed powers give local real coordinates. Overlaps preserve equality of observations and distances from each center, so transitions are uniquely a sign and a translation. A covering lift of the radial contraction aligns all charts. |
| Prove that a coordinate value has only one observation | `branch_identity`, `branch_unique`, `link_trans`, `chain_of_charts`, `trace_of_charts` | Agreement at accumulating parameter values extends to both sides of a singularity. Curves agree throughout the intersection of their parameter intervals, even across a chain of charts. This avoids assuming connected fibers. |
| Compress | `singular_lift`, `singular_compression`, `singular_radius_compression` | Minimize and maximize the coordinate, using the intersection with a closed ball if needed. The intermediate value theorem fills its entire range on the chord. |

The earlier `compression_from_normalization` is a conditional lemma in the imported file. The new proof constructs its own real coordinate. The exact final statements are at the end of the new file. The checker prints their axiom dependencies.

## What this establishes for scanners

For a known set of unwrapped phases meeting the hypotheses, a constant-speed scan can preserve the whole drawing as a set. Every pointwise clearance bound valid throughout that domain survives on the selected chord. The proof neither uses nor recovers a traversal order.

* [RealBranches.md](RealBranches.md) explains the branch geometry. The theorem `singular_factor` now includes the continuous outer curve on the attained range, local two-sided branch extensions and the centered distance formula when the first coordinate varies. The classification of periods in §5 is a written argument.
* [LineAnalytic.md](LineAnalytic.md) and [LineAnalytic.lean](LineAnalytic.lean) extend the verified factorization to continuous maps analytic on each closed segment. For a compact convex domain, analyticity only on the open segments suffices for the covering chord.
* [SharpRate.md](SharpRate.md) gives the refined transverse estimate. [SharpConstants.lean](SharpConstants.lean) verifies the three least asymptotic coefficients under the geometric hypotheses. [AmbientSharp.lean](AmbientSharp.lean) supplies sharpness examples with a global Lipschitz bound.
* [Sharp length theorem](sharp_compression.md) and [coupled optical application](compression.md) explain the lattice geometry and the physical hypotheses. The replay does not certify the sharp supremum, the optical reduction or recovery of an unknown scanner from a noisy photograph.

## Reproduction

From the Wedge root, with Lean 4.33.0 and a locally built Mathlib or its cached archives, run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/verify_compression.py
~~~

The checker works in a fresh temporary directory outside the project. It compiles the dependencies from their source bytes, checks the dependent files against those builds, checks every public theorem's reported axioms, and compares the source bytes again before returning. Use `--mathlib-root` with a local project containing a built Mathlib if needed. The [record](compression_verification.txt) gives the version, hashes and individual reports. See [the earlier proof guide](RealCompression.md) for the regular cases and toolchain assumptions.
