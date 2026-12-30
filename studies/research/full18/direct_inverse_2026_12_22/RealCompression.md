# When one straight scan covers the whole drawing

23 December 2026 · [General theorem](SingularCompression.md) · [Regular cases](Compression.lean) · [Replay](verify_compression.py) · [Real branches](RealBranches.md) · [Sharp length bound](sharp_compression.md)

**Lean proves compression for arbitrary singularities.** A globally analytic map on a real Banach space has a continuous scalar coordinate distinguishing different observations if its image on a set with interior contains no open patch. A compact convex phase domain with these properties has a single covering chord. See [the full argument and formal scope](SingularCompression.md).

This page describes two earlier, independently verified sufficient conditions. The [general proof](SingularCompression.lean) removes both regularity tests by constructing and joining branches. The [quantitative stability proof](rigidity.md) has separate hypotheses on the lift and winding.

## What is measured

Write \(F:E\to\mathbb R^2\) for a real analytic spot map on the entire Euclidean parameter space, and \(B\subset E\) for a compact convex set with nonempty interior. The parameter is an unwrapped vector of motor phases or coordinates in a covering box. Work in the span of the independent directions, discarding any redundant constant interval. The screen drawing \(F(B)\) must have empty planar interior. A set with a filled-in open region is outside this result.

The compact theorems produce \(x,y\in B\) with
\[
                  [x,y]\subset B,\qquad F([x,y])=F(B).
\]
Thus every pointwise clearance constraint holding on all of \(B\) holds throughout the segment. Its projection to the phase torus is a constant-rate scan. Time, traversal order, multiplicity, and the historical motors are not inferred by equality of images.

For the December optical model use \(p(t,a)=\phi+tw+\sum a_i b_i\) with integral generators \(b_i\) of the limiting subtorus. The observation is the analytic continuation of the coupled Snell spot composed with this affine phase map. The prior's angular bounds and signed travel constraints are described in the [optical application](inverse_theorem.md). Verifying that instantiation is separate from the abstract Lean theorems. In particular they require the allowed phase set. A photograph alone does not supply it.

## Two verified conditions

In both rows there is an open connected \(S\subset B\) with \(B\subset\overline S\). Derivatives are taken with respect to the free phase coordinates. The direction \(v\) can vary with the point \(p\).

| Result in Lean | Condition on the spot |
|---|---|
| `regular_compression` | After a fixed choice of screen axes write \(F=(X,Y)\). At every \(p\in S\) some \(v\) has \(dX_p(v)\ne0\). |
| `angular_compression` | Identify the screen with the complex plane and write \(Z=F-c\). The chosen center \(c\) lies off the drawing. At every \(p\in S\) some \(v\) has \(\operatorname{Im}(dZ_p(v)/Z(p))\ne0\). |

For the first criterion use the two extreme values of \(X\) on \(B\). For the second use the extrema of a continuous **unwrapped angle** of \(Z\). A loop can turn any number of times. For a spot \((X,Y)\) relative to the chosen center the angular differential is
\[
     dT=\frac{X\,dY-Y\,dX}{X^2+Y^2}.
\]
Its numerator tests whether there is any first-order motion across a radial line. This is a condition on the forward map, distinct from seeing a loop or a crossing on the screen. If all angular motion stops on a separating set, this test may fail. Failure gives no exclusion.

A single fixed Cartesian projection on a closed trace can reverse direction. The angular condition can still hold through that reversal. Conversely a straight trace passing through the chosen center can be treated by the first criterion if its projection is regular. Neither test assumes the separate phase fibers are connected.

## How the proofs fit together

1. **Rank from the image.** If a derivative mapped onto the plane at an interior point, the image would contain an open neighborhood. Analytic continuation of the two-direction determinants extends their vanishing from the observed interior to the entire connected analytic domain.
2. **Local graph.** Near a point with \(dX\ne0\), replace one local source coordinate by \(X\) using the inverse function theorem. The rank restriction makes the second coordinate constant along each local slice. Restriction to an analytic transverse line gives an analytic graph function.
3. **Agreement across different neighborhoods.** Two graph functions agreeing near a common level agree on the entire overlap of their open intervals by analytic continuation. Lean joins the graphs along a connected set. This step handles separated components of a single level set in the source.
4. **Limits at stationary points.** If a level is reached in \(S\), its screen value is forced everywhere on that level in \(\overline S\). Near the regular point the projection reaches an open interval. Approach the other point through \(S\), match its projected values in that interval, and take the limit. This argument also works when the chord itself runs through singular points.
5. **The segment.** Join two extrema of the scalar coordinate. Every level represented in \(S\) is reached on this segment by continuity. Its image is compact, so it also contains the image of the closure.
6. **The loop argument.** Use a continuous retraction of the source space onto \(B\). Compose with \(Z\) to obtain a nonvanishing continuous map on the whole space. Lift through the complex exponential, then use a local logarithm of a quotient near one. Only on \(S\), where the retraction agrees with the identity, is differentiation needed. Both determinant conditions for \(T\) and the two spot coordinates follow by algebra. The preceding argument then applies to \(T\).

The common theorem `coordinate_compression` also accepts another continuous scalar coordinate that is analytic and regular on \(S\), provided its differential has zero two-row minors with each spot component. The two specializations discharge these requirements.

## Length bounds and formal scope

Once a continuous line or circle coordinate is provided, Lean lifts the circle coordinate, proves constant integer increments under its periods, and obtains a segment by taking extrema. For a closed convex covering strip, any closed ball of radius \(\rho\) containing one representative of every screen value suffices. Intersect the strip with that ball and take extrema there. The resulting length is at most \(2\rho\).

For \(U=\phi+[0,1]w+V/\Lambda\) with \(w\perp V\), center the ball at \(w/2\) in the strip. The lattice covering radius \(R\) gives a representative with squared norm relative to that center at most \(R^2+\|w\|^2/4\). Accordingly,
\[
                 L\le\sqrt{4R^2+\|w\|^2}\le 2D,
           \qquad D=\sqrt{R^2+\|w\|^2}.
\]
This is a short conditional bound. The [sharp formula](sharp_compression.md) is stronger. Lean separately verifies the zero-winding diameter construction and the nonzero-winding segment construction given the corresponding representative and period data.

The earlier lemma `compression_from_normalization` explicitly assumes the normalization implication. The new `singular_lift` proves the scalar conclusion directly. The theorems `singular_compression` and `singular_radius_compression` take no such assumption. The extremal lower bounds, optical instantiation and blind recovery remain outside those statements.

## Verification and replay

[The replay](compression_verification.txt) covers the foundational results, the unrestricted singular construction, [segmentwise analyticity](LineAnalytic.md), [optimal stability coefficients](SharpRate.md) and matching examples. It reports the Lean version, hashes and the axioms of every public theorem, including helper lemmas. See [the review](Review.md) for the difference between theorem verification and research priority.

Use Lean 4.33.0 with the [pinned Mathlib revision](../../../formal/lake-manifest.json). From the Wedge root run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/verify_compression.py
~~~

The checker uses the locally installed toolchain. With a built project elsewhere, pass `--mathlib-root` followed by the project directory containing `.lake`. The December 23 replay used this option with the unpacked local Mathlib cache outside Dropbox. The default first checks the usual external build and otherwise unpacks the local cache in a temporary directory, which needs several GB of free disk space. The command checks all nine sources in fresh scratch space, recompiles the imported project modules, rejects unexpected output and reports SHA-256 values. It uses the supplied compiled library without rebuilding Mathlib from source.

The accepted dependencies were `propext`, `Classical.choice` and `Quot.sound`. Every application premise remains visible in its Lean statement. The proof check cannot establish scientific priority or physical applicability to a particular scanner.
