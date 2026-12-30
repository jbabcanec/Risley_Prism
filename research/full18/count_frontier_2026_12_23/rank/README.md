# What singular values certify about wedge count

**A test using the smaller coordinate singular value independently excludes one active wedge on all 12 original experimental masks at 5% of the outer radius.** To prove a minimum of two, pair each exclusion with an independently verified two-active fit at the same tolerance and in the same optical model. The exclusion survives changing motor speeds. The proof assumes a calibrated finite cloud and the [December optical ranges](../../proof_search_2026_12_03/TARGET.md).

**Singular values alone do not determine the minimum.** Three finite clouds below have identical coordinate singular values, yet their exact minimum counts are one, two and three respectively.

## 1. A sufficient test with linear arithmetic cost

Give the points \(p_i\in\mathbb R^2\) weights \(w_i\ge 0\) summing to one, normally \(1/n\). Write \(\mu=\sum_i w_i p_i\). Let \(X\) have rows \(\sqrt{w_i}(p_i-\mu)^T\), and put

\[
 L=\max_i\|p_i-\mu\|,\qquad d=\min_i\|p_i-\mu\|,\qquad
 X^TX=\begin{pmatrix}a&b\\b&c\end{pmatrix}.
\]

If \(L=0\), this test is inconclusive. Otherwise a sufficient condition to exclude one active wedge at two-way Euclidean Hausdorff tolerance \(\epsilon\) is

\[
 \boxed{\ \sigma_2(X)^2 > L(d+2\epsilon)\ },\qquad
 \sigma_2(X)^2=\frac{a+c-\sqrt{(a-c)^2+4b^2}}2 .
\]

**Proof.** The [one-active optics theorem](../../window_inverse_2026_12_22/hull.md) puts every spot on the boundary of a convex body even for tilted and displaced beams. Let \(p_*\) be a nearest target to the centroid and choose a spot within \(\epsilon\) of \(p_*\). Take an outward unit supporting normal \(u\) at that spot. Each target is within \(\epsilon\) of another spot in the supported half-plane. Thus \(t_i=u^T(p_i-\mu)\) obeys

\[
 -L\le t_i\le d+2\epsilon,\quad \sum_iw_it_i=0.
\]

For any upper bound \(h\) on the \(t_i\), average \((L+t_i)(h-t_i)\ge0\). The resulting directional variance obeys
\(\sigma_2(X)^2\le\|Xu\|^2=\sum_i w_it_i^2\le Lh\).
Taking \(h=d+2\epsilon\) contradicts the boxed test. Only coverage of the target by the trace was used. Equivalently every supporting direction of the point cloud extends at least \(\sigma_2^2/L\) from the centroid, giving depth at least \(\sigma_2^2/L-d\) for the nearest point. A large smaller singular value helps only together with a point sufficiently close to the center.

[The checker](field_svd.py) uses two passes over the integer pixel coordinates. The covariance and all squared distances are rational. Integer square roots give outward dyadic bounds. The scan radius is checked against every original coordinate. The code rounds the tolerance upward, the smaller squared singular value downward, and both distances upward. There is no statistical tie-breaking rule. A failed strict test gives no exclusion.

| Original inputs | Certified lower bound on depth divided by outer radius | Required at 5% |
|---|---:|---:|
| D4 | 0.191451 | 0.10 |
| T4 | 0.215458 | 0.10 |
| Worst of the twelve, T1 | 0.126605 | 0.10 |

[All results](field_svd.csv) use the untouched archive. These exclusions bound the minimum from below by two. The same lower bound already follows from the existing direct hull test. This alternative needs a linear number of arithmetic operations and no hull sort.

## 2. A weighted singular-value test excluding two

For any fixed weights,

\[
 \sigma_1^2+\sigma_2^2
   =\sum_iw_i\|p_i-\mu\|^2
   =\sum_iw_i\|p_i-z\|^2-\|\mu-z\|^2\le r(P)^2 ,
\]

where \(z\) is the minimum enclosing disk center and \(r(P)\) its radius. If the sum of squared singular values exceeds \((R_k+\epsilon)^2\), the [calibrated optical extent bound](../../window_inverse_2026_12_22/extent.md) excludes every fit with at most \(k\) active wedges. In particular \(R_2\le104.756\) mm. The checker uses exact project constants. It can prove an exclusion on a subset, since a scanner covering the whole target covers every subset.

Maximizing the sum over weights gives exactly \(r(P)^2\). Indeed \(z\) lies in the convex hull of the points on the enclosing circle. Otherwise moving slightly toward the nearest point of that hull strictly decreases the distance to each active boundary point, while finitely many interior points still fit. A convex combination of at most three boundary points has barycenter \(z\), by planar Carathéodory. With those weights the last inequality is equality. This recovers the existing extent criterion in spectral form. A pair of opposite boundary points with weights \(1/2\) is enough when a diameter determines the disk.

## 3. An exact collision across all three minimum counts

[The construction](spectral_collision.py) produces three rational clouds of 4,480 distinct positions each, all centered. For the **unweighted** coordinate matrix \(Y\) with rows \(p_i^T\), direct rational arithmetic verifies in every case

\[
 Y^TY=\frac{1155213646878222141}{500000000000}I_2 .
\]

Both singular values are approximately 1520.00897818 mm in all three cases. The same pair remains identical after division by \(\sqrt{4480}\). This is an exact equality across clouds, independent of input order.

| Minimum proven at 1.5 mm and also at 5% of each radius | Turns over two seconds | Active tangents | Outer radius, mm | Continuous error upper, mm | Lower certification |
|---:|---|---|---:|---:|---|
| 1 | 0, 0, 1 | 0.3 | 32.261 | 0.496 | Count starts at one |
| 2 | 0, 1, 5 | 0.2082 each | 45.988 | 0.224 | One-active hull exclusion through 2.5 mm |
| 3 | 1, 5, −3 | 0.3 each | 126.096 | 1.040 | Two-active extent exclusion through 7 mm |

The active indices are 1.54. Inactive slots have tangent zero and index one. Use 6 mm gaps, a 190 mm detector distance and an axial centered input. These are constant-rate witnesses. The lower exclusions also hold for programmable motion under the same optical prior. The cited readings are synthetic, chosen to demonstrate indistinguishability of these summary statistics.

**How the collision works.** A quarter-turn of the common time parameter rotates every active face by a quarter-turn modulo whole turns. Complete each quarter cloud by all four rotations. The centroid vanishes and the Gram matrix is isotropic. Nonuniform sampling allows the third cloud to visit the outer field while placing many readings near its inner radius. To match total quadratic energy exactly, vectorize the third quarter cloud as \(u\). For each desired other quarter cloud \(v\) use

\[
 v'=u-2\frac{u^T(u-v)}{\|u-v\|^2}(u-v).
\]

This rational reflection preserves \(\|u\|\). The script applies a small common rational rotation and certifies the actual resulting clouds against the entire continuous exact-Snell trajectories. Sampling alone would not prove the upper bounds. As a further consequence, on a sufficiently fine common rational lattice these clouds give a binary raster collision. The program checks distinct horizontal coordinates and distinct vertical coordinates within each cloud. Each binary occupancy matrix on that lattice has 4,480 nonzero singular values all equal to one, since it has at most one occupied location per row or column. This last argument is about sparse ideal masks and does not require materializing a huge raster.

## 4. Which matrix was decomposed?

* **Coordinates or a mask.** The preceding examples disprove a general rule from those singular values alone. They do not rule out other feature maps or the use of singular vectors.
* **A time Hankel matrix.** A sum of \(k\) distinct complex exponentials with nonzero amplitudes gives rank \(k\) at sufficient length by Vandermonde factorization. Exact Snell refraction produces additional harmonics. The [existing shift obstruction](../../theory/exact_shift_module_obstruction.md) proves generic rank 100 for a one-active rotor over 200 scalar readings in the older prior. Its particular input tilt exceeds the December bound. An unordered drawing also offers no chronological sample sequence with which to build that Hankel matrix.
* **The Jacobian of a scanner fit.** Small singular values quantify directions of weak local sensitivity. A [local conditioning argument](../../direct_inverse_2026_12_22/seed.md) uses normal rows and endpoint constraints. Full rank near one fitted scanner leaves open the existence of a different scanner elsewhere. A separate [timed spectral test](../../positive_majorant_2026_12_13/README.md) can exclude candidate speed regions when the clock is available.

## 5. Formal scope and replay

[SingularBounds.lean](SingularBounds.lean) proves seven statements including the weighted scalar variance bound, the 2×2 spectral inequality with an outward discriminant bound, exclusion for **any trace admitting a supporting line at every spot**, and the weighted extent algebra. The [log](SingularBounds.log) records the checked source hash. [Three additional theorem checks](Oval.md) prove the supporting-line property from the normalized optical representation and scalar derivative bounds. The derivation of those scalar hypotheses and the optical extent bounds are separate project dependencies. The minimal disk support argument is given above in writing. The Lean code does not formalize the Python verifier.

Run from this directory with Python 3.11. The arithmetic checks need no external Python packages. The Lean replay requires a built Mathlib compatible with Lean 4.33.0.

~~~powershell
python -B -S field_svd.py
python -B -S spectral_collision.py
python -B -S -m unittest -v test_svd
python -B verify_svd.py --mathlib-root PATH_TO_BUILT_PROJECT
python -B verify_oval.py --mathlib-root PATH_TO_BUILT_PROJECT
~~~
