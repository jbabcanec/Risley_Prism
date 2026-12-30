# Constructive recovery from an unordered finite scan

[Implementation](propose.py) · [Numerical tests](test_propose.py) · [Blind protocol and replay](propose_battery.py) · [Settings and all outcomes](propose_scores.json)

An input consists of unordered planar coordinates in millimetres and a Euclidean distance allowance. No timestamps, order, launch settings, center, winding numbers or count are supplied. The optical path can stop at any point. A positive answer supplies an ordered scanner, a duration and one translation that together reproduce the target in both directions. It has no authority to exclude another scanner.

## Local geometry of the inverse

Let \(C_p(s)\) be the spot with parameters \(p\), including the two translation coordinates, at window progress \(s\) in \([0,1]\). Use signed total turns in place of motor speeds. Suppose this map is \(C^2\) in a neighbourhood of a valid scanner and its entire progress interval. Assume

1. The velocity \(v(s)=\partial_s C_p(s)\) never vanishes.
2. Both endpoints have unique preimages, and parameters with a unique image preimage are dense in the interior.

These conditions permit a finite number of transverse crossings. Let \(S_p=C_p([0,1])\), \(g(s)=D_pC_p(s)h\), and let \(\nu(s)\) be either unit normal at \(s\).

**First variation.** The Euclidean Hausdorff distance between the two unordered images satisfies

\[
d_H(S_{p+\tau h},S_p)=|\tau|\,L(h)+o(|\tau|),
\qquad
L(h)=\max\left\{\|g(0)\|,\|g(1)\|,
              \max_{0\le s\le1}|\nu(s)^Tg(s)|\right\}.
\]

**Upper bound.** For a perturbed point at \(s\), try the unperturbed point at

\[
s'=\operatorname{clip}_{[0,1]}
\left(s+\tau\,\frac{\langle v(s),g(s)\rangle}{\|v(s)\|^2}\right).
\]

Away from clipping, Taylor expansion cancels the tangential component with a uniform quadratic remainder. If clipping occurs, \(s\) is within \(O(|\tau|)\) of an endpoint. The tangential correction now removes a fraction between zero and one of the tangential component. The residual norm is at most \(|\tau|\) times the full endpoint norm plus \(O(\tau^2)\). For the other direction use the negative of the same correction, matching an original point to a perturbed one.

**Lower bound.** Fix a uniquely represented interior parameter. Compactness and uniqueness make every nearest parameter converge to it as \(\tau\to0\). Local nonzero velocity and the upper bound force that shift to be \(O(|\tau|)\). Projection on the original normal eliminates the entire first-order effect of this unknown shift. The resulting lower bound is \(|\nu(s)^T g(s)|\) after dividing by \(|\tau|\) and taking a lower limit. Use density and continuity to take the supremum. At the left endpoint any nearby in-window shift is nonnegative. If \(\tau\langle v(0),g(0)\rangle\le0\), the perturbed endpoint cannot remove any first-order tangential discrepancy by a shift on the old curve. If the sign is positive, take the original endpoint and match to the new curve. The right endpoint reverses the signs. This gives the full norms for both. The expansion is uniform over unit directions \(h\) by compactness of that sphere and local Lipschitz continuity in the parameters, which gives equicontinuity of the normalized distances.

**Consequence for conditioning.** Form a matrix \(M\) of the two unprojected endpoint Jacobians and one normal row \(\nu^TD_pC_p\) at each of \(m\) interior points. Then

\[
L(h)\ \ge\ \|Mh\|_2/\sqrt{m+2}.
\]

In any fixed parameter chart where \(M\) has full column rank, its least singular value divided by \(\sqrt{m+2}\) gives a first-order lower bound on local shape sensitivity at this scanner. For unknown translation, project the physical columns orthogonally off the span of the two translation columns. The resulting bound applies to every differential choice of translation. Other unobservable directions must also be removed before expecting positive rank. The result is local and concerns continuous traces. The algorithm does not promote a floating-point singular value to a certificate. A cusp, a retraced segment or an endpoint at a crossing can violate the hypotheses.

## Turning this into a solver

1. **Recover candidate traversal order.** Score pairs of nearby displacements by the length of their sum plus a spacing penalty. This favors smooth continuation through a crossing. Keep reciprocal neighbour choices. For rough data a second graph uses the principal axis of local displacements and discards poorly oriented junctions. Join compatible fragment ends while preventing cycles. The second graph scores cubic Hermite bending with a short-join regularizer. All of these steps are provisional. No point is dropped from the final comparison.
2. **Fit unrestricted signed frequencies.** Use the geometric order to suggest alternative progress coordinates from arclength, rank, and a regularized curvature-weighted arclength. Seed a complex exponential expansion with a free constant term. Forward selection scores each frequency after projecting its column off the span already selected. A continuous variable-projection iteration then updates its real-valued frequencies and refits the complex coefficients. The one-tone arc also has a direct circular least squares initialization, with the observation cut suggested by the largest angular gap.
3. **Eliminate progression.** At linear order each point can slide along its local tangent. The minimum squared residual over a free slide is the squared normal discrepancy. Retain full endpoint information and a decreasing tangential penalty in the interior for numerical stability. Update the proposed progress coordinates by the eliminated displacements and enforce monotonicity. The tangent penalty, weights and regularizers are search choices.
4. **Refine the physical scanner.** Seed the active wedges from the paraxial amplitudes and phases, trying physical orders. The exact coupled Snell Jacobian updates signed total turns, face slopes, initial phases, indices and the two beam slopes. Holding these fourteen directional coordinates fixed, position depends affinely on screen distance, common gap, entrance coordinates and the two registration offsets. QR elimination profiles these six columns in each regularized linearized step. Physical verification is independent of the linearization. Inactive proposal slots use index one, a restriction of the heuristic.
5. **Score the whole window.** Compare the proposed path with the original cloud both ways. Also search connected acceptable portions of an extended numerical trace. Moving a window start by \(a\) and changing its length to \(b-a\) adds \(a u\) to the initial phases and replaces total advances \(u\) by \((b-a)u\). No closure condition is introduced.
6. **Prove the result.** Choose a common positive duration respecting the speed bound, convert the proposed values to rationals, subtract the one proposed translation from the original points, and call [verify.py](verify.py). Its interval travel and whole-curve bounds must succeed. Check each returned receipt again before returning it. A successful result is FEASIBLE. An unsuccessful search is UNKNOWN.

The initializer can fail for unresolved crossings, nearly coincident harmonics, irregular sampling, large gaps, broad strokes or substantial departure from its paraxial seed. A complete search would have to include additional slot positions, different initial settings and turns outside the initial spectral range. There is no asserted general runtime or convergence rate.

## Frozen simulated holdout

The new numerical constructor was developed on other generated curves. After fixing the method, seed 93801161 generated 36 independent designs with 12 at each active count. The very same designs were measured twice. The two rows for a given count are paired, with no extra independent subjects.

| Input representation | Active wedges in generator | Verified design | Count agrees with generator | Unresolved |
|---|---:|---:|---:|---:|
| Fine | 1 | 12/12 | 12/12 | 0 |
| Fine | 2 | 12/12 | 12/12 | 0 |
| Fine | 3 | 10/12 | 10/12 | 2 |
| **Fine total** | **All** | **34/36** | **34/36** | **2** |
| 25 µm grid | 1 | 12/12 | 12/12 | 0 |
| 25 µm grid | 2 | 12/12 | 11/12 | 0 |
| 25 µm grid | 3 | 6/12 | 6/12 | 6 |
| **Grid total** | **All** | **30/36** | **29/36** | **6** |

The common allowance was **0.10 mm**. The largest certified upper bounds among successful designs were below 44.66 µm and 62.66 µm respectively. Median wall times for search including proof and replay were 0.336 s and 0.542 s rounded up to a millisecond. Generation, source checks and scoring were outside that boundary. All 72 original scanner witnesses independently passed on their respective point sets. Failures of discovery therefore include genuinely feasible inputs. One quantized two-wedge target was reproduced with three wedges, even though a two-wedge solution exists.

The optical generator chooses the active positions from the three slots, allowing flat glass in other positions. Active total turns have independent signs and magnitudes drawn continuously from 0.35 to 4.5. Wedge tangents range from 0.025 to 0.095, glass indices from 1.405 to 1.545, the screen distance from 72 to 145 mm and the gap from 8 to 13 mm. Source slopes vary by ±0.025 per axis, source displacement by ±2 mm and registration by ±15 mm.

A random blend of arclength and normalized progress followed by a smooth sinusoidal warp determines the sampling law. Coordinates are shuffled and rounded to a 0.0000001 mm or 0.025 mm grid. There are 360 to 4,469 distinct points per fine input, and 262 to 4,407 per coarser input. No timestamps, generator settings, slot labels or order are passed to the constructor. These are simulated sparse screen coordinates. Quantization alone does not model a camera or an extracted publication trace. A working scanner can have different signed rates and a different number of revolutions than the source.

## Reproduce

Run from the Wedge root using Python with NumPy and SciPy. The first command runs six test groups. The second regenerates the input clouds, compares their hashes and replays all stored successful results and generating witnesses. The final command takes a JSON array of x,y pairs in millimetres. The cap parameter controls the initial spectral dictionary only.

~~~powershell
python -B -m unittest research.full18.window_inverse_2026_12_22.test_propose -v
python -B -m research.full18.window_inverse_2026_12_22.propose_battery
python -B -m research.full18.window_inverse_2026_12_22.propose points.json --eps .10 --cap 8
~~~

The battery's **--create** option uses exclusive creation of the score file. Use a fresh copy without that output to run new searches. The saved replay checks individual successful results independently of search. A saved UNKNOWN records an incomplete search and contains no impossibility evidence.
