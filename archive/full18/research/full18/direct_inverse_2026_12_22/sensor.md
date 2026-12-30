# Recovering geometry from a noisy stroke

[Proposal code](sensor.py) · [Unit tests](sensor_test.py) · [Development diagnostic](sensor_development.py) · [Blind pipeline](recover.py) · [End-to-end battery](battery.py)

The sensor stage uses an unordered set of thresholded pixel centers and the calibrated pixel pitch. A picture supplies spatial support. Neither method requires sample order, a time for any mark, a spin ratio, or an identification of the original wedges.

**The acceptance target remains every foreground center.** A sparse ridge and a numerical fit are proposals. The pipeline verifies the two directed distances between the full continuous coupled Snell trajectory and the original calibrated foreground, with the original three-pixel allowance. The tests on whole edges include points between the rays used for optimization. Numerical failure has no exclusion value.

## Subpixel guide

1. Translate the lattice to a small padded mask and thin it. A local estimate of stroke width comes from the distance to the twelfth foreground neighbor. For a long strip, a ball of radius \(r\) contains approximately \(2 r w\) pixels of a strip of width \(w\).
2. Gaussian first moments give the displacement toward the ink center. With tangent angle \(\theta\), the normal part of a complex displacement \(d\) is \((d-e^{2i\theta}\overline d)/2\). The local Hessian supplies the doubled angle. Retain a quarter of the tangential part to limit endpoint shrinkage.
3. At skeleton tips, test for one-sided, narrow support. Estimate a rounded cap center and fit a robust local quadratic graph to the foreground itself. Up to two well-separated tips use the fitted positions, tangents and second-order correction in their immediate neighborhoods. These graph samples belong only to the guide.
4. Apply one further normal correction to the unordered guide, downweighted at points with weak directional evidence. Its magnitude is capped at 0.7 pixels. Crossings may still merge strands. Very short, non-lattice or unusually large inputs fall back to the supplied set.

The guide gives the existing geometric searches an alternative to the earlier ridge. It cannot certify which branches meet or whether a stroke is closed. A hidden endpoint, several nearly coincident arcs or a filled region can defeat the local estimates.

## Full-mask correction

A candidate carries signed total turns, home phases, optical parameters and an image translation. The model is sampled on its own straight phase segment. The procedure queries nearby model edges for each pixel and the nearest pixel for each sampled model point. No correspondence persists from one iteration to the next.

At regular locations it projects differences and the optical Jacobian onto the model normal. Endpoint and near-stationary residuals use the radial direction of the miss. The centered optical Jacobian separates common translation. First a damped least-squares phase reduces typical residuals. The second phase minimizes a regularized local upper envelope. With \(d_i\) the signed normal residual and \(G_i\) its scaled derivative, the local model is

\[
\min_{h,s}\quad s+\tfrac12 h^\mathsf{T} R h,
\qquad |d_i+G_i h|\le s.
\]

Start with 48 large residuals and add newly exposed competitors in up to four solves. Recompute nearest geometry after each parameter update. This finite local approximation can underestimate an excursion, switch branches, or miss an improvement. The correction replaces a candidate only when its dense numerical score improves. The original candidate remains available to the independent verifier.

## Development evidence

These diagnostic samples were used for method development. They differ from the archived and fresh camera batteries. They measure separate components of the method.

On 32 synthetic open scans with two or three active wedges, the diagnostic compared the two estimated tips and their inward tangent directions with the known endpoints, allowing reversal. It used the larger error of each pair. The endpoint diagnostic uses the same landmark routine after either guide.

| Guide | Median position error | Median direction error | Both within 3 px and 10° |
|---|---:|---:|---:|
| Earlier moment ridge | 1.83 px | 8.64° | 20/32 |
| Subpixel guide | 0.96 px | 4.56° | 25/32 |

For another 12 camera scans across the three active counts, the diagnostic perturbed the known scanner's nonzero total turns and phases and added an image shift. **This uses the generating scanner as an initial guess.** It tests whether the geometric corrector can recover from small errors when the main search has already found the right neighborhood. The median dense sampled error went from 3.82 to 1.25 pixels. The full continuous verifier accepted 5/12 perturbed designs before correction and 12/12 after correction at three pixels.

The full program uses blind proposals instead. Only the [battery](battery.py) can measure the combined effect of the proposal sources. No attribution of the end-to-end success count to a single component follows from these diagnostic results.

## Run from the project root

~~~powershell
python -B -m unittest research.full18.direct_inverse_2026_12_22.sensor_test -v
python -B -m research.full18.direct_inverse_2026_12_22.sensor_development
~~~

