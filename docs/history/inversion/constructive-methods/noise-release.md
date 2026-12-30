> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_NOISE_RELEASE_2026_09_22.md)

# Preserve native-sample correlation before bounding the inverse

September 22, 2026. This is a restriction-removal result for the existing
conditional twelve-shape map. It does not close practical full18 recovery,
prove blind entry, or validate an optical observation record.

## What changes

The old composition bounded each extracted monomial coefficient separately,
then multiplied those independent bounds by the absolute inverse matrix.
All of these coefficients come from the same samples. Taking absolute values
that early discards their common linear structure and its cancellations.

The new calculation multiplies the shape readout, wedge normalization and
Chebyshev-to-monomial conversion FIRST. Only the final row is bounded. Its
matrix products and squared row norms are exact rational calculations; square
roots are enclosed from above with integer arithmetic. The existing interval
coefficient Jacobian and optical remainder bounds are unchanged.

At the original broad box, with distance radius 0.1, this improves the
conditional physical-map contraction from 0.502587 to 0.296153 at
epsilon=1/16. At epsilon=1/8, whose largest nominal wedge is about 0.895
degrees, the old bound 1.502981 did not certify contraction; the new bound
0.876243 does. All phases are allowed, but the six rotor parameters remain
fixed and exact in this theorem. All twelve shape parameters vary.

On the inner half-box the sufficient hard position-noise threshold for native
error strictly below 0.001 is any value strictly below 8.78674e-12 at epsilon
1/8 (also subject to the reported invariant-box allowance). This is still
stringent and is not a useful all18 laboratory specification. It is a better
bound on the same kind of theorem, not an extension of the tiny-wedge complete
chain to these angles.

## Exact row-norm argument

Let T_a be the tensor Chebyshev polynomial indexed by a, |a|<=4, and let
s(a) be its number of nonzero components. The normalized sample column is
W_a=2^(s(a)/2) T_a/sqrt(200). At the certified DFT witness W*W=I, for every
fixed set of phases; the sine axis is a fixed phase shift. In the previously
certified speed neighborhood use sigma_min(W)>=gamma=1-522 r_N.

Let B be the integer conversion from the 35 Chebyshev coefficients to the
20 monomial coefficients of total degree at most three. Degree-four columns
are retained in B: their lower-degree monomials cannot be discarded. With
D_epsilon the monomial-degree scaling, define, for shape coordinate i and
axis a,

    h_(i,a)^2 = sum_m [(C_(i,a) D_epsilon^-1 B)_m]^2 2^s(m).

The normalized 200-sample noise vector has norm at most eta when every
sample error is at most eta. Therefore the shape update's noise error is

    |delta beta_i| <= eta [h_(i,x)+h_(i,y)]/gamma.

For the Taylor derivative error, apply the identical row norm to each
axis's uniformly bounded derivative samples before summing the two axes.
Consequently, with outer shape radii r_j,

    q_i <= q_(coefficient,i)
           + sum_a h_(i,a)/gamma * sum_j sup|dR4_a/dbeta_j| r_j / r_i.

This gives the ordinary invariant-box and local contraction proof, with a
smaller noise gain and remainder contribution. There is no statistical
noise assumption. The bounds follow the existing ivx A-fp contract.

The code also accepts degree-six projection with a separately proved
sampling singular lower bound and explicit scope. The degree-four DFT
orthogonality theorem is NOT automatically reused for degree six. That
extension must be composed with its own sampling and Taylor certificates.

## Controls and limitations

The control independently reconstructs Chebyshev coefficients by their
recurrence, checks exact squared monomial row norms (32 and 28), checks a
signed cancellation, verifies the DFT label certificate, and recomputes the
physical coefficient/tail composition at four declared wedge scales.
The inconclusive epsilon1/4 and epsilon1/2 cases remain in the report.

Whitening the coefficient Jacobian using the actual sample-noise quadratic
form supplies another floating inverse proposal. That proposal is independently
recertified, rather than trusted. It reduces some noise terms but worsens the
whole-box coefficient contraction enough that the tested broad-box accuracy
allowance does not improve. The report preserves that negative comparison.

No optical scan was generated, fitted or validated. Arithmetic of a complete
numerical solver and initialization of unknown rotors remain separate.

- [Implementation](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/constructive_noise_release.py)
- [Reproducible control](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/constructive_noise_release_control.py)
- [Saved bounds](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/constructive_release_2026_09_22/noise.json)
