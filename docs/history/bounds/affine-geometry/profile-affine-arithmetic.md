> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILE_AFFINE_ARITHMETIC_2026_09_22.md)

# Arithmetic for the full-prior five-coordinate correction

The finite arithmetic allowances for the proposed full-record affine
correction are small uniformly over the broader hardware family:

    affine value/Jacobian midpoint error < 5.684695e-54,
    final native-output rounding error < 1.893599e-26.

Both bounds are per output coordinate and hold at every sample time. They
therefore also bound the maximum-coordinate record error. Declared
allowances of 1e-8 for each operation are more than sufficient. This is an
arithmetic theorem; it does not run a physical inverse iteration, recover
the seven free hardware coordinates or rotors, or establish LP acceptance.
The earlier source-first iteration's feasible-update arithmetic allowance
and its final clipped-source arithmetic allowance remain separate premises;
this result closes only the LP value/Jacobian and native-output allowances.

## Uniform affine enclosure

The exact stored shape coordinates have the order

    (A1,A2,A3,n1,n2,n3,d,g,px,py,sigma_x,sigma_y).

Here epsilon is one, so A is the physical wedge sine. The uniform reference
box contains signed wedges |A_i| <= 1/80, the full native glass, distance,
gap and source ranges, and both beam sines in [-0.43,0.43]. The glass upper
endpoint is the exact stored binary64 value of 1.8; the rational lower
enclosure 13/10 includes the stored lower endpoint. The allowed affine
steps satisfy

    |delta A_i| <= 7e-6,
    |delta px|, |delta py| <= 7e-5.

All other shape, frequency and midpoint-phase steps are zero. The seven
free hardware coordinates and rotors remain fixed throughout this
five-coordinate correction.

The existing `uniform_affine_arithmetic` computes a width bound for each
192-bit interval evaluation of the exact physical value and its analytic
Jacobian. It encloses every rotor state in [-1,1], rather than evaluating
sampled optical observations. Exact rational interval midpoints define the
LP's affine surrogate. For each row, its error is bounded by the value
width plus the sum of derivative widths times allowed step radii. Using
whole widths avoids any dependence on a half-width convention.

## Native output at prior boundaries

The earlier local output theorem required an inner-half box. That theorem
is not used here. Each of the five inverse-sine readouts instead has a
validated degree interval after 96 rational bisection steps. The uniform
interval width is below 7.573065e-28 degrees.

For wedges the native degree prior is [-18,18]; for beams it is [-25,25].
If the inverse-sine interval intersects its native prior, clipping the
interval midpoint to that prior leaves the output inside the interval.
Thus the error remains bounded by the interval width, including at native
endpoints. An interval missing the native prior is rejected. Every exact
native input passes the intersection test.

Glasses, geometry, sources and speeds retain their exact rational values
and are checked against their native bounds. Phase representatives are
reduced by exact integer full turns, which changes no rotor state; the
resulting representatives must pass the native [-18,18] degree check.
No later binary64 conversion is part of this certificate.

The shape path from the stored sine coordinates to the rounded native
output lies in a separate full-hardware box with |A_i| <= 1/79 and beam
sines in [-0.43,0.43]. The wedge enlargement exceeds the proved rounding
error. Native beam clipping stays inside the beam box because a validated
trigonometric enclosure proves sin(25 degrees) < 0.43. Both endpoints,
and hence the segment between them, lie in this convex box.

An interval AD gradient on that enlarged box transfers the five sine
coordinate errors to the full optical output. This yields the stated
1.893599e-26 record bound. No local hardware margin or interior-native
assumption is needed.

## Reproduction and scope

- [`profile_affine_arithmetic.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/profile_affine_arithmetic.py)
- [`profile_affine_arithmetic_control.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/profile_affine_arithmetic_control.py)
- [`profile_affine_arithmetic.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/constructive_turbo_2026_09_22/profile_affine_arithmetic.json)

The control proves both uniform bounds and checks four nonoptical scalar
angle-boundary examples, including refusal when an interval misses the
native prior. It does not execute the callable physical record kernel or
the complete native-vector conversion. The original generic arithmetic
module is unchanged. Source and dependency hashes are saved with the
certificate.

The root agent independently audited the broad reference and step domains,
epsilon-one normalization, fixed rotors, exact phase conversion, native
boundary clipping, enlarged gradient box, and output-error transfer. Its
independent control rerun passed; the audit scope is saved in the report.
