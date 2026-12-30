> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_BLIND_COMPATIBILITY_2026_09_22.md)

# Broad speed recovery followed by physical scan compatibility

For records passing its execution checks, the new composition removes the
narrow speed-center requirement and accepts hard per-axis input discrepancy
**1e-5**. Its returned physical scan has
discrepancy below **2.042008e-5**, within the declared output tolerance
**2.1e-5**. Input and output tolerances are different. This result seeks one
compatible physical explanation and does not promise true hardware accuracy.

The hardware prior remains the existing inner half box: epsilon=1/16,
largest nominal wedge about0.45 degrees, distance radius0.05, gap radius
about0.02877, and narrow remaining hardware/beam coordinates. Native phases
lie in[-17,17] degrees. The physical wedge signs are declared(+,+,-).
The speed class is now broad:

- each signed speed has absolute value between0.3 and3.5 Hz;
- distinct signed speeds differ by at least0.5 Hz;
- their circular separation modulo1 Hz is at least0.02 Hz.

No unknown speed center, phase, or prism ordering initializes the method.
The original full hardware prior, speed collisions, and all other excluded
speed configurations are not covered.

## Finite construction

The absorbed-cubic physical envelope writes the complex scan as an arbitrary
constant plus three exponentials and a bounded arbitrary remainder.
The effective main amplitudes include their positive fundamental cubic
terms and retain exactly the physical phases, with a half turn added for a
negative wedge. The normalized pointwise remainder is below0.000984293 at
the stated input noise.

Centered Hankel pencils at lags1 and20 produce three unordered signed speed
estimates. Short-lag localization selects the long-lag aliases. The finite
certificate puts the matched frequency vector inside an l2 ball of radius
0.0005 Hz. Sixteen frequency Gauss-Newton updates of the three-tone plus
constant profile enter a0.00005 Hz ball; sixteen further updates give

    frequency l2 error <= 1.984459929e-5 Hz,
    midpoint phasor-phase l2 error <= 0.000563752496 radians.

These bounds charge an execution error of at most1e-12 Hz in l2 at every
frequency update. Each component is bounded by its corresponding l2 cap. The phase readout
allows an additional1e-8 radians of arithmetic error. The proof does not
require the quartic nuisance-profile rank condition.

For each of the six assignments of recovered tones to physical prisms,
subtract the half turn belonging to a negative wedge and unwrap the
midpoint phase near the native[-17,17] degree chart. Discard assignments
whose reference native phases lie outside that chart enlarged by the
certified phase/frequency errors. The correct assignment survives.

At every surviving reference, form an affine model of the complete physical
scan. The hardware reference is the declared shape prior center. Its step
box has twelve half-box shape radii, three midpoint-phase radii and three
frequency radii. Intersect each frequency step with the native[-3.5,3.5] Hz
prior. This keeps the true correction even when a true speed is an endpoint
and its estimated center lies outside the prior. Minimize the largest
absolute affine discrepancy over each step box.

Choose the box-feasible candidate with the smallest certified affine
residual upper bound. The correct branch supplies the compatibility bound;
any selected branch has no larger affine discrepancy. Thus the algorithm
does not have to identify which physical ordering generated the scan.
There are at most six convex programs, each with19 variables,800 sample
inequalities, and36 coordinate bounds.

## Complete physical residual and domain

The physical second-order interval bound covers all phases, all speeds and
all200 native sample times. Its affine Taylor remainder includes both the
physical Hessian and the second-order trigonometric phase/frequency chain.
For the rotor and shape radii above it gives

    R <= 5.190037566e-6.

The step phases are stored as exact rational midpoint turns. Converting the
radian radius outward with pi_lower, then back with pi_upper for the
physical remainder, is included. No irrational coordinate is silently
stored as an exact floating value.

If the affine-surrogate error is a, the correct-branch LP objective gap is
g, and the output-representation forward error is o, the selected output
satisfies

    output residual <= eta + 2*(R+a) + g + o.

Taking a=g=o=1e-8 gives the claimed2.042008e-5 bound. Every surviving branch
has native phase magnitude below17.135686 degrees, and the clipped speed
steps stay in[-3.5,3.5]. The remaining hardware and beam bounds are explicitly
checked. The rounded returned system also remains in the original native
prior. Wrong branches are not allowed to evade these physical constraints.

## Arithmetic and execution status

The affine-value/Jacobian allowance is discharged uniformly by192-bit
dyadic interval AD of the exact physical formula, including the phase and
frequency chain. The native output allowance is also discharged:96 finite
validated inverse-sine bisections produce rational wedge/beam angles, while
the other coordinates and the midpoint-to-origin phase conversion remain
exact rational. Any later binary64 conversion needs its own error check.

The LP implementation proposes a solution using HiGHS and independently
checks its box-feasible residual and a normalized support-function dual
bound with exact rationals. A successful per-input check certifies the gap
g. There is no proved bound on numerical LP runtime or guarantee that every
proposal will pass. A failed gap check is inconclusive. Only the correct
branch needs the specified gap to prove the common bound; all selected
candidates need a certified affine residual and exact box feasibility.

The new
[`frontend_arithmetic.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/frontend_arithmetic.py)
replaces the frontend exact-execution premise with per-record checks.
Rational Hankel projection/compression residuals and interval unit-node
eigenvector residuals certify the proposed blind speed estimates, without
trusting SVD/eigensolver accuracy. Integer interval arithmetic then encloses
all32 exact frequency updates and charges their verified errors. A rotated
interval LS amplitude checks the proposed phase without trusting atan2.
The accepted pencil estimate must enter the existing0.0005 Hz frequency
ball. Universal frontend acceptance and runtime remain unproved; failures
are inconclusive. The derivation and nonoptical controls are in
[`FRONTEND_ARITHMETIC_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FRONTEND_ARITHMETIC_2026_09_22.md).
No optical observation,
optical solver execution, or optical LP was generated or evaluated here.
The1e-5 input benchmark is provisional research context, not a supplied
detector specification.

## Evidence

Run `python experiments/constructive_blind_compatibility_control.py`.
The output is
`experiments/results/constructive_turbo_2026_09_22/blind_compatibility.json`.
It binds the two frequency stages, physical Hessian, rational phase boxes,
native prior checks, affine/output arithmetic, and full residual bound.
Separate nonoptical exact branch controls retain the correct assignment
and true corrections after phase unwrapping and asymmetric speed clipping.

The relevant implementation files are
[`constructive_blind_compatibility.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/constructive_blind_compatibility.py),
[`constructive_blind_rotor.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/constructive_blind_rotor.py),
[`constructive_residual_release.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/constructive_residual_release.py),
[`affine_validated_arithmetic.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/affine_validated_arithmetic.py), and
[`affine_compatibility_lp.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/affine_compatibility_lp.py).
The earlier fixed-speed-center compatibility theorem remains recorded in
[`CONSTRUCTIVE_RESIDUAL_RELEASE_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_RESIDUAL_RELEASE_2026_09_22.md).
