> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_RELEASE_2026_09_22.md)

# Larger-wedge constructive release: what closes and what remains

The user's instruction is to remove the restrictions that made the preceding
full18 tolerance theorem impractical. The immediate objective remains one
admissible explanation of the observed scan. Global uniqueness is deferred.

The present result removes the microscopic-wedge requirement from an
initialized finite **mathematical** correction chain. It covers a declared
family near 0.45-degree wedges with all eighteen coordinates varying. It
does not establish practical full-prior recovery. In particular, the inverse
execution arithmetic is not yet certified for this new chain, no optical
observation record was evaluated, and the declared speed/hardware priors
remain narrow. The older tiny-wedge chain retains its separate arithmetic
certificate; its numerical-execution result cannot be transferred here.

## The structural changes

1. [Correlated noise bounds](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_NOISE_RELEASE_2026_09_22.md) multiply
   the coefficient inverse through the polynomial conversion before taking
   absolute values. Independent absolute-value bounds had erased useful
   cancellations. A covariance-weighted preconditioner is independently
   recertified on the complete declared shape box.
2. [Rotor refinement](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ROTOR_RELEASE_2026_09_22.md) uses the 35
   real quartic polynomial coefficients per axis and a six-coordinate
   frequency/phase fit. The sharper exact Gram and finite derivative bounds
   give a usable Gauss-Newton neighborhood. Observed DFT phases and the
   declared speed centers initialize that neighborhood without true rotors.
3. [The hardware readout](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_COUPLING_RELEASE_2026_09_22.md) cancels
   the linear phase response and the leading frequency-tangent response.
   This avoids multiplying those errors by the worst general noise gain.
4. Subtracting the current full-model Taylor remainder before every rotor
   refit removes its fixed truncation bias. The final composition retains
   twelve separate shape errors, one maximum frequency error and one
   maximum midpoint-phase error instead of assigning every coordinate the
   largest shape error.

These changes improve the mathematical bounds at a fixed wedge size. They
are neither empirical recovery results nor statistical error estimates.

## Declared family and data contract

Use the original 200 ideal-grid timestamps and the exact forward model.
Set epsilon=1/16. In the normalized shape coordinates

`beta=(alpha1,alpha2,alpha3,n1,n2,n3,d,g,px,py,sigmax,sigmay)`,

the center and outer radii are precisely those in
`physical_jet_tolerance.json`, `startup_boxes[-1].certificate`. Actual wedge
sines are epsilon times alpha. The largest nominal wedge is about0.45deg.
The true shape belongs to the inner half of that outer box. Thus, for
example, true distance varies over100 +/-0.05 and gap over6 +/-0.02877;
the beam sines vary by about1.6193e-5. The first glass index varies by only
about0.0001209. These are significant remaining calibration assumptions:
many prior coordinate ranges are already narrower than native0.001.

True speeds lie within5e-6Hz of(3.1,1.2,.1), with the declared physical
order and wedge signs. Native phases lie within +/-17deg. All18 coordinates
vary, but this is not the original full18 prior or blind speed localization.
The separate rotor-entry lemma supports a larger speed window; the composed
result uses5e-6 because its hardware readout has a smaller certified domain.

Input error eta means a hard per-axis bound on the total discrepancy from
the exact ideal-grid model. It includes any admitted measurement, timing,
model and input-representation discrepancies. It is not a standard deviation.
No physical unit conversion or detector specification has been assumed.

## Explicit initialization and finite recurrence

Start shape at the declared center and speeds at their declared centers.
Use the observed signed centered DFT fundamentals to initialize midpoint
phases. At the selected noise bound below, the Euclidean scaled rotor seed
error is below0.00017424, inside the structured refit's radius0.001.
Here the six scaled coordinates are `(midpoint_phase,20*speed)`.

Run sixteen structured quartic Gauss-Newton updates. Then subtract the
exact fourth-order remainder evaluated at the declared shape center and
the estimated rotors, and perform sixteen more rotor updates. Uniform
tail derivatives compare this remainder with the unknown true remainder.
The resulting scaled rotor error is below2.627e-9, giving maximum frequency
error at most5e-10Hz and maximum midpoint-phase error at most5e-8 radians.
The starting shape error is at most half the outer radius in every
coordinate. No unknown true coordinate is supplied to the initializer.

Write the nonnegative error vector as

`e=(|beta_j-beta_true_j|/r_j for j=1..12, f/1e-9, p/1e-7)`.

The simultaneous hardware correction and tail-corrected rotor refit obey

`e_next <= M e + g eta + z`

componentwise. Here z includes the finite inner-iteration transient, not
floating arithmetic. The report stores every entry of M, g and z as an
exact rational with outward display bounds. Its maximum row sum is below
0.485978. The radius-half joint error box is invariant at the selected eta.
The estimated speed and fixed-witness phase gauge remain in the oblique
readout's domain. Each cached rotor refit starts within radius0.0001 and
satisfies its record-perturbation gate.

The control propagates a constant term and an input-noise coefficient
separately for120 outer updates, with sixteen Gauss-Newton updates per
refit. It rounds the *bound calculation* upward to2^-160. That rounding
certifies these recurrence calculations, not the execution of the inverse.

The sufficient input bound is approximately7.62958e-12 per axis. The control
chooses nine tenths of the smallest accuracy, invariance and DFT-entry cap;
the limiting native-accuracy cap is about8.47731e-12. Its final mathematical
output has all18 native errors below0.001; the largest bound is0.0009,
attained by distance. Gap error is below0.00044468. These bounds include
the analytic conversion from shape coordinates and midpoint phase to native
parameters, but not numerical output rounding.

The separately derived full-record residual bound is below4.45413e-5 per
axis. This uses full physical derivatives rather than only projected
agreement. It is much larger than eta and exceeds the provisional practical
benchmark1e-5. There is no claim of output residual<=eta on arbitrary noisy
data, nor a claim that parameter accuracy alone establishes that residual.

Reproduce the composition with

`python experiments/constructive_joint_release14_control.py`.

Its evidence is
`experiments/results/constructive_release_2026_09_22/joint14.json`, including
the complete error matrix, startup certificates, final eighteen errors,
scope flags and source hashes. The earlier three-coordinate composition
in `joint.json` is retained as a comparison, not added to the new result.

## A real noise limit, distinct from reconstruction

The [physical pair proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_PRESEED_RELEASE_AMBIGUITY_2026_09_22.md)
constructs two admissible exact systems whose distances differ by0.0022.
Their wedge angles compensate exactly for the leading distance dependence.
Exact eighth-order coefficient differences and rigorous remainder derivatives
bound their complete physical scan separation uniformly over all rotor
states; no observation record is generated.

At about0.45deg, a hard per-axis error2e-9 can already hide which of these
two distances generated the data. At about7.18deg,9e-6 is sufficient for
the corresponding pair. Both systems can therefore explain one mathematical
record at the existing1e-5 benchmark, while no estimator can have distance
error below0.001 for both possibilities. This is a finite-noise limit on
accuracy to the generating hardware, not a noiseless uniqueness result.

The result does not obstruct the user's immediate compatible-candidate
objective: either member explains that record. It means the project must
keep candidate compatibility and certified accuracy to the generator
separate. Better conditioning bounds cannot remove this physical limit.

There is also an exact rank failure of the unrestricted degree-six
polynomial nuisance fit inside the declared phase box. It rules out that
particular all-phase refinement argument, not the physical inverse. Higher
orders must preserve physical structure instead of treating every polynomial
coefficient as independent.

## Outstanding work

The immediate practical reconstruction milestone is still open. The main
remaining restriction is entry from a useful speed/hardware range, followed
by deterministic whole-record compatibility at an attainable error level.
The new mathematical chain also needs its own validated inverse arithmetic,
native output rounding and useful execution evidence. The original full
prior is not covered. No archive recovery count or manuscript claim changes.

The component and composition controls use exact algebra and interval
enclosures, with the existing explicit `ivx` A-fp contract. They do not
evaluate optical records, run a recovery campaign, benchmark runtime or
establish a new global uniqueness theorem.
