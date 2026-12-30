> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_CONTINUATION_2026_09_17.md)

# Continued attack: observation bounds, regularity and finite-grid ambiguity

September 17, 2026. The user requested continued attack and deferred target
T10 until T1-T9 are complete. Three mathematical agents and the coordinating
agent worked in parallel. The stopped optical campaigns remained stopped.
No new optical observations, inverse decisions or archive classifications
were produced. The complete inverse remains unfinished.

## 1. Strongest positive result: the observations exclude critical refraction

[ATTACK_OPTICAL_SEPARATORS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md)
proves, on the original full18 closed transmitted relation,

    |Y_axis(t)| <= 50  =>  chi_2 > 3/3250 and chi_3 > 1/25.

All speeds, phases, wedges, glasses, beam coordinates and geometry remain
unknown. A measured coordinate with |y|+eta<=50 supplies this condition.
One coordinate only constrains that sampled ray; applying it everywhere gives
uniform margins for every compatible sampled ray. The coordinate origin and
units are those of the model; arbitrary recentering is not allowed.

The proof retains signed internal propagation. Near critical refraction, the
gain multiplying the unknown upstream position vanishes, while positive gap
and workpiece distances force the observed displacement to be large. This
produces a global necessary constraint directly from finite data.

Forty-eight exact rational/polynomial controls passed. Three independent
mathematical reviews checked the final proof without findings. This is a T5
advance: a whole class of explanations is excluded before finding any inverse.
No observation array was tested against the amplitude condition in this pass.

## 2. Consequence: linear contraction and no sampled critical-closure ghosts

[ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md)
inserts those data-implied margins into the existing interval operator. Its
computed coefficient widths contract as O(rho), replacing the sharp
prior-wide O(rho^(1/4)) rate on the moderate-observation class. All four affine
unknowns retain their complete fibers. No physical midpoint is needed.

The restricted sampled domain is compact and strictly physical. If its entire
compatible set lies inside a proposed output's open native 0.001 box, every
nonempty closed coordinate-violation region has a strictly positive residual
gap. The previous critical-closure counterexample cannot obstruct that result
on this class. Disconnected ambiguity and exact accuracy-threshold equality
remain separate problems.

The explicit conservative T=10 bound still gives 2^714 uniform cells for an
illustrative residual gap of one, versus 2^2058 in the previous unrestricted
bound. These are sufficient partition calculations, not observed costs or
lower bounds; additional physical-domain classification cost is not bounded.
The improved bound is still impractical. T7 remains open. Five hundred
sixty-four exact scalar/recurrence checks passed, with independent proof review.

## 3. A cheap finite-lag test excludes speed/wedge regions

[ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md)
derives

    |F_axis(t+tau)-F_axis(t)|
        <= 2 sum_i V_i |tan(ax_i)| |sin(pi N_i tau)|.

The weights are explicit on proved regular regions. In particular, with all
original nuisance priors and sum_i |tan(ax_i)|<=.08, simultaneous rotor returns
within .001 turns imply coordinate increments below .322212. Larger observed
increments, after their deterministic allowances, exclude the entire region.
An exact three-variable LP bounds the right side across a speed/wedge region.
Multiple retained lags constrain the same unknown system.

This handles collisions and needs no hidden frequency basis or inverse fit.
It is a necessary test, not complete localization. Its useful neighborhood
bounds need the stated envelope. Exact simultaneous returns are excluded by
positive observed increments even outside that envelope.

Two hundred twenty-five exact controls passed. Review corrected a strict sign
at zero speed to a weak inequality; the initial proof/report and the correction
binding are preserved. No saved observations were used to tune these bounds.

## 4. New obstruction: nonconstant noiseless ambiguous scans with every prism moving

[ATTACK_FINITE_DATA_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_FINITE_DATA_2026_09_17.md)
constructs an explicit strictly physical native parameter cube. At exact times
k/20 and speeds N_i=10/3, all samples repeat six joint rotor configurations.
The thirteen-dimensional cube maps into twelve scalar observations.
Borsuk-Ulam supplies opposite boundary systems with identical entire grid
records and native distance .02. Every scan in this cube is nonconstant;
all wedges lie between .99 and 1.01 degrees and every speed is nonzero.

Thus some noiseless ideal observations force every estimator to have worst
native error at least .01. More samples on that same exact grid do not remove
the obstruction. The pair is proved to exist; its coordinates and common scan
were not computed. The theorem does not classify every observation in the cube.
Seven-state examples and generic local fibers are also derived.

The literal stored timestamps are a different contract. Exact scalar timestamp
analysis and prior sensitivity bounds give a separate midpoint allowance below
4.506e-12, or clean-endpoint allowance below 9.012e-12, for mathematical outputs
at those stored times. Floating optical outputs still need their own discrepancy
certificate. Nearby distinct speeds receive a finite-noise corollary, not a
noiseless uniqueness counterexample away from collisions.

One hundred thirteen exact scalar controls passed. Two independent reviews
checked the proof and its time-contract distinctions without findings.
This advances T6 and rules out unrestricted uniqueness claims in T5.

## 5. What the outside literature does establish

[ATTACK_GENERIC_SAMPLING_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_GENERIC_SAMPLING_2026_09_17.md)
specializes [Sontag's analytic identification theorem](https://arxiv.org/pdf/math/0111135):
on a connected full18 family with a common strict analytic time interval,
37 generic distinct measurement times distinguish every pair with different
whole position traces. Exact whole-trace equivalences remain. The specialization
was independently reviewed against the primary theorem.

This does not certify the existing grid, any particular list of floating
timestamps, parameter uniqueness, noise tolerance or an inverse algorithm.
Sampling redesign is an optional route; the original observation contract has
not been replaced.

## What remains

T5 now has genuine observation-dependent large-region exclusions. Combining
these into complete global localization is still unsolved: broad ordinary
parameter regions survive both the critical and return tests. T6 has stronger
obstructions and resolves one boundary problem on a declared observation class,
but no complete exceptional-case decision method. T7 has an improved exponent
and cheap regional tests, but no useful all-case runtime bound.

The next mathematical attack is on the remaining regular, non-returning
compatible regions: derive coordinate bounds or coupled signed inequalities
strong enough to account for every distant explanation. The results here
do not justify restarting an optical recovery campaign.

T10 remains deferred. Historical counts are unchanged: 504 saved recoveries
and 15,255 admissible archived specifications without a saved recovery.
No new archive ledger, manuscript finalization or population claim was made.
