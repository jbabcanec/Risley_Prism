# Figures and tables of the paper

December 30, 2026. This folder holds the computations behind the figures and tables of the paper in [manuscript/edition_2026_12_30](../../../manuscript/edition_2026_12_30/README.md): the lines of a scan and their third-order expansion, the amplification of errors, two setups with twelve common positions, an evaluation of the stored blind test, the operating limits, and one model for the four measured scans of the Thorlabs bench.

No search was run on new random scans. The evaluation of the blind test reads the 193 stored fits of [recover24_2026_12_29](../recover24_2026_12_29/README.md). The seven scans without an accepted fit were not looked at.

[computations.md](computations.md) states the settings of all computations of the paper and lists the program and the record of every figure and table. It is Note 5 of the supplement, and [third_order.md](third_order.md) is Note 4.

## Model

[trace.py](trace.py) traces a ray through two or three rotating prisms whose two faces are both tilted. A setup is a list of $6m+6$ pure numbers for $m$ prisms: rates in turns per exposure, entrance and exit slopes at time zero, indices, screen distance and gap in prism thicknesses, slope and offset of the incident beam. The offset is given on a plane two thicknesses before the first vertex. Derivatives are taken with a complex step. The program agrees with the two earlier ray traces of the project to $1.5\times10^{-13}$ thicknesses ([trace.log](trace.log)).

The reference setup is the one of the proofs: rates 0.065, -0.095, 0.035, wedges of 10.8, 11.0 and 9.6 degrees, indices 1.475, 1.525, 1.500, screen at 41.67, gap 2.67, beam tilted by 1.8 degrees and displaced by 1.2.

## Commands

Python 3.11, NumPy, SciPy, SymPy, mpmath and gmpy2. Run from this folder. Every command ends within 25 seconds on one thread.

| Command | What it computes | Output |
|---|---|---|
| `python -B trace.py` | comparison with the earlier ray traces | [trace.log](trace.log) |
| `python -B third_order.py` | symbolic and numerical checks of [third_order.md](third_order.md) | [third_order.log](third_order.log) |
| `python -B lines.py` | lines of the reference scan, spectrum of a scan with errors, order test | [lines.log](lines.log), `lines.json` |
| `python -B index_lines.py` | change of the lines with the index at fixed deviation and shape | [index_lines.log](index_lines.log) |
| `python -B amplification.py table` | worst-case amplification of every quantity for four beams | [amplification_table.log](amplification_table.log), `amplification.json` |
| `python -B amplification.py known` | the same amplification when indices, distances or the beam are known from other measurements | [amplification_known.log](amplification_known.log), `known.json` |
| `python -B amplification.py exact` | comparison of the first-order values with exactly traced setups in which one index is held at 1.45 or 1.55 | [amplification_exact.log](amplification_exact.log), `exact.json` |
| `python -B amplification.py tilt` | amplification of the indices against tilt and displacement of the beam | [amplification_tilt.log](amplification_tilt.log), `tilt.json` |
| `python -B shared_positions.py` | two setups with the same positions at twelve exposures | [shared_positions.log](shared_positions.log), `shared_positions.json` |
| `python -B blind_errors.py` | errors of deviation, wedge and index in the 193 stored fits | [blind_errors.log](blind_errors.log), `blind_errors.json` |
| `python -B prediction.py` | pointing of the 193 fits at 13,824 combinations of rotor angles | [prediction.log](prediction.log), `prediction.json` |
| `python -B operation.py` | timing, angle, blur and servo limits, start-up of the measured scans | [operation.log](operation.log) |
| `python -B thorlabs.py asbuilt` | one model for the four measured scans, with fewer and more free numbers | [thorlabs_asbuilt.log](thorlabs_asbuilt.log), `thorlabs.json` |
| `python -B thorlabs.py wedge`, `gap`, `holdout`, `swapped`, `lines`, `home` | the same model with an imposed wedge or gap, fitted to three scans, with exchanged motors, its spectral lines, and its start angles | `thorlabs_*.log` |

## Results

**Lines.** The reference scan has 25 lines above the largest effect of the errors, 0.0026 thicknesses. All of them are of first or third order. Changing one index from 1.45 to 1.55 at fixed deviation and shape changes the smaller lines by at most 0.00008, 0.0004 and 0.0009 for the three prisms.

**Amplification.** $\rho$ is the largest change of a quantity when no coordinate of the scan changes by more than one unit, to first order. It is a linear program with 400 two-sided conditions. Two setups that fit the same scan within $\varepsilon$ differ by at most $2\rho\varepsilon$ in that approximation. For the reference beam it is 13, 11 and 25 for the relative deviations and 1763, 362 and 152 for the relative wedges. If the indices, the screen distance and the gap are known from other measurements, both fall to 1.1, 0.21 and 0.27. Known distances alone leave the wedges at 634, 344 and 124. The first-order values for the indices agree within 6 percent with exactly traced setups over the whole range from 1.45 to 1.55: the first index can be raised from 1.475 to 1.55 without a change of more than 0.000085 in any coordinate.

**Blind test.** The median relative error is 0.00064 for the deviation and 0.014 for the wedge. The fits point correctly also at rotor angles that did not occur in the scan: the largest difference over all angles has the median 0.00084 thicknesses, and 183 of 193 fits stay within the tolerance of 1/300 everywhere. In the ten others one prism, or one prism relative to another, made at most 0.303 turns during the scan. None of the 180 fits in which every prism and every pair made at least half a turn exceeds the tolerance.

**Measured scans.** Six numbers shared by the four scans reproduce the 1721 printed markers with an RMS distance of 0.87 percent of the scan radius, with catalogue values for wedges, glass and thickness: two start angles, the screen distance, the gap and the two coordinates of the origin. The markers have no recorded times, so the distance is measured to the curve.

## Corrections made on the way

1. The first fit of the measured scans stopped before its minimum, because the gap stayed in the step after it had reached its lower limit. Numbers at their limits are now held, and all logs of `thorlabs.py` come from the corrected program.
2. With the slope and the offset of the beam freed, both run to their limits while the RMS distance only falls from 0.87 to 0.86 percent. The four scans do not determine them. The model of the paper therefore keeps the beam on the axis.
3. The program `lines.py` now lists the short third-order formula of the paper next to the full expansion.
4. The pointing of the 193 fits was first sorted by the slowest of all combinations of the three rates up to order three. The ten fits beyond the tolerance already stand out when only the prisms and their pairwise differences are counted, so `prediction.py` now uses these six numbers.

## Limits

- The amplification is a first-order quantity. The comparison with exact setups follows one family of setups that starts at the given one. It does not bound the distance to setups far away.
- The half turn in the statement on pointing is an observation on 193 fits and not a theorem.
- The gap of the measured scans ends at its lower limit of 0.05 thicknesses. A gap of 0.5 gives an RMS distance of 1.5 percent.
- The measured scans fix the product of deviation and distance and not the factors: wedges scaled by any factor between 0.4 and 0.8 fit equally well, with 0.776 percent. With freed wedge angles the assignment of the two motors is not determined either.
- The start-up of the motors was read from the markers under the assumption that they are equally spaced in time.
