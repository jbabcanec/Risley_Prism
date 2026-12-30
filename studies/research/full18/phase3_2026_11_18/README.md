# What the two slow scans and the altered spot tell us

Both formerly missed slow scans now have verified scanners at their original coordinate tolerance of 0.00001. Four fresh short arcs with nearly saturated measurement bands also passed. The original one-spot perturbation on the 20 Hz clock remains open at 0.0000005. Its best *proven upper bound* is now 0.00001314757. The distinction matters because one fitting scanner settles existence, whereas ruling one out requires accounting for every optical configuration in the prior. [Slow-scan witnesses](ordinary_slow_decisions.json) · [Edited-scan bounds](local_edit.md)

## Why the slow scans failed

During a fraction of a revolution, several pieces of hardware can draw nearly the same smooth bend. The 200 readings determine its displacement, slope and curvature much better than they determine the three individual rotation rates. On case 11 the old method already estimated the smooth positions to about 0.00000000000001 and still failed to find a physical realization. On case 15 it rejected a recoverable smooth arc during noise removal. Increasing the old time budget let it exhaust the same unproductive proposals. [Phase 2 controls](../practical_2026_11_18/README.md)

For errors close to the upper and lower measurement walls, the new search resolves possible error signs across an entire time series by dynamic programming on overlapping seven-point windows. It then estimates leading rotation rates from derivatives, explores different combinations of three signed rates and fits the observable time dependence of the coupled scanner. Directions that barely affect the early time dependence can still be varied to bring every coordinate inside tolerance. Every candidate is checked on all 400 raw coordinate bands and on the physical transmitted branch. Global minimization of the sign-decoding objective is exact for its stated surrogate. Only final ray verification proves a scanner exists. [Algorithm, assumptions, irregular clocks and replay](slow.md)

| Blind 200-spot test | Result at the requested tolerance |
| --- | --- |
| The two Phase 2 misses, using the integrated practical solver | YES in 27.63 and 22.40 s. Both were used in development. [Scanners](ordinary_slow_decisions.json) |
| Four fresh slow systems, frozen wall-based proposer, 60 s per workpiece | Four YES in 12.76, 12.37, 9.83 and 11.02 s. All 400 coordinates passed fresh replay. [Receipts and input hashes](holdout_results.json) |
| Fifth workpiece with mixed bounded errors | The frozen two-wall proposer returned no scanner in 0.97 s. Only about one coordinate in eleven had an imposed near-wall error. [Same frozen evaluation](holdout_results.json) |

The first four fresh workpieces have 400 errors of magnitude approximately 0.0000099999 for their generating scanner. This tests a demanding positive-witness search. It supplies no matching global lower bound on the optimum. All source charts used to construct the workpieces were withheld from the searches.

For general bounded errors a second search fits a low-degree polynomial
inside measurement strips and corrects candidate hardware against the
largest original-coordinate errors. Its development used separate
workpieces. It verified three of four, including an irregular clock
and errors with a partial bias. The ordinary solver then found scanners
for two fresh systems with interior and time-correlated errors in 7.25
and 5.64 s. The original mixed-error holdout still defeated the combined
solver, which exhausted its proposals in 42.71 s on a 60-second budget.
Across seven distinct fresh workpieces, six have blindly discovered and
replayed scanners. All seven are known feasible from their generators.
The two suites are intentionally small and selected to challenge different
noise assumptions. [Strip method and development controls](mixed_band.md) · [Fresh noise controls](noise_results.json)

## Why the ordinary single edit is harder

The six-decimal reference scan has a physical witness at 0.0000005. Change only horizontal reading 97 by adding 0.00003. A signed sum of selected measurements can cancel the linearized effect of moving all fourteen optical coordinates and bound the remaining curvature. At fixed optics the same four geometry coordinates enter every reading affinely. Maximizing the verified expression over sixteen geometry corners includes every source position, gap and screen distance. [Projection and rational replay](local_edit.md)

In the larger tested optical box the true maximum-coordinate error is at least 0.00001046681. In the smaller nested box it is at least 0.00001314363. A scanner found from the edited observations alone proves the unrestricted optimum is at most 0.00001314757. The smaller box therefore brackets its own optimum within 0.00000000393. The lower bounds depend on the optical box. A separate diameter bound rules out a further portion of the wedge and distance envelope, leaving the rest open. [Conditional certificates](local_edit_result.json) · [Physical scanner](local_upper.json)

I also removed the optical boxes and submitted the influential 18 and 33 sample rows directly to the exact nonlinear real solver over the full prior. Both 30-second solver budgets expired. The integrated practical solver exhausted its proposals on the original tolerance, and returned a scanner at 0.0000132. Neither the residual nor the timeouts settle the smaller tolerance. [Unrestricted exact probes](edit_exact_results.json) · [Integrated decisions](ordinary_edit_decisions.json)

## When one changed spot can already be ruled out globally

On a uniform 20 Hz clock spanning both sides of time zero, start with a
small moving circle and replace just its central spot by a high vertical
reading. All 199 unchanged spots come from one verified scanner. The
replacement spot also has a verified stationary scanner. Taken together,
the 200 spots are impossible. A weighted comparison of the central
reading with symmetric neighboring readings cancels part of the unknown
rotation and uses the physical limit on initial prism phase. It proved
NO in 0.234 s. The vertical change is large, about 202 native units.
A separate positive-time test superimposed a 48-reading oscillation on
the archived small-radius scan and produced a full-prior exclusion in 0.048 s.
[Signed weights and proof](global_action.md) · [Exact controls and certificates](global_action_results.json)

The single-edit control is also available in the workpiece command's JSON
format. [200 timed spots](phase_origin_workpiece.json) · [Full-prior NO for direct replay](phase_origin_no.json)

The scanner's three refractions give a stronger certificate when two observation times are very close. A three-variable rational cover proves that a spot within screen radius 24 forces the first refraction away from criticality, and radius 34 does the same for the second. The resulting motion estimate covers the entire eighteen-coordinate prior and works at larger radii with weaker bounds. In a moving scan with the same one-coordinate edit of 0.00003, placing a second exposure ten femtoseconds away gave a global best-error bracket from 0.0000149696 to 0.0000150001. Both sides replay, and an independent blind search also found a scanner on the feasible side. The original record has 0.05 s between exposures. [Derivation and controls](endpoint_motion.md) · [Both decisions](pulse_fs_results.json)

Precision also affects what a universal time promise could mean. Holding the original 199 other spots, clock and positive tolerance fixed, there are arbitrarily close rational settings of the edited coordinate with opposite exact verdicts. Reading arbitrary-length input can itself take arbitrarily long. This leaves open the practical question for the finite precisions of ordinary sensors. [One-coordinate boundary argument](ordinary_boundary.md)

## Run and check

The public command uses the new methods automatically and continues to the complete exact search when necessary. Run these commands from the repository root.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/phase3_2026_11_18/pulse_fs.json --output decision.json
python -S -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/phase3_2026_11_18/pulse_fs.json --verify decision.json
python -B research/full18/phase3_2026_11_18/holdout.py --replay research/full18/phase3_2026_11_18/holdout_results.json
python -B research/full18/phase3_2026_11_18/holdout.py --noise --replay research/full18/phase3_2026_11_18/noise_results.json
python -S -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/phase3_2026_11_18/phase_origin_workpiece.json --verify research/full18/phase3_2026_11_18/phase_origin_no.json
python -S -B research/full18/phase3_2026_11_18/local_checks.py --replay research/full18/phase3_2026_11_18/local_edit_result.json
python -S -B research/full18/phase3_2026_11_18/motion_checks.py
~~~

All benchmarks use synthetic workpieces from the coupled vector-Snell scanner. Timings are local wall-clock measurements. The complete algorithm guarantees eventual decision on finite rational inputs with unrestricted resources. No uniform practical runtime has been shown.
