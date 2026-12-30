# Solvability, uniqueness and missing timestamps

December 13–14, 2026 · One-screen, coupled three-prism model

**A scan can be solvable without identifying its original scanner.** The first question is whether any allowed scanner can reproduce all the spots together. The second asks how different the allowed explanations can be. The number of points alone cannot settle either question for every input.

This note uses the [October model](../REPORT.md) or the [December ranges](../proof_search_2026_12_03/TARGET.md), always with the exact sampled optical and traversal conditions. The timing contract matters.

| What survives in the data | What the theory says |
|---|---|
| Known timestamps | [Seventeen distinct exposures](../passive_uniqueness_2026_12_13/clocks.md) generically identify the ordered sampled faces and static optics. The original 20 Hz clock also fixes the speeds. Other clocks can have exact aliases. |
| Order and equal spacing, no clock rate | Use one step rotation per motor. Seventeen exact positions generically determine the optics and those three rotations. The step duration and absolute speeds cannot be separated. |
| An unordered set from consecutive equal exposures | [Eighteen exact positions](unordered.md) generically determine the sequence up to reversal. The starting end and the clock scale need separate information. Eighteen is a sufficient count. |
| Unknown, independently varying real times | [Seventeen exact positions](untimed_exact.md) generically determine the optics, relative times and speed ratios up to a common shift, scaling and possible reversal. Genericity here applies jointly to the times and scanner. |
| Completely free times and a positive error allowance | With unlimited waiting, [strict feasibility](free_times.md) depends only on whether one common static optical setup can reach every error box. Motor speeds become arbitrarily poorly determined. Exact boundary contact needs separate care. |

The last three rows are new research arguments building on the previous [passive identification theorem](../passive_uniqueness_2026_12_13/README.md). They require independent review. The unordered proof has an [exact arithmetic check](check_instantaneous.py). The real-time argument uses a [common-arc theorem](arcs.md) based on Ax's theorem on differential fields. They do not supply a fast implementation or assign a genericity verdict to an individual workpiece.

## 1. Why adding points cannot guarantee universal recovery

At axial launch through the first vertex the beam hits that vertex regardless of the first wedge angle. On the physical branch the deflection after the first prism is
\[
                 \delta=\arcsin(n_1\sin a_1)-a_1 .
\]
Choose a small positive deflection and vary the positive wedge angle near an interior value while taking \(n_1=\sin(a_1+\delta)/\sin a_1\). The entire exiting ray is unchanged at each orientation. With the same first rotation and unchanged later stages, all screen positions agree for all times. Small active wedges and interior distances give strict traversal for every orientation by continuity from flat wedges. The first internal ray also traverses normally. Indices can be kept in the common interior of the two priors. All three rotors can turn at distinct nonzero speeds.

This exact obstruction survives unlimited samples and a perfect clock. An air element gives another obstruction because changing its speed has no optical effect on admissible rows. With measurement error, adding readings can narrow the compatible set, but cannot distinguish settings that agree identically.

## 2. What “time invariant” can mean

For phases \(\phi\) in radians and speeds \(N\) in turns per second, put \(t'_i=A+B t_i\). The substitution
\[
         N'=N/B,\qquad \phi'=\phi-2\pi A N/B
\]
keeps every physical face at its observed orientation. \(B>0\) preserves chronology. \(B<0\) reverses it. This symmetry holds for the actual scanner model whenever both parameterizations meet their priors. A restricted initial phase sector refers to a specified origin and must be checked after changing it.

With ordered equal steps, use the first exposure as the phase reference. Write \(U_j\) for its face vector and \(R_j\) for a two-by-two rotation. All rows obey
\[
                          u_j(k)=R_j^k U_j .
\]
The clock is absent from these equations. The cosine and sine of each rotation satisfy one unit-circle equation, so all positions, signs and tolerances can be imposed by real polynomial constraints. There is no need to estimate a clock rate in the feasibility test when it is unrestricted and all phases at the first exposure are allowed. If the interval is \(\Delta\) seconds, possible speeds are
\[
     N_j=(\arg(R_j)/(2\pi)+m_j)/\Delta,\qquad m_j\in\mathbb Z .
\]
Every rotation triple is realizable for some common \(\Delta>0\) under the symmetric upper speed limits, by choosing principal turns and a sufficiently long interval. A known upper limit on \(\Delta\), a motor reference or an external start-phase constraint can change the answer. Do not silently relax one of those constraints. With a known first exposure at the original phase origin, impose its phase bounds directly.

Even the *ratios* of physical speeds can vary if whole turns are hidden between exposures. Ratios follow from turns per exposure only after restricting to one unaliased representative. For freely timed generic real observations the exact affine conclusion uses the stronger independence conditions of [the real-time proof](untimed_exact.md).

## 3. Solvability without uniqueness

For a specified timing model and coordinate error \(\epsilon\) let \(C_\epsilon(y)\) contain every allowed explanation passing strict physical traversal and the inclusive coordinate bounds at all readings. If time is unknown, include its allowed variables. To ask about the hardware alone, project onto the hardware coordinates or the chosen time-invariant quantities.

| Finding | Meaning |
|---|---|
| No element of \(C_\epsilon(y)\) | Impossible at this tolerance under this model. |
| At least one element | Solvable. One fully checked setting suffices. |
| Two elements with different hardware | Solvable and ambiguous. |
| No two elements differing in a requested quantity, and at least one fit | That quantity is determined. Other parameters may remain free. |
| An incomplete search | Undecided. Failure to find a fit does not prove impossibility. |

For hard measurement bands it is often more useful to test whether two explanations can differ by more than a prescribed amount than to demand literal uniqueness. Use two copies of the same feasibility constraints, with a strict separation predicate on their parameters. For a native coordinate with a fixed allowed estimation error \(r\), a pair separated by more than \(2r\) rules out any single estimate within \(r\) of both. If no such pair exists for any coordinate, midpoint estimates of coordinate ranges work for a nonempty set in ordinary interval coordinates. A circular angle crossing a cut needs its own circular convention.

The [existing decision theorem](../total_decision_2026_11_18/README.md) covers arbitrary rational timestamps and rational data, including exact equality. The same logic works for the rotation-step model above with algebraic inputs. Impose the same unknown optics in every row and one rotation per motor, then eliminate the unknowns. For an unordered even-clock record take the finite disjunction over assignments, or use binary assignment variables with every row and column sum one. A bounded number of unknown skipped ticks gives another finite disjunction. All these tests are decidable in principle, including tolerance contact. A proof can be prohibitively expensive. The old timed command does not itself implement the new unordered or free-time reductions.

Equivalently let \(e_*\) be the infimum of the maximum coordinate error over all valid scanners under the timing model. For the algebraic problems one can compute the threshold and a flag for attainment by projecting onto the tolerance. Above it the answer is YES, below it NO, and at equality the flag decides. This formulation does not assume a unique minimizer. When arbitrary waiting is permitted, the [free-time theorem](free_times.md) still computes the infimum, but the same algebraic argument no longer decides every exact contact.

## 4. A limitation on any practical promise

At a fixed positive tolerance with a strictly fitting solution and no bound on waiting times, the free-time construction allows motor triples dense in the allowed speed box while using exactly the same static optics. This rules out stable speed recovery in that contract even for a record with a unique generic exact explanation up to clock changes. A bound on total duration, the exposure spacing, a motor reference or another physical clock measurement can carry information that the positions alone lose. The actual bench model and what is known about its timing should therefore be stated before interpreting a feasibility or recovery claim.
