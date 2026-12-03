# Workpiece to one verified scanner

The standard solver entry point now uses the [two-sided decision procedure](../total_decision_2026_11_18/README.md).
It takes any finite rational sampling schedule and returns a scanner or a
full-prior NO certificate. This page documents its original 200-sample
accelerators and previously saved rational witnesses.

The same command now uses profiled geometry, slow-rotation proposals, and
full-prior time-series inequalities. [Phase 2 results for 200 spots](../practical_2026_11_18/README.md)

Given 200 timed workpiece positions and a hard error allowance \(\epsilon\), find **one** physical scanner whose screen coordinates match every reading within that allowance. The solver starts with the original eighteen-parameter prior for the coupled vector-Snell model. Its acceptance criterion is

\[
\max_{0\le k<200,\;j\in\{x,y\}} |F_j(\theta,k/20)-y_{k,j}|\le\epsilon .
\]

The installed prisms retain their physical order. Positive transmission and forward surface traversal are checked at every measured time. Error is in native screen-length units, separately on each axis. The input needs a timestamped scan.

## Verified results

| Coupled synthetic workpiece | Requested \(\epsilon\) | Certified upper bound on the largest error | Scanner with all 18 coordinates |
| --- | ---: | ---: | --- |
| [Six-decimal scan](../continuation_2026_10_13/roundtrip_demo/scan_input.json) | \(5\times10^{-7}\) | \(4.849376\times10^{-7}\) | [Verified scanner](six_decimal_witness.json) |
| [Small-radius scan](../certificate_engine/spotcheck/synthetic_fullvector_record.json) | \(10^{-5}\) | \(5.980201\times10^{-6}\) | [Verified scanner](small_radius_witness.json) |
| [Noisy synchronous scan](../global_2026_11_18/corotation_scan.json) | \(10^{-5}\) | \(6.172278\times10^{-6}\) | [Verified scanner](synchronous_witness.json) |

For the six-decimal scan the maximum bound occurs on \(x\) at sample 62. The earlier ambiguity result on the synchronous scan also supplies feasible scanners. Here the ordinary numerical fitter found a scanner for it directly. All three searches used the observations, clock and allowance. The input reader ignores archived hardware, old answers, and any supplied local box. These are results on three records; they give no population success rate.

## Run the solver

From the repository root, the following commands find a scanner and independently rerun the outward-rounded checks on the saved scanner.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/continuation_2026_10_13/roundtrip_demo/scan_input.json
python -S -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/continuation_2026_10_13/roundtrip_demo/scan_input.json --check research/full18/feasibility_2026_11_18/six_decimal_witness.json
~~~

Use `--epsilon 1/100000` to specify or override the allowance, and `--output scanner.json` to save the result. Each of the three saved YES results contains its exact rational chart, the eighteen settings displayed in native units, the worst error bound and the remaining slack. Use the exact chart for replay. Printing fewer digits of the settings can change the fit at small \(\epsilon\).

A record can use `timestamps` and `observations` as in the synchronous input above, or `samples` with `sample`, `time_exact`, `x`, `y` as in the six-decimal input. Both formats use times \(k/20,\ k=0,\ldots,199\). The allowance may be declared in `observation_error_per_coordinate_exact`. Decimal or fraction strings preserve exact values.

* **YES** gives a scanner and a hard bound for all 400 errors. Its reported slack also gives an entire set of records that scanner fits at the same allowance: each of the 400 readings may independently change by up to that slack.
* **NO** requires a full-prior obstruction. For example, at error 1 a first spot of \((0,700)\) already violates a proved bound on the initial vertical deflection.
* If these accelerators finish without a certificate, the solver continues the two-sided algebraic proof search.

## How it finds a witness

For a moving trace, the general finder estimates three signed rotor frequencies from the observations and tries their six physical assignments. It fits the coupled finite-angle model over the broad priors. Its last step uses linear programming on the local Jacobian to reduce the **largest** of the 400 errors, and checks each proposed step on the nonlinear trace. On the six-decimal scan the initial least-squares fit missed the requested worst-coordinate budget. The minimax refinement brought it inside. A matrix-pencil route handles slowly moving traces and can propose solutions with several hardware settings held at trial values. A synchronous route tries a further family. Any admissible settings may be tried when looking for a witness. Only the final full physical check accepts it. [General finder](blind_fit.py) · [Slow-scan finder](profile_fit.py) · [Witness checker](witness.py)

Exact flat-stack and rotating-circle constructions also handle some boundary fits, including nonconstant records at \(\epsilon=0\). The flat-stack formula covers a full square of target positions and near-constant records whose error bands contain one such position. The direct infeasibility inequalities apply over the whole original prior. [Existence theory and derivations](feasibility_theory.md) · [Exact tests](impossibility_checks.py)

The complete existential decision is available in principle for finitely encoded rational or algebraic inputs. When a strict physical scanner fits with error **below** \(\epsilon\), physical admissibility and continuity give a neighborhood of witnesses. A fair dense search in the optical chart with increasing verification precision can therefore find one, even at a speed collision. In particular this holds for every exactly generated physical workpiece at every positive allowance. When the best fit lies exactly on the error boundary, algebraic equality and strict physical admissibility can matter. [Exact inverse theorem](../theory/global_inverse_completeness.md)

Use `--verify decision.json` to replay either verdict saved by the current solver. The optional `--exact-seconds 30` caps the parallel NLSAT accelerator. The driver checks any algebraic scanner on all rows and requires an independent contradiction to return NO. The exhaustive search continues after an accelerator reaches its budget. Numerical proposals use NumPy/SciPy. The saved rational witness checks and direct constructions use the Python standard library.
