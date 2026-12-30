# Decide whether one scanner can draw a pattern

This is the executable for the **coupled full-vector three-prism model**. The output is one physical setting and a schedule, a replayable proof of impossibility, or a report of how much search remains unresolved. All eighteen settings can vary. The question is existence. A successful program need not resemble a particular instrument.

**New uniform result.** Every finite list in the centered **162 mm radius disk** admits a December scanner with positive error allowance and enough free exposure time. The [proof and interval checks](wide_proof.md) use all three wedges. For \(m\) readings and \(\epsilon>0\) mm a sufficient deadline in seconds is

\[
 T=(m-1)\frac{\lceil400/\epsilon\rceil+1}{3.5}.
\]

A shorter scan can work. For the inner 78 mm disk the [two-active-wedge construction](../disk.py) gives the smaller sufficient deadline \((m-1)\lceil200/\epsilon\rceil/3.5\) by starting at the first hit. Neither bound is the time taken by the computer.

## Default search for assigned December clocks

The [14 + 4 method and paired results](../regular/README.md) cover supplied rational timestamps and ordered grids under the December ranges. The solver varies fourteen directional parameters and fits the four shared geometry settings by [linear projection](projected.md). The [interval cover](fiber_cover.md) can exclude boxes of directions by proving that no shared geometry is possible. A verified scanner is one solution. The existence question does not identify the generating hardware.

The default zero extra margin requires the requested tolerance. Besides ordinary rational scanners, the verifier now accepts an [exact root in a box](contact.md), an [implicit circular scanner or algebraic proof](algebraic.md), and complete fourteen-dimensional exclusions. A root box identifies a real scanner by equations and a verified inclusion. Its rounded center can miss the target. Use `--classic` for the previous bounded eighteen-variable search. The original coefficients, three-prism order and travel requirements apply throughout.

## Reduce an assigned record

Add `--compress` to a December timed input or an ordered grid. The solver keeps the original assigned times, including the normalization of the full grid. At the default zero margin, it can remove redundant coordinate constraints. An omitted time can still fail a travel check. With `--margin .0005` the solver may use an explicit extra 0.5 µm per coordinate to thin the record further and restore physical traversal. Give the same margin to `--verify`.

A scanner must pass replay on the full input. YES meets the original tolerance, RELAXED uses the additional allowance, and a verified NO on a subset proves NO for the full input at its original tolerance. If a subset search is inconclusive the solver can use the remaining budget on the full data. The [clock analysis and example](../complexity/README.md) explain the size bound and why running time can still increase.

## Run and check

Use Python 3.10 or newer from the repository root. Install NumPy and SciPy for fast proposals. The standard library suffices for the interval checker, the rational constructions and the outer subdivision. The optional November backend has its own [requirements](../../total_decision_2026_11_18/README.md).

~~~powershell
$dir = "research/full18/realizability_2026_12_22/engine"
python -B research/full18/solve_scan.py "$dir/example.json" -o proof.json
python -B research/full18/solve_scan.py "$dir/example.json" --verify proof.json
~~~

The command creates a new receipt file. Omit the output option for JSON on stdout. The [included receipt](example_receipt.json) can be checked against [example.json](example.json) without running the search. For a fully rational construction, add either option pair below to the first command.

~~~powershell
python -B research/full18/solve_scan.py "$dir/example.json" --no-numeric --construct
python -B research/full18/solve_scan.py "$dir/example.json" --seconds 0 --construct
~~~

For a timed CSV use columns x,y,time or x_mm,y_mm,time_s. For an untimed CSV omit the time column. An optional index is a label only. Supply the allowance with --epsilon. For JSON use decimal numbers or quoted fractions. Times are seconds from the phase origin and the error is inclusive in each coordinate. The default prior is December. In Python the same API accepts integers, fractions and decimals. Floating input uses the decimal string of the supplied value.

~~~python
from research.full18.realizability_2026_12_22.engine import Problem, solve, verify

p = Problem([(0, 0), (120, 30), (0, 0)], "0.01", deadline=30000)
r = solve(p, construct=True)
assert r["status"] == "YES" and verify(p, r)
~~~

| Timing information | JSON input | Meaning |
|---|---|---|
| Times known | timestamps array, optionally mode timed | Values stay assigned to their rows. Ties and negative offsets are allowed. A supplied deadline requires every time in [0,T]. |
| Common unknown clock | mode grid | First tick is zero. Optional ticks are strictly increasing integer indices from zero. Default indices are consecutive. |
| Free times | mode free or omit mode and timestamps | Distinct, nonnegative exposures. Default order follows the input. |
| Unordered | ordered set to false | Permits any row assignment for grid or free. Receipt times are always returned in input row order. |
| Duration limited | deadline | Latest permissible exposure from phase zero. Omit for unlimited waiting. |

For a grid with last tick \(K>0\) and deadline \(T>0\), one can stretch any feasible clock to step \(T/K\) by slowing each motor proportionally. Without a deadline one turn increment is represented modulo one in \([-1/2,1/2]\). A step of \(1/7\) seconds realizes all such increments under the 3.5 Hz speed bound, also for missing integer ticks. A singleton uses time zero. This normalization preserves existence and does not identify the original speed.

The scanner fields are speeds in turns/s, wedge tangents r1 to r3, starting phases in turns, refractive indices, final screen distance, common gap, launch tangents tx and ty, and source offsets. Rational strings preserve the witness exactly. Keep the order of the three optical elements. The two [priors](../Wedge_Solvability.tex) have different physical ranges. No aperture, motor acceleration, prescribed dark trajectory, minimum shutter spacing or extra hardware constraints are assumed. Ordinary receipts require physical traversal at the exposures. The wide-disk theorem also proves continuous transmission for its exact design.

## What a receipt means

| Result | Meaning | CLI exit |
|---|---|---|
| YES | Every exposure passes the original allowance and strict optical guards. | 0 |
| NO | A necessary condition fails or a full exclusion proof has been established. | 0 |
| UNKNOWN | Search limits reached with surviving possibilities. No mathematical verdict. | 3 |
| RELAXED | A program was certified within the additional allowance explicitly requested via --margin. The original question remains undecided. | 4 |

Supply the same input and any overrides, including --margin, when verifying. The replay command exits 0 on accepted evidence, 1 on invalid evidence and 2 on input errors. It checks the exact problem digest, timing, prior and evidence. Run metadata are informational. A replay of UNKNOWN is rejected. Validate external receipts within appropriate resource limits. Proof replay can cost as much as the original proof search.

* The default budget is 5 seconds and 2,048 hardware boxes. Control it with --seconds and --boxes. Checks occur between operations. Preprocessing, imports, individual numerical operations and full proof replay can overrun a time budget.
* --construct enables the direct rational disk fallback after fast search. The fallback has no wall-clock limit. Outside its assumptions it returns control to the interval search.
* --uncapped with a positive --margin runs the [two-tolerance search](search.md) without time or node limits after the fast stage. The rejection threshold remains the original error. The extra allowance must be chosen explicitly.
* --uncapped with zero margin is available for both priors on timed or ordered-grid records. December continues to the [polynomial certificate search](algebraic.md) after its bounded fast stages. October calls the existing [exact algebraic decision](../../total_decision_2026_11_18/README.md). Both replay the resulting proof. The December route requires the default engine when running uncapped with no extra margin.
* Uncapped searches can use prohibitive memory or time. The general exact finite-deadline analytic algorithm in the [research note](../Wedge_Solvability.pdf) is separate. Arbitrary exact contact, especially with missing times, has no general fast decision here. No measured-data recovery rate follows from these tests.

## Engineering checks and earlier timings

The table below records the original engine run. The [paired comparison](../regular/README.md) uses the updated solver and includes a separate replay in its end-to-end times.

Run these from the repository root. The benchmark pins numerical threads to one. The command-line solver does the same in its process. Library calls leave thread policy under caller control.

~~~powershell
python -B -m unittest discover -s research/full18/realizability_2026_12_22 -q
python -B -S research/full18/realizability_2026_12_22/engine/wide_proof.py
python -B -m research.full18.realizability_2026_12_22.engine.benchmark --baseline
~~~

[Recorded timings](benchmark_results.json) use Python 3.11.4, NumPy 1.26.4 and SciPy 1.10.1. Each main entry contains three warm repetitions after one warmup. The timing starts with a parsed Problem and ends with a receipt, including the checks needed to issue it. The raw columns are total solve ms, time spent checking numerical proposals within that total, and a separate JSON round trip plus fresh evidence replay. Imports and input parsing are excluded. The benchmark uses controlled synthetic records and geometric patterns. The results are examples, with no population estimate.

| Input | Rows | Outcome | Median computer time | Last exposure |
|---|---:|---|---:|---:|
| Timed, December | 200 | YES | 35.59 ms | 9.95 s |
| Same timed record, October | 200 | YES | 40.29 ms | 9.95 s |
| Unknown equal step with deadline | 200 | YES | 36.31 ms | 9.95 s |
| Unknown individual times with small timing perturbations | 200 | YES | 107.52 ms | 9.95 s |
| Geometric pattern inside 78 mm | 200 | YES | 45.36 ms | 1,541.99 s |
| Larger row count inside 78 mm | 2,000 | YES | 641.12 ms | 1,541.84 s |
| Geometric pattern reaching 124.6752 mm | 200 | YES | 99.62 ms | 1,972.93 s |
| Same wider pattern, rational fallback | 200 | YES | 1,418.84 ms | 2,271,755.09 s |
| Ordered pattern with 0.1 s deadline | 200 | NO by necessary condition | 11.09 ms | — |
| Opposite targets at ±197 mm | 2 | NO by exhaustive interval cover | 156.83 ms | — |
| Two-node budget at zero tolerance | 1 | UNKNOWN | 1.19 ms | — |

For a matched **10 µm Euclidean** requirement on the same 200-row inner pattern, the reference builder took 14,792.967 ms in one run. The new solver took 45.265 ms median over three runs including certification. Its tighter 7 µm coordinate threshold implies Euclidean error at most \(7\sqrt{2}<10\) µm. This observed ratio of about 327 applies only to this construction and input. The main table uses the ordinary 10 µm coordinate requirement.

See [search logic](search.md), [necessary conditions](exclusion.md) and the [new uniform disk proof](wide_proof.md) for scope and verification.
