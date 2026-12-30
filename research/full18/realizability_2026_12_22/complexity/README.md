# Which clocks make scanner feasibility difficult?

[Clock_Complexity.pdf](Clock_Complexity.pdf) · [LaTeX source](Clock_Complexity.tex) · [Solver guide](../engine/README.md)

This research draft concerns one scanner with all eighteen settings available in the December coupled vector Snell model. Errors are per coordinate. The problem is feasibility. Different acceptable settings need not agree on the hardware that generated a record.

| Question | Result in the draft | Pages |
|---|---|---|
| Which settings enter linearly? | After fixing the other fourteen, both source offsets, the common gap and the final distance obey linear constraints. Five constraints suffice to witness an empty four-dimensional intersection for those fixed directions. | 2 |
| Can a solver run in polynomial time for all prescribed timestamps? | A reduction from [Wrochna and Živný, Theorem 2.6](https://arxiv.org/pdf/1907.00872) gives NP-hardness even with two distinct targets and a 9.5 versus 10.5 µm gap. The integer times have polynomial bit length but grow exponentially in magnitude. The argument also covers assigned sparse ticks with a missing common step. | 3–5 |
| What changes with ordinary, consecutive samples? | On a fixed 20 Hz clock, exact real algebraic decision takes polynomial time in the input size and numerical tick range in principle. The degree grows with the largest tick. | 5 |
| Can a smaller set of exposures control the full scan? | Over a fixed assigned span and with positive extra allowance η, select O(1 + η⁻¹ᐟ²) original observations. The constant depends on the span. A single hardware adjustment controls travel at omitted times. | 6–7 |
| Is the exponent necessary? | For some fixed finite span, deleting any one of N designated rows changes feasibility with a gap of order 1/N². At zero extra error, no universal constant number of original rows suffices. This leaves open other ways of combining the data. | 8–10 |
| What if the solver chooses the exposure times? | The graph construction requires assigned ticks. For free times and positive slack, the duration required for the gap decision can be capped. The [162 mm disk result](../engine/wide_proof.md) still applies with its own assumptions. | 11 |

## Reproduce the checks

From the repository root, use Python 3.10 or newer. The first four checks use standard-library arithmetic and the repository's dyadic interval routines. Use NumPy and SciPy for the full test suite.

~~~powershell
$dir = "research/full18/realizability_2026_12_22"
python -B -S "$dir/complexity/graph.py"
python -B -S "$dir/complexity/fold.py"
python -B -S "$dir/engine/guard_bounds.py"
python -B -S "$dir/check_transfer.py"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B -m unittest discover -s $dir -q
~~~

[graph.py](graph.py) bounds the optical remainder and the drop from colliding graph colors. [fold.py](fold.py) invokes the nine-exposure [Jacobian check](rank.py) and tests the separation constants for the [moving maximum argument](fold.md). The supporting [travel estimates](../engine/guard_bounds.md) use a common gap and two wedge scales.

## Try the reduction

For a small deterministic example, run this in Python from the repository root.

~~~python
from research.full18.realizability_2026_12_22.engine import Problem, solve, verify

p = Problem([("16.415188766", 0)] * 1001, ".0095", mode="grid", deadline=".001")
r = solve(p, numeric=False, compress=True, margin=".0005", boxes=1)
print(r["run"]["support_rows"], r["run"]["original_rows"], r["status"])
assert verify(p, r, margin=".0005")
~~~

The example uses 1,001 synthetic exposures of a stationary point over one millisecond. It selected 353 rows and returned YES after checking the original 1,001 at 9.5 µm. The explicit 0.5 µm margin permits a separate RELAXED outcome. This is a replay check. Preprocessing and full replay can outweigh the saved optical work.

[envelope.py](../engine/envelope.py) selects constraints with rational arithmetic. [support.py](../engine/support.py) preserves the original timestamps, applies a repair if needed, and requests a full witness. An infeasible subset suffices for NO. A search budget can still leave UNKNOWN.

## Matched check with moving prisms

Use the eighteen settings on page 8 in the same order as [benchmark.py](../engine/benchmark.py). Generate the synthetic coordinates with its floating forward routine on 1,001 samples at one microsecond intervals. Supply the exact rational timestamps. Set the tolerance to 0.0095 mm, the extra allowance to 0.0005 mm and the search budget to five seconds in both runs. Enable numerical proposals. The single-threaded timings include solving, a JSON round trip and verifying the result. They exclude data generation and input construction. After one warmup for each mode, alternate the order over three measured pairs.

| Search | Rows used in search | Result on 1,001 rows | Certified error bound rounded up | Times in ms | Median in ms |
|---|---:|---|---:|---|---:|
| Full | 1,001 | RELAXED | 9.817 µm | 281.78, 279.03, 282.78 | 281.78 |
| Compressed | 365 | RELAXED | 9.591 µm | 456.00, 459.30, 453.24 | 456.00 |

Both programs verified within 10 µm. Neither receipt settles the original 9.5 µm question. The reduction took longer in this example. Keep it optional.

The solver implements the row reduction. The algebraic runtime bounds are theoretical. The tests check finite inequalities, certificates and code paths. The global reduction and sharpness arguments await independent review.
