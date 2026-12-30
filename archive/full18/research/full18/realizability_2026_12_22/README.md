# Can one scanner produce a prescribed pattern?

December 22, 2026. [Read the 15-page research note](Wedge_Solvability.pdf) or [inspect the source](Wedge_Solvability.tex).

**Implementation update.** [Run the solver and replay a receipt](engine/README.md) for supplied times, a common unknown step, or free ordered and unordered exposures. The [new three-wedge proof](engine/wide_proof.md) extends the 78 mm construction in the PDF to **162 mm radius** under the December ranges. The earlier construction keeps a shorter sufficient duration inside its original disk. [Recorded timings](engine/benchmark_results.json) separate computation from physical scanning time.

The goal is one setting that works or a proof that no allowed setting works. All eighteen settings are free. The optical graph is the coupled, ordered three-element vector Snell model, including actual travel to each tilted exit. A successful schedule may pass through other points between exposures. The December ranges and October ranges are listed on page 2.

**Clock complexity.** The [12-page follow-up](complexity/Clock_Complexity.pdf) gives a graph-coloring reduction for sparse assigned clocks, a polynomial bound in the numerical tick range for a fixed clock arc, and matching bounds on how many readings can be needed with an explicit extra tolerance over a bounded span. [Reproduce the checks and try the row reduction](complexity/README.md). The hardness construction relies on exponentially long time spans.

**Assigned-clock solver.** The new [14 + 4 implementation](regular/README.md) is the default for December timed records and ordered grids. The [six-page note](regular/Regular_Clocks.pdf) explains the projection, verified root boxes, negative proofs, exact fallback and paired performance. The fast search is bounded. General uncapped computation can still be impractical.

## Which decision is available?

| Data and timing rule | Result | Where |
|---|---|---|
| Given rational timestamps | Complete algebraic decision in principle, including contact | [December solver](engine/algebraic.md) and [October solver](../total_decision_2026_11_18/README.md) |
| Unknown common step on integer ticks, optional duration cap | Exact decision and an infimal duration with endpoint test, even with shuffled readings | Page 11 |
| Arbitrary ordered or unordered exposures between time zero and a specified finite deadline | Exact decision for rational input including zero error and equality. Uses complex Schanuel and Miller. | Pages 2–6 |
| Same deadline with a positive allowance η | Algebraic procedure returns a fit within ε+η or proves impossibility at ε. Polynomial bit bound in data size, numerical motor travel and log⁺(1/η) at fixed model dimension | Pages 7–10 |
| Unlimited waiting, error strictly above or below the infimum | Algebraic infimum and explicit finite time above it | Page 10 |
| Unlimited waiting, contact at the infimum | General exact reduction to countably many finite tests. A terminating negative search is open. A finite relative phase projection with unrestricted starting phases admits an exact decision. | [Unbounded waiting](unbounded.md) and [finite projections](finite_phase.md) |
| Arbitrary ordered lists inside a centered 78 mm radius disk, positive error | Direct construction with one flat element in the December range. Sharp order of worst required physical duration for long lists | Pages 12–14 |
| Arbitrary lists inside a centered 162 mm radius disk, positive error | Direct three-wedge construction with free exposure times and a sufficient duration bound | [Proof](engine/wide_proof.md) and [rational implementation](engine/wide_exact.py) |

The finite deadline is measured from the phase origin. No unknown delay before the start of a bounded scan is allowed. The usual guards apply at exposures. The direct disk design also maintains transmission and forward travel between exposures. Neither model imposes a finite aperture, motor acceleration, a minimum delay between distinct hits, or a requirement to illuminate only the specified points.

## How the new decision works

For a fixed scanner, each reading permits a set of times, possibly containing isolated instants. Keep the sorted boundary points and intervening intervals as separate entries. A point can be used once. An interval can be used as often as needed. An ordered list uses greedy prefix extension. An unordered list uses a matching. Only comparisons between individual rows' endpoints are needed to identify the whole sequence. An effective o-minimal argument enumerates the possible truth vectors of these comparisons over the common settings.

The exact decision uses [Miller's theorem](https://arxiv.org/abs/1008.2789) and the complex transcendence-degree statement in [Sutherland's external verification record](https://math.mit.edu/~drew/schanuel/index.html). Pages 4–5 give the zero recognition and implicit identity arguments. This use of the external theorem does not formally verify the present paper. The margin algorithm and disk construction have no such dependency.

The general decision and its complexity estimates are research mathematics awaiting independent review. The [working engine](engine/README.md) uses fast proposals, deterministic exclusion and interval subdivision. The [positive-allowance termination argument](engine/search.md) has no practical universal cost bound. A complete implementation of the exact analytic decision remains open.

## What runs

From the repository root with Python 3.10 or newer, use the following commands. They require only the standard library and the existing dyadic module in this repository.

~~~powershell
python -B -S research/full18/realizability_2026_12_22/check_transfer.py
python -B -S research/full18/realizability_2026_12_22/disk.py
python -B -S -m unittest discover -s research/full18/realizability_2026_12_22 -v
python -B -S -m doctest research/full18/realizability_2026_12_22/word.py
~~~

- [check_transfer.py](check_transfer.py) checks the rational inequalities for one common wedge contraction over the December ranges. For maximum per-rotor chord perturbation ρ ≤ 0.01, the screen displacement is at most 20,000ρ mm.
- [word.py](word.py) implements both assignment methods. It returns a successful assignment or a prefix or Hall obstruction, with an evidence checker. [test_word.py](test_word.py) covers all 5,054 words with up to three readings and three atoms under both rules, 10,108 decisions, plus additional structural checks.
- [disk.py](disk.py) constructs one scanner and a rational schedule for any finite ordered list in the stated disk and checks a directed interval replay. [test_disk.py](test_disk.py) checks the uniform constants, center and rim logic, rejected evidence and scope. These are structural tests, with no tuning on measured records.

To construct a schedule, import the following from the repository root. Each element of points is an (x, y) pair in millimetres. Use integers, decimal strings or Fraction values, avoiding binary floats. The returned slopes are tangents, speeds are in turns per second and times are fractions of a second.

~~~python
from research.full18.realizability_2026_12_22.disk import build, replay

def schedule(points, epsilon_mm):
    points = tuple(points)
    program = build(points, epsilon_mm)
    if not replay(points, epsilon_mm, program):
        raise ArithmeticError("replay failed")
    return program
~~~

The fixed geometry uses an axial centered ray, three indices of 1.55, gap 0.5 mm and screen 200 mm. The three starting phases are zero, and the first wedge is flat. A single period per spot is a sufficient deadline. At 10 μm this conservative allowance is about 95 minutes per spot. This is not an estimate of optimal duration for a particular list. The program gives no impossibility verdict for targets outside the disk or for a shorter prescribed deadline. No inference about the original bench follows from a constructed scanner.

## Reproducibility and scope

The source compiles with a standard LaTeX installation including AMS mathematics, geometry, xcolor, booktabs, fancyhdr and hyperref. The proof reuses the [one-prism contraction](../theory/physical_domain_contraction.md), [December angular bounds](../positive_majorant_2026_12_13/README.md) and [free-time formulation](../clock_invariance_2026_12_13/free_times.md). All new checks and mathematical arguments stay separate from the independent-axis numerical solver, the Lean local identification proof and the measured clock-constrained test.
