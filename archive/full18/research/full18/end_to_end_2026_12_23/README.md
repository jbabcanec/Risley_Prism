# Physical wedge count and numerical witnesses

**Each of the twelve measured drawings requires exactly two active wedges for every tolerance from 4.5% through 5% of the original radius.** Lean checks the optical equations, the moving spot at every time, the numerical witnesses and the minimum-count argument. The twelve large numerical decisions rely on Lean's compiler and runtime. Five smaller synthetic examples run through the kernel alone.

[Final theorems](Results.lean) · [Exact statement](Complete.lean) · [Build log](Complete.log) · [Independent interval replay](Dyadic.log) · [Synthetic report](synthetic/README.md) · [47 outcomes](synthetic/extended.csv)

## What the result means

The input is a calibrated unordered drawing. A successful scan comes within the allowance of every point and stays within that allowance of the drawing at every real time. Each design gets one common translation. The comparison radius is measured at the original origin. A tilted wedge counts as active when its index exceeds one and its slope is positive.

The witness works at 4.5%. No zero- or one-active train fits at 5% or below. These two bounds overlap on the full closed interval. Four measured points per drawing suffice for the exclusion, which allows arbitrary phase histories and every placement of the active slot. The positive proof includes **all 141,897 points and 99,328 motor ticks**. The result concerns reproduction. It cannot identify the historical hardware or the exact optimal error with two wedges.

The same pair works on all twelve panels using different programs. It uses a centered axial ray, an inert first slot, index 1.55, tangents 0.30 and 0.32222, 3 mm thickness, 4 mm gaps and a 200 mm detector distance. Both active motors turn forward with equal means. At one nominal turn per second, all secant rates lie between 0.8 and 1.2 turns per second. The derivative bounds apply wherever the derivative exists. The proof includes strict transmission and positive travel throughout, periodic quartic averaging and closure. The model allows free duration. It imposes no independent acceleration or aperture constraints. These are replays of published drawings. No new hardware measurements were made.

## Why the finite checks prove continuous coverage

1. [PairRay.lean](PairRay.lean) derives a rotated local spot from three physical slot updates. [Pair.lean](Pair.lean) proves transmission. [Motor.lean](Motor.lean) proves hardware and speed limits, winding and closure.
2. [Enclose.lean](Enclose.lean) proves the soundness of outward-rounded integer arithmetic at scale \(10^{15}\). [TrigCells.lean](TrigCells.lean) bounds sine and cosine using an enclosure for \(\pi\), Taylor bounds and eleven doublings. [LocalBound.lean](LocalBound.lean) bounds the actual ray for each interval. [Score.lean](Score.lean) compares the worst rectangle corner with the exact squared-distance budget.
3. [Cyclic.lean](Cyclic.lean) and [TimeBox.lean](TimeBox.lean) include negative ticks and the seam between periods. [Audit.lean](Audit.lean) checks the original radius, all four exclusion points, speed steps, indices, every knot and every target. [Witness.lean](Witness.lean) proves that each forward assignment gives an actual visit and that the nearest knot covers any real time.
4. [PanelRules.lean](PanelRules.lean) joins this implication to the [measured exclusions](../next_2026_12_23/Field.lean). [Numerics.lean](Numerics.lean) evaluates the twelve Boolean checks. [Results.lean](Results.lean) proves the twelve complete statements.

## Trust and independent checks

The clean Lean 4.33.0 build recorded **226 theorem dependency reports across 40 modules**. Of these, 202 have only standard Lean dependencies. Twelve arithmetic decisions use Lean's native_decide and twelve final theorems depend on those results. Each pair has exactly one matching compiler-generated dependency. The rebuild checks those names and rejects additional assumptions. This is end-to-end Lean verification with compiler-assisted arithmetic. Kernel-only reduction of all twelve large decisions remains unfinished.

The formal theorem starts with the decoded [panel literals](Panels.lean). The [generator](prepare.py) reads the archived pixel coordinates and commands, proposes assignments and compares the regenerated file byte for byte. [rules.py](rules.py) checks the generated proof statements. The generic decoder has defaults for malformed fields. [crosscheck.py](crosscheck.py) separately enforces decimal syntax, lengths, archived coordinates, calibration, commands, indices, common translation and radius. The original digitization is outside Lean.

The independent dyadic interval tracer checks both assignment maps using a different optical calculation. It subdivides every tick into four intervals and covers the full smoothing support. Across **397,312 quarter-ticks** its maximum certified upper bound was **4.3884%**. The formal result uses 4.5%.

## Synthetic outcomes

| Input and model | Minimum proved | Feasible, minimum 2 or 3 | Proved impossible | Unresolved |
|---|---:|---:|---:|---:|
| 35 motor-generated scans | 31 | 4 | 0 | 0 |
| All 47 with constant speeds | 34 | 6 | 6 | 1 |
| Same 47 plus the programmed triple | 34 | 7 | 6 | 0 |

The first row is included in the other two. The 47 inputs contain 19,115 rows, including 18 fixed-seed random systems, negative speeds, partial scans, noise, repeated points, exact contact and impossible targets. The inverse receives coordinates and tolerance only. Every motor-generated case has a checked constant-speed reproduction. Five drawings require fewer wedges than the original generator used.

The extended mode adds the specific [three-prism construction](../robust_replication_2026_12_23/Guarantee.md) to the constant-speed model. This differs from the programmable pair used on the measured panels. A chain of twelve touching disks is feasible by that ideal continuous construction. Its constant-speed feasibility remains unresolved, and no finite command file is claimed for that case. A failed search never proves impossibility. New inputs can still return UNKNOWN.

The [full synthetic suite](synthetic/README.md) uses Python numerical replay. Separately, [Rose.lean](Rose.lean) proves a complete two-wedge minimum for a 204-point synthetic drawing. [Negative.lean](Negative.lean) proves four of the six rejections for any continuous connected scan, including an allowance \(10^{-80}\) below contact. The [example log](Examples.log) contains eight additional reports with no compiled decisions. The other two impossible cases use independent physical span bounds. The finite suite gives no guarantee for all future inputs.

## Replay

Run from the repository or extracted archive root with Python 3.11, NumPy and SciPy. The last command additionally requires Lean 4.33.0 and matching built Mathlib.

~~~powershell
$folder = "research/full18/end_to_end_2026_12_23"
$module = "research.full18.end_to_end_2026_12_23.synthetic"
python -B "$folder/prepare.py"
python -B "$folder/rules.py"
python -B "$folder/rose.py"
python -B "$folder/gaps.py"
python -B "$folder/crosscheck.py"
python -B -m "$module.benchmark"
python -B -m "$module.extended"
python -B -m unittest "$module.test_synthetic"
python -B "$folder/rebuild.py" --examples --mathlib-root PATH_TO_BUILT_MATHLIB
~~~

Add the --core flag to skip the twelve compiled decisions and their consequences. With --examples the five kernel-only examples still run. The [solver instructions](synthetic/README.md) include commands for new CSV inputs and certificate replay.
