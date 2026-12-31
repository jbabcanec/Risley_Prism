# The proofs

All statements are about exact spots and prisms of equal, known thickness. The light must pass every face at every exposure. Lengths are in prism thicknesses, and no length is bounded unless a line says so. "Almost every setup" means all setups outside a set of measure zero.

## Both faces tilted

Both faces of every prism may be tilted by any amount in any direction. The glass index can have any value above 1, the distances any positive values, and the beam any slope and position. Two prisms then have 18 unknowns and three have 24. These are the statements of the [paper](../manuscript/README.md).

**Chosen times.** Take any 9 different times for two prisms, or any 12 for three. For every further time outside a countable set, the 10 or 13 spots determine almost every setup. The speeds are not limited. The first 9 or 12 spots alone are not enough: there is an open set of setups, each with a second setup that draws the same spots. [Written proof](../research/full24/timed_positions_2026_12_30/timed_positions.md), Theorem E.

**Consecutive exposures.** Take speeds below half a turn per exposure. Then 17 consecutive spots determine almost every setup with two prisms, and 23 determine almost every setup with three. The [proof for three](../research/full24/audit_2026_12_29/general_wedge_proof.md) treats the connected family of setups that contains the [example scan](../research/full24/solver24_2026_12_30/examples/exact.csv), and Proposition D of the [note on unknown times](../research/full24/unknown_times_2026_12_30/unknown_times.md) extends it to all setups. The [proof for two](../research/full24/timed_positions_2026_12_30/timed_positions.md) is Theorem F.

**Spots without times.** Take 23 spots of three prisms made at unknown times and in unknown order. For almost every setup and almost every choice of the times they determine the setup, the order and the relative times. Only the zero, the speed and the direction of the clock stay unknown, and no record without times can show them. With 21 spots this is false. Whether 22 are enough is open. Equally spaced times are a special case that this statement does not cover. [Written proof](../research/full24/unknown_times_2026_12_30/unknown_times.md).

The computed steps of these proofs are certified by interval arithmetic, with the logs beside the [certificates for chosen times](../research/full24/timed_positions_2026_12_30/README.md) and for [consecutive exposures](../research/full24/units_2026_12_30/README.md). None of the proofs has been checked by Lean or by anyone outside the project.

## First faces square to the axis

Three prisms then have 18 unknowns, as many as two prisms of general shape. Wedges go up to 18 degrees. These statements are checked by [Lean 4](https://lean-lang.org) from the definitions. They are Theorems 3 and 4 of the [edition of December 29](../manuscript/edition_2026_12_29/README.md). The current paper does not contain them.

| Statement | Where |
|---|---|
| **17 consecutive exposures.** Take speeds below half a turn per exposure. Outside a closed set of records, every setup is the only one with its record. The setups left out have dimension at most 17 | `carrier` in [TheoremOne.lean](../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean) |
| **10 chosen times.** Fix any nine different times. For all but countably many tenth times, the ten spots determine every setup outside a meager set, which is a countable union of nowhere dense sets | `resolved_ten` in [LowerResolved.lean](../archive/full18/research/full18/alignment_2026_12_24/LowerResolved.lean) |
| **The same with bounds.** Take any bound on the speeds, a screen distance from 20/3 to 200/3, a gap from 1/6 to 5, a beam position up to 5/3, a beam tilt up to 25 degrees and an index up to 1.8. Then only finitely many tenth times in a given interval fail, and the setups left out have dimension at most 17 | `theorem_two` in [VerifiedTiming.lean](../archive/full18/research/full18/finite_2026_12_24/VerifiedTiming.lean) |
| **9 are not enough.** For any nine times there is an open set of setups, each with a different setup that draws the same nine spots. So 10 is the smallest number | `resolved_lower` in [LowerResolved.lean](../archive/full18/research/full18/alignment_2026_12_24/LowerResolved.lean) and `theorem_two` |

The Lean files give the prisms thickness 3 and report the beam 6 units before the first one. Dividing every length by 3 turns their statements into the ones above. Whether ten consecutive exposures are enough is open.

A separate result concerns twelve published drawings. Two active wedges redraw each of them to within 5 percent of its radius, and one wedge does not: [Results.lean](../archive/full18/research/full18/end_to_end_2026_12_23/Results.lean). It relies on the Lean compiler for twelve numerical decisions.

## Outline of the proof for chosen times

Twelve spots of three prisms give 24 equations for 24 unknowns. If a second setup draws the same twelve spots, it is therefore isolated and changes smoothly with the first. Suppose that second setups also agreed at a thirteenth time, for uncountably many choices of that time. Two different scanners would then draw a common piece of path.

When the speeds have no rational relation, two scanners with a common piece of path have the same spot at every combination of prism angles. Hold the first two prisms and turn the last one, and let its angle take complex values. The square roots in Snell's law change sign on closed paths around certain complex angles, so each of the two faces has two branches. The limits of the spot on these branches give both slopes, the glass index and the distance to the screen. The last prism can then be removed, and the same argument identifies the prism before it. A second scanner is impossible, so one further spot is enough at all but countably many times.

## Basis of each statement

| Statement | Basis |
|---|---|
| 10 or 13 spots at chosen times determine almost every setup of two or three general wedges, and 9 or 12 do not | Written proof with certified computed steps. Not checked by Lean |
| 17 or 23 consecutive exposures determine almost every setup of two or three general wedges | Written proof with certified computed steps. Not checked by Lean |
| 23 spots at unknown times determine almost every setup of three general wedges, up to an affine change of time | Written proof with certified computed steps. Not checked by Lean |
| 17 consecutive or 10 chosen exposures determine almost every setup of three wedges with square first faces, and 9 do not | Proved, and checked by Lean from the definitions |
| A setup found by the solver redraws the scan within the tolerance | Proved for that setup by interval arithmetic |
| No other setup redraws it | Not proved for a particular scan. With errors it is usually false |
| The printed ranges are at least that wide | Proved by the setups at both ends |
| The solver finds a setup whenever there is one | Not claimed |

## Reproducing the checks

The certificates for general wedges need Python 3.11 with NumPy, mpmath and gmpy2. Each command takes less than 20 seconds:

```sh
cd research/full24/timed_positions_2026_12_30
python -B certify.py taylor 3
python -B certify.py example 3
python -B certify.py rank 2
```

The [guide of that folder](../research/full24/timed_positions_2026_12_30/README.md) lists all of them. From the root of a full copy, with Python 3.11 and Git:

```sh
python -B tools/review.py
```

This verifies the hashes of the imported sources, the saved logs of 366 Lean modules, the certificate of the nine-spot counterexample and one solver receipt. A saved log shows that the proofs compiled when it was written. To compile them yourself you need Lean 4.33.0 and a built Mathlib at commit `db584cd6d46c92f209a44c0f1c829460d327499d`:

```sh
python -B archive/full18/research/full18/finite_2026_12_24/verify_finite.py --mathlib-root /absolute/path/to/mathlib --jobs 2
```
