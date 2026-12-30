# The proofs

All statements are about exact spots and three prisms of equal, known thickness. The light must pass all six faces at every exposure. Lengths are in prism thicknesses, and no length is bounded unless a line says so.

## Any three wedges

Both faces of every prism may be tilted in any direction. There are 24 unknowns.

**23 consecutive exposures.** Take speeds below half a turn per exposure. Every setup outside a set of dimension at most 23 is the only one with its record. The [written proof](../research/full24/audit_2026_12_29/general_wedge_proof.md) treats the connected family of setups that contains the [example scan](../research/full24/solver24_2026_12_30/examples/exact.csv). Proposition D of the [second note](../research/full24/unknown_times_2026_12_30/unknown_times.md) extends it to all setups.

**23 spots without times.** Take 23 spots made at unknown times and in unknown order. For almost every setup and almost every choice of the times they determine the setup, the order and the relative times. Only the zero, the speed and the direction of the clock stay unknown, and no record without times can show them. With 21 spots this is false. Whether 22 are enough is open. Equally spaced times are a special case that this statement does not cover. [Written proof](../research/full24/unknown_times_2026_12_30/unknown_times.md).

The computed steps of both proofs are certified by interval arithmetic, with the logs beside the [certificates in pure numbers](../research/full24/units_2026_12_30/README.md). Neither proof has been checked by Lean or by anyone outside the project.

## First faces square to the axis

There are 18 unknowns. Wedges go up to 18 degrees. These statements are checked by [Lean 4](https://lean-lang.org) from the definitions.

| Statement | Where |
|---|---|
| **17 consecutive exposures.** Take speeds below half a turn per exposure. Outside a closed set of records, every setup is the only one with its record. The setups left out have dimension at most 17 | `carrier` in [TheoremOne.lean](../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean) |
| **10 chosen times.** Fix any nine different times. For all but countably many tenth times, the ten spots determine every setup outside a meager set, which is a countable union of nowhere dense sets | `resolved_ten` in [LowerResolved.lean](../archive/full18/research/full18/alignment_2026_12_24/LowerResolved.lean) |
| **The same with bounds.** Take any bound on the speeds, a screen distance from 20/3 to 200/3, a gap from 1/6 to 5, a beam position up to 5/3, a beam tilt up to 25 degrees and an index up to 1.8. Then only finitely many tenth times in a given interval fail, and the setups left out have dimension at most 17 | `theorem_two` in [VerifiedTiming.lean](../archive/full18/research/full18/finite_2026_12_24/VerifiedTiming.lean) |
| **9 are not enough.** For any nine times there is an open set of setups, each with a different setup that draws the same nine spots. So 10 is the smallest number | `resolved_lower` in [LowerResolved.lean](../archive/full18/research/full18/alignment_2026_12_24/LowerResolved.lean) and `theorem_two` |

The Lean files give the prisms thickness 3 and report the beam 6 units before the first one. Dividing every length by 3 turns their statements into the ones above. Whether ten consecutive exposures are enough is open.

A separate result concerns twelve published drawings. Two active wedges redraw each of them to within 5 percent of its radius, and one wedge does not: [Results.lean](../archive/full18/research/full18/end_to_end_2026_12_23/Results.lean). It relies on the Lean compiler for twelve numerical decisions.

## Outline of the proof for 17 exposures

Changing the starting angle of a prism and changing its speed move the spots in related ways: the second motion is the first one multiplied by the exposure number. Only the three starting angles have this property, so a second explanation of the same spots has to turn the same way as the first.

Now hold the first two prisms and turn the last one. At every angle the spot lies on a line through one fixed point, and its place on that line contains a square root. An explanation that mixed up the prisms would have to reproduce this whole family of lines. That identifies the last prism. The same argument then identifies the prism before it.

## Basis of each statement

| Statement | Basis |
|---|---|
| 23 consecutive exposures determine almost every setup of three general wedges | Written proof with certified computed steps. Not checked by Lean |
| 23 spots at unknown times determine almost every setup of three general wedges, up to an affine change of time | Written proof with certified computed steps. Not checked by Lean |
| 17 consecutive or 10 chosen exposures determine almost every setup with square first faces, and 9 do not | Proved, and checked by Lean from the definitions |
| A setup found by the solver redraws the scan within the tolerance | Proved for that setup by interval arithmetic |
| No other setup redraws it | Not proved for a particular scan. With errors it is usually false |
| The printed ranges are at least that wide | Proved by the setups at both ends |
| The solver finds a setup whenever there is one | Not claimed |

## Reproducing the checks

From the root of a full copy, with Python 3.11 and Git:

```sh
python -B tools/review.py
```

This verifies the hashes of the imported sources, the saved logs of 366 Lean modules, the certificate of the nine-spot counterexample and one solver receipt. A saved log shows that the proofs compiled when it was written. To compile them yourself you need Lean 4.33.0 and a built Mathlib at commit `db584cd6d46c92f209a44c0f1c829460d327499d`:

```sh
python -B archive/full18/research/full18/finite_2026_12_24/verify_finite.py --mathlib-root /absolute/path/to/mathlib --jobs 2
```
