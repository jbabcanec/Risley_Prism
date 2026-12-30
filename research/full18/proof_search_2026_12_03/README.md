# Proof search on the limacon scan (started December 3, 2026)

The fixed test is in `TARGET.md`: the measured Thorlabs limacon scan, all 18 numbers unknown,
realistic ranges with index 1.0 to 1.55, tolerance 50 µm. The search has to end with a setting
within 50 µm of every spot, or a proof that none exists. Status: **still open**. What follows is
what has been built and measured, in plain words, with what is proved and what is not.

## How the search is organised

1. **Coordinates.** The scan fixes some combinations of the 18 numbers sharply: the speeds, the
   first-order "tone" of each wedge (how far it swings the spot and in which direction at mid
   record), and the spot with every wedge flat. The rest (three indices, screen distance, gap,
   beam tilt) it sees only weakly. Boxes are taken in these coordinates (`checkpoint_region.py`).
2. **Global stage** (`global_stage.py`, `rest_bound.py`). Treat the scan as three tones plus a
   bounded rest. That turns "where can the speeds be" into a search over three numbers, each
   speed cell tested by a linear program in the tones and the flat spot.
3. **Local stage** (`local_search.py`, `enclosure.py`, `taylor.py`). Boxes in all 15 coordinates
   of one assignment of tones to elements. Each box is linearised, with a worst-case bound on the
   linearisation error, and a linear program gives a lower bound on the largest error of every
   setting in the box. Boxes with a bound above 50 µm are thrown out; the others are split.

## Measured so far (measurements, not proofs)

| Step | Result |
|---|---|
| Checkpoint: near-best region | 167 of 240 random settings of the weakly seen numbers still reach within 100 µm of the scan; the best match moves by only about 2 µm over the whole screen range 20 to 200 mm |
| Checkpoint: box size in the right coordinates | about 100 to 8,000 boxes cover the weakly seen numbers at the needed accuracy |
| Local stage, one branch, error per box sampled | closed: 10,733 boxes, none within 50 µm, best setting 78.0 µm, 17.5 minutes (`local_search_20min.log`). Branch: elements 1 and 3 carry the two tones, element 2 is a plate with no wedge. **Weak evidence**: the sampled error (48 points per box) underestimates badly on large boxes (the hybrid run's first 285 rigorous checks of boxes it had passed all failed), so large boxes may have been thrown out wrongly |
| Local stage, same branch, every exclusion proved (`local_search.py 90 hybrid`, `local_search_hybrid.log`) | **does not close**: 90 minutes, 20,865 boxes examined, 1,695 thrown out with proof (1,562 by the worst-case bound, 133 outside the ranges), 17,476 still open, and the open count grew by about 3 boxes a second for the whole run. Of 9,247 boxes the sampled estimate would have thrown out, the worst-case bound confirmed only 1,562 (17%). No setting within 50 µm; best 77.8 µm |
| Rest beyond three tones | at most 0.32 mm over 300 random settings with tones up to 2.5 mm; at most 0.086 mm over the near-best settings |
| Interaction of a small third wedge | at most 4.3% of its own tone over 120 near-best settings |
| Strong opposite pairs (`pair_families.py`, `pair_families.log`) | two wedges at the same speed with first-order tones of 10.8 and 11.8 mm that cancel to about 1.5 mm, plus one ordinary wedge: **82.6 µm**. Tones of 34.8 and 35.7 mm: 92.3 µm. So the near-best region contains these families too, and a proof has to cover them |
| Global stage with the measured rest 0.35 mm (`global_stage.log`) | 8,723 speed cells of half width 0.008 survive out of the whole speed range; in every one, one speed lies in 0.18 to 0.30 and one in 0.43 to 0.55 (the data speeds are 0.246 and 0.491); the third speed can be anything. The loose location comes from the 0.35 mm rest of the worst big-wedge settings |

## Proved machinery

* `enclosure.py`, `taylor.py`: worst-case enclosure of the spots over a box with second-order
  Taylor models in outward-rounded interval arithmetic (only the five IEEE operations; cosine and
  sine rebuilt from them, from `guarantee_2026_11_30/rigor.py`). On small boxes the bound is 1.3 to
  2.3 times the sampled error. Two formula changes were needed to get there: the quadratic
  coefficients are kept symmetric, and the kick of a wedge is written as (n + 1) v / (en + root)
  so that the factor n - 1 cancels in the formula.
* `local_search.py rigorous|hybrid`: every thrown-out box carries a lower bound from the linear
  program's multipliers, computed in interval arithmetic (weak duality), so it holds whatever the
  solver returned.
* `global_stage.py` with `rigorous=True`: the same for the speed cells.

## Not done (the proof needs all of it)

1. The rest bound of the global stage proved (`rest_bound.py`, written, not run).
2. The global stage run with the proved rest bound and proved cells.
3. The local stage run in proved mode, starting from the boxes the global stage leaves, for every
   assignment of the two tones to two elements (six).
4. The third element with a wedge of its own: tones up to about 19 µm are covered by running the
   plate-only search at 70 µm (flattening the third wedge moves every spot by at most its tone plus
   about 5%); larger third tones need their own search.
5. Settings with a tone above 2.5 mm are outside the global stage as written. They are not a corner
   case: strong opposite pairs reach 82.6 µm, close to the best 78 µm, so they need the same fine
   local search as the main family.

## Why it is still open (measured)

The scan is matched to within about 80 to 92 µm by whole families of very different setups: the
screen anywhere from 20 to 200 mm, wedges from 1 to 18 degrees, a weak third wedge at any speed,
and two strong wedges of up to 35 mm swing cancelling each other. A proof that nothing comes within
50 µm has to cover every one of these families with boxes small enough for a 28 µm margin. One
family closes in minutes with sampled errors. With worst-case errors the same family does not
close in 90 minutes: the worst-case bound confirms only one in six of the exclusions the sampled
estimate suggests, so the tree keeps splitting and the open list grows instead of shrinking. The
other families multiply the count. Closing the test this way needs a worst-case bound several
times tighter on medium boxes, not more running time.
