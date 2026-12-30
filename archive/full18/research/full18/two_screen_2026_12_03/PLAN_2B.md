# Two scans at two screen distances: plan for Lisa and Ben

December 3, 2026.

## Why

From one scan, many different setups draw the same pattern. A wedge twice as steep with the
screen half as far away, or a weaker glass with a steeper wedge, gives nearly the same spots. On
the Thorlabs limaçon, moving the screen anywhere from 20 to 200 mm changes the best match by about
2 µm, while the bench's own spots scatter by about 35 µm. So one scan cannot give the real screen
distance, glass or wedge angles.

A second scan with the detector moved straight back by a measured distance adds what one scan
lacks. Between the last wedge and the detector the beam travels in a straight line. So the
difference between the two scans, divided by the move, is the exact direction of the beam at every
spot, whatever the screen distance, gap or beam offset.

## Earlier work on the same idea (October 1, 2026)

Two screen planes were already worked out in theory on October 1, 2026
(`paper/P2_THEORY_2026_09_28/AA_two_screen_angular_inverse.md`, `AB_two_screen_geometry.md`,
`AC_vector_layer_stripping.md`, reproducers in `experiments/p2_theory_2026_09_28/`). That protocol
uses wedges stopped at chosen angles, read at two planes, one prism at a time. For the per-axis
model it recovers every number, glass and wedge separately included, with explicit bounds at a
reading error of 1e-8. For the coupled vector model (the one used here) it proves the numbers are
determined by exact readings, but gives no bound at a realistic reading error. The check below adds
that missing piece for rotating scans: at the bench's scatter, two planes pin the distance but not
the split between glass and wedge for 4 degree wedges.

## What to record

1. One bench, one pair of speeds (the 1 to 2 limaçon, and if possible one more ratio).
2. Scan with the profiler at its first position.
3. Move the profiler straight back along the beam by 50 to 150 mm on a rail or stage. Measure the
   move to 0.1 mm or better; the screen distance comes out with about the same relative accuracy.
4. Scan again. Touch nothing else between the two scans: same wedges, same mounts, same speed
   settings, and both scans started the same way from the home position.
5. Keep the time stamp of every spot if the profiler records one, and the motor speed settings.
6. Record several full turns of the slower wedge in each scan.
7. A third position would serve as a check.
8. Write down the wedge part numbers and glass. These are not given to the solver; they are only
   for checking its answer afterwards.

## What it gives (checked on the model, not yet on a real bench)

Check: `two_screen_check.py`, output in `two_screen_check.log`. Bench-like setting: two wedges of
3.88 degrees in elements 1 and 3, glass 1.515, screen 50 mm, gap 5 mm, the speeds of the limaçon
fit, second screen 100 mm further back. No noise.

* **The beam direction is exact.** The difference of the two scans divided by the move does not
  change when screen, gap or offset change (to 3e-14 mrad). It does change with glass, wedge and
  tilt (about 2 to 3.5 mrad for the steps tried).
* **The screen distance is pinned.** Forcing it to 100 mm (true 50) and fitting everything else:
  one scan still matches within 1.4 µm, two scans miss by 984 µm. At 150 mm: 1.9 µm against
  1,463 µm.
* **Then each wedge's strength comes out**, meaning (glass minus 1) times the wedge angle, along
  with speeds, start angles, beam tilt and offset.
* **Glass and wedge angle stay tangled for wedges of about 4 degrees.** Forcing the glass to 1.25
  (true 1.515) with the wedges at 7.9 degrees still matches both scans within 6 µm, well under the
  bench's 35 µm scatter. Glass 1.45: 0.8 µm.
* **With steep wedges they start to separate.** With 15 degree wedges, forcing the glass to 1.45
  misses two scans by 54 µm (one scan: 0.03 µm). That is about the bench's scatter, so borderline.

These are explicit settings, so the small numbers are real: those wrong setups do match that well.
The large numbers come from one fitting start each and are not proofs that nothing better exists.

## What this does not do

On a bench with 4 degree wedges, two screen distances give the screen distance and each wedge's
strength, not the glass and the wedge angle separately. That needs a second measurement such as
the faint ghost spots from reflections inside the wedges (reflection does not depend on the glass),
or steeper wedges.

Only the case where both scans start the same way has been checked.
