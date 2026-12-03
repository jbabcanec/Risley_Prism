# Blind recovery of all 18 numbers over the whole original prior

December 1, 2026. Coupled vector-Snell model, three wedges.

**What the solver is given:** 200 spot positions, their times (20 per second, 10 seconds) and the
tolerance of 10 µm. Nothing else. Not the wedge angles, not the glass, not the alignment, not a
starting point.

**What it knows in advance:** the kind of setup (three wedge elements in a row, each 3 mm thick
with its flat face first, the source 6 mm before the first, the same gap twice) and the outer
limits of the original prior, which are the limits it may search in.

**Result.** On 100 fresh random setups drawn over the whole original prior, with the finder
frozen before the run, it returned all 18 numbers for 98, each accepted by the exact checker.
Median 5 seconds per scan on one thread.

**Latest (end of December 1), realistic ranges** (glass 1.45 to 1.55, tilt up to 2°, start
angle any, the rest as above), finder version 2, frozen, fresh setups: all 18 unknown, 199 of
200 recovered; glass given, 100 of 100, every other number close to the true one (worst wedge
angle 0.17° off). On the four measured Thorlabs scans the best matches are 74, 76, 150 and
351 µm, but the settings found are not the bench (wedges of 7 to 10° instead of 3.88°): those
scans do not determine the 18 numbers. Details in the section on realistic ranges below.

**Not done.** No proof of "no setting exists" at this breadth: when the finder misses, nothing is
known. The proved solver of November 30 does not yet finish with unknown wedge angles. Simulated
scans recover; measured scans only give the speeds and circle sizes.

## One test

1. Draw all 18 numbers at random, each uniform over its whole range:

   | Number | Range |
   |---|---|
   | speed of each wedge | -3.5 to 3.5 turns per second |
   | wedge angle of each wedge | -18° to 18° |
   | start angle of each wedge | -18° to 18° |
   | glass index of each wedge | 1.3 to 1.8 |
   | screen distance | 50 to 200 mm |
   | gap | 2 to 15 mm |
   | beam tilt, two directions | -25° to 25° |
   | beam offset, two directions | -5 to 5 mm |

   If the beam does not get through all three wedges at every exposure the draw has no scan and
   is skipped. That happens in about three draws of ten (17 of 57 for the first seed).
2. Trace the 200 spots, round to 1 µm, add an error of up to 5 µm to every coordinate.
3. Give the spots to the finder.
4. A result counts only if the exact checker accepts it: every spot within 10 µm in exact
   arithmetic, the beam through every face at every exposure, every number inside the prior.

The setup that made the scan is used to make the scan and, afterwards, to see how close the
setting found is to it. The finder never sees it.

## Results

| Run | Scans | Recovered and exactly checked |
|---|---:|---:|
| The finder as it was before today, seed 20261201 | 40 | 28 |
| New finder, the same 40 scans (these were used while building it) | 40 | 40 |
| New finder, seed 20261202, fresh at the time of the run | 60 | 59 |
| New finder, frozen, seed 20261203, fresh | 100 | 98 |
| New finder, start angles free over the full turn, seed 20261204, fresh (weaker check, see below) | 40 | 40 |

The one miss of the 60 was then used to add a search for a weak wedge hidden behind two strong
ones. The run of 100 came after that, with nothing changed afterwards.

Time per scan in the run of 100: median 5 s, nine in ten under 17 s, slowest 78 s.

**How close the setting found is to the setup that made the scan** (run of 100, the 98 recovered):

| Number | Median difference | Nine in ten under | Worst |
|---|---:|---:|---:|
| speed | 0.0000014 turns/s | 0.00002 | 2.2 |
| wedge angle | 0.008° | 0.06° | 1.6° |
| start angle | 0.003° | 0.04° | 3.9° |
| glass index | 0.0013 | 0.026 | 0.50 |
| screen distance | 0.04 mm | 0.24 mm | 11 mm |
| gap | 0.02 mm | 0.12 mm | 3.2 mm |
| beam tilt | 0.0007° | 0.003° | 0.06° |
| beam offset | 0.003 mm | 0.015 mm | 0.27 mm |

So in most scans the finder returns the setup that made the scan, not just some setting that
happens to fit. In 4 of the 98 some number is far from the true one although every spot matches.
Each of those has a nearly flat wedge (under 1°) whose own glass or speed the scan cannot pin
down.

## What was wrong before, and what changed

The whole-range finder of November 18 (`feasibility_2026_11_18/blind_fit.py`) had never been
tested on random setups from the whole range. Run that way it recovers 28 of 40.

In all 12 misses the three wedge speeds were read wrong at the first step. It took the three
largest peaks of the spectrum. With large wedges and a tilted beam, combinations of the wedge
speeds show up as peaks that are larger than the peak of a small wedge, and two speeds that are
close, or opposite, merge. With the wrong speeds the optical fit cannot succeed.

`finder.py` changes that step and nothing in the optics:

- **Several independent speed readers**, each proposal goes through the same optical fit and the
  exact checker decides: the lattice reader of `risley_lattice` in two variants (every line of
  the scan must be a whole-number combination of three speeds), the three largest peaks as
  before, the three strongest signed lines, the best triples among the strong lines and their
  mirror images, and, last, two strong speeds held while the third is scanned over the whole
  motor range (for a weak wedge behind two strong ones).
- **Several starting guesses** for glass, screen distance and gap in the optical fit, where the
  old finder had one.

No new mathematics. The optical fit and the exact checker are those of November 18.

## What this does not show

- **Simulated scans only**, made by the same model the finder fits. Up to 5 µm of error per
  coordinate, tolerance 10 µm.
- **No proof that no setting exists.** If the finder returns nothing, nothing is known. The
  proofs of `guarantee_2026_11_30` cover a far narrower range (one stock wedge, known glass,
  beam within 0.35°).
- **Two misses in 100.** Scan 49: a 0.7° wedge between a 17° and a 9.6° wedge, its speed read
  0.018 turns/s off. Scan 54: speeds read to within 0.002, but the optical fit did not converge
  (beam tilt 22° and 14°, two speeds 0.12 apart).
- **The clock is given**: 200 spots, 20 per second, exact times. Other clocks were not tried
  with this finder.
- **Start angles.** The original prior limits them to ±18°, and the exact checker enforces that.
  With start angles free over the full turn the finder recovered 40 of 40, but those were
  checked in double precision only (largest error at most 9.9 µm, beam through every face), not
  by the exact checker.
- **Fixed in the model, not among the 18:** thickness 3 mm, source 6 mm before the first wedge,
  equal gaps, flat face first, exactly three wedges.
- **Not run on the measured Thorlabs scans.** They have two wedges, no recorded clock and a
  different number of spots.

## The fan law (added later the same day)

Asked for: research that goes beyond a better search. One exact statement was found and proved.
It does not yet give the proof of "no setting exists". What it gives and what it does not is
below.

**Statement.** For every setting whose beam passes all three wedges, at every time,

    spot = offset + T * (beam direction) + C1 * (wedge 1 direction) + C2 * (wedge 2 direction) + C3 * (wedge 3 direction)

with T, C1, C2, C3 positive numbers. A wedge direction is the direction of the thick side of the
wedge; it turns with the wedge. So the spot, seen from the beam offset, always lies inside the
fan spanned by the beam direction and the three wedge directions. No wedge angle, glass index,
thickness or distance appears in the fan. Only the speeds and the start angles do.

**Proof.** Each wedge changes the sideways direction of the ray by a positive multiple of its
own direction (Snell's law at the tilted face, the factor is (n²-1)/(I + root), which is
positive). A flat face does not change it. Between faces the ray moves sideways by a positive
multiple of its current sideways direction. Adding up the pieces of the path gives the formula.
The same argument holds for a wedge turned the other way round and for any thickness or gap.

**Checked** (`fan_law.py`): 2,000 random settings of the whole prior, 200 times each. The formula
holds to 1e-13 mm and every factor is positive (the smallest is 16). During one scan a factor
changes by a ratio of 1.4 (median) and at most 6.2.

**On the measured scans** (`fan_real.py`). For two wedges the two factors follow from each spot
by solving two equations, with nothing known about the optics. Fitted: the centre, the turn per
row and the direction at row 0 of each wedge (six numbers), so that the two factors change as
little as possible. Assumed: rows equally spaced in time, first 16 rows left out.

| Scan | Turn per row | Ratio (bench) | The two factors | Their spread | Rows with a negative factor |
|---|---|---|---|---|---|
| limaçon | 4.424° and 8.837° | 1.9975 (2) | 1.665 and 1.461 mm | 2.5% and 2.8% | 0 of 100 |
| trifolium | -4.419° and 8.835° | -1.9991 (-2) | 1.648 and 1.487 mm | 4.1% and 4.4% | 0 of 97 |
| rose | -0.894° and 8.940° | -10.003 (-10) | 1.638 and 1.478 mm | 3.3% and 3.2% | 0 of 544 |
| rose, dropped samples | -0.925° and -9.245° | 9.9995 (10) | 1.646 and 1.473 mm | 27% and 23% | 3 of 545 |

The four scans were made with the same two wedges, and the two factors come out the same in all
four (1.64 to 1.67 mm and 1.46 to 1.49 mm), although nothing about the wedges was put in. The
speed ratios are within 0.1 percent of the bench values. For two wedges, asking for constant
factors is the same as fitting two circular motions, so the ratios alone could be had without
the law; what the law adds is that the split into two positive parts is exact for real wedges,
row by row.

**What did not work** (`fan_search.py`). A search for the speeds that uses only the fan law and
proves every exclusion: cover the whole prior of speeds and start angles with cells, throw out a
cell when at some exposure its fan is narrower than half a turn and misses the measured spot,
halve the rest. On the first scan tried, 455,526 of 573,440 cells survived the first round, and
the search stopped at its limit of six million cells. The cell of the true setting was kept, as
it must be. The fan uses only directions. With cells that coarse most fans are wider than half
a turn and exclude nothing.

**What is missing for a proof of "no setting exists" at this breadth.** The sizes. The factors
C_i are not arbitrary positive numbers: they change slowly and by a limited amount as the wedges
turn. A proved limit on that change, valid over the whole prior, would turn the fan law into a
test as sharp as the one that works for the stock wedge (`guarantee_2026_11_30`), without its
restriction to small angles. That limit is not proved. After the speeds, the same question has
to be settled for the nine numbers of the optics.

## Realistic ranges (added last, after the user said the glass is about 1.5 and everything should be realistic)

Ranges taken as realistic. They are my choice and can be changed in `realistic.py`:

| Number | Realistic range | Original prior |
|---|---|---|
| glass index of each wedge | 1.45 to 1.55 | 1.3 to 1.8 |
| beam tilt, two directions | up to 2° | up to 25° |
| start angle of each wedge | any | within 18° |
| wedge angle of each wedge | up to 18° | the same |
| speeds, screen, gap, offset | unchanged | 3.5 turns/s, 50 to 200 mm, 2 to 15 mm, 5 mm |

**Blind recovery** (`realistic.py`; the finder gets the 200 spots, their times and the tolerance;
a result counts only if the exact tracer confirms every spot within 10 µm and every number
inside the ranges; start angles free, so the exact check is the general tracer
`practical_2026_11_18/timed_trace.trace_rays`, not the one that enforces the original prior):

| Run | Scans | Recovered and exactly checked |
|---|---:|---:|
| All 18 numbers unknown, seed 20261207, fresh | 200 | 198 |
| Glass of each wedge given, the other 15 unknown, seed 20261209, fresh | 100 | 97 |

With the glass given, the other numbers come out much closer to the setup that made the scan:
wedge angle within 0.0055° (median) against 0.045° with the glass unknown, screen distance within
0.07 mm against 0.2 mm. A wedge angle off by more than 0.3° remains in 4 of the 97, each with a
wedge under 1° whose own numbers the scan cannot fix. The three misses: two slow wedges at 0.03
and 0.12 turns per second; two wedges 0.03 turns per second apart; a flat wedge between a 16°
and a 13° wedge.

Median 4 s per scan, nine in ten under 20 s, limit 150 s. The two misses: three large wedges
(17.5°, 10.4°, 11.5°) at slow speeds, two of them 0.12 turns per second apart; and a flat wedge
next to a 17.7° wedge.

**The numbers found are less exact here than over the whole prior.** With the beam nearly
straight, the scan fixes the size of each wedge's circle well but separates wedge angle from
glass and from distance only weakly. All 18 unknown, the 198 recovered scans:

| Number | Median difference from the true setup | Nine in ten under | Worst |
|---|---:|---:|---:|
| wedge angle | 0.045° | 0.25° | 12° |
| glass index | 0.007 | 0.06 | 0.09 |
| screen distance | 0.2 mm | 1.4 mm | 10 mm |
| gap | 0.1 mm | 0.6 mm | 5 mm |
| beam tilt | 0.0015° | 0.009° | 0.07° |
| speed | 0.0000015 turns/s | 0.00002 | 3.1 |

In 35 of the 198 a wedge angle is off by more than 0.3° or a glass index by more than 0.05,
although every spot matches within 10 µm. The glass range is only 0.1 wide, so in those cases
the scan does not determine the glass at all. The worst cases (12° in wedge angle, 3.1 in speed)
are scans with a flat wedge, whose own numbers do not matter.

**Subtracting the strong wedges (finder version 2, December 1, later).** In all five misses of
the two realistic runs the speeds were read wrong, and handed the true speeds the optical fit
found the setting in 2 s each time (`diag_realistic.py`). The cases: a weak wedge whose own line
is buried under the combination lines of two strong wedges; two wedges 0.03 turns per second
apart; a wedge at 0.03 turns per second next to one at 0.12. New step, tried after the readers
that need no optics: take the pair of strong speeds that explains most of the scan (everything
the two can produce up to sixth order taken out), fit the full optics with only those two
wedges turning and the third element flat, subtract, and read the third speed from what is
left. Then pair the new speed with each of the two and repeat, the best pair first, up to ten
rounds. The physics removes the combination lines of the strong wedges, which no line reader
can. The five misses: recovered, in 28 to 151 s (`retry_misses.py`, `retry_misses3.log`). Two
intermediate versions are logged too: one also guessed slow third speeds (never useful, removed),
one subtracted pairs in a fixed order (missed the close pair). The time limit per scan was
raised from 150 to 300 s before the fresh runs below. Files frozen before those runs:
`frozen_2026_12_01_v2.sha256`.

**Fresh runs with finder version 2, frozen** (seeds never used before; the rule of the test
unchanged; time limit 300 s per scan):

| Run | Scans | Recovered and exactly checked |
|---|---:|---:|
| All 18 numbers unknown, realistic ranges, seed 20261210 | 200 | 199 |
| Glass of each wedge given, the other 15 unknown, seed 20261211 | 100 | 100 |

All 18 unknown: median 4 s, nine in ten under 21 s, four over 60 s. The one miss: a 0.2° wedge
between a 14.4° and an 11.9° wedge, stopped at the time limit. The numbers found against the
setup that made the scan: wedge angle within 0.044° (median), worst 0.6°; glass within 0.005
(median), worst 0.09; screen within 0.11 mm (median), worst 32 mm. In 25 of the 199 a wedge angle
is off by more than 0.3° or a glass index by more than 0.05; 12 of those have a wedge under 1°.
With the glass unknown the scan does not always separate glass, wedge angle and distances.

Glass given: median 6 s, slowest 225 s. Every number close to the setup that made the scan:

| Number | Median difference | Nine in ten under | Worst |
|---|---:|---:|---:|
| speed | 0.0000012 turns/s | 0.000007 | 0.00009 |
| wedge angle | 0.005° | 0.03° | 0.17° |
| start angle | 0.002° | 0.016° | 0.17° |
| screen distance | 0.07 mm | 0.49 mm | 1.9 mm |
| gap | 0.05 mm | 0.29 mm | 1.2 mm |
| beam tilt | 0.0008° | 0.004° | 0.022° |
| beam offset | 0.003 mm | 0.009 mm | 0.04 mm |

So with the glass known, the scan determines all the other 15 numbers, and the finder returned
them in all 100 fresh setups.

**Index 1.0 to 1.55 (the user's correction, December 1, evening: an element may hold only air or
vacuum).** Same test, the index of each element drawn from 1.0 to 1.55; everything else as above.
Before the run a bug of mine was found on a trial: the helper that writes a setting out for the
exact check clipped the index to the old prior 1.3 to 1.8, so a fit with an element at 1.2 was
rejected although it was correct. Fixed (`finder.plain_chart`); files frozen,
`frozen_2026_12_01_v3.sha256`. Fresh seed 20261212:

**198 of 200 recovered and exactly checked.** Median 7 s, nine in ten under 29 s. The two misses
each have a wedge nearly at rest (0.001 and 0.05 turns per second), stopped at the 300 s limit.

The settings found reproduce every spot within 10 µm, but with this range they are often not the
setup that made the scan. 95 of the 200 setups have an element with index under 1.1, which bends
the beam very little, so its own numbers are not in the scan. For the 453 elements that bend the
beam by at least half a degree: index within 0.003 and wedge angle within 0.06° in the median,
but in 40 of the 198 setups the fit puts the same wedges in other places (the same speeds,
another order), and in more the index and wedge angle trade against each other. In 117 of the
198 every element that bends the beam has the true wedge angle (within 0.3°) and index (within
0.05). Screen distance within 1.1 mm in the median, worst 108 mm.

So with the index free down to 1.0, the scan fixes a setting that reproduces it, nearly always,
but not which slot holds which wedge or how glass and wedge angle share the bending.

**The four measured Thorlabs scans, realistic ranges, nothing about the optics given**
(`real_realistic.py`). The finder got the measured spots in recorded order. Assumed: rows equally
spaced in time, first 16 rows left out, the model of the project (three 3 mm elements, flat face
first). Ranges: glass 1.45 to 1.55, wedge angle up to 18°, tilt up to 2°, offset up to 5 mm,
gap 0.5 to 15 mm, screen 20 to 200 mm (the profiler sits close). Up to 7 minutes per scan.

| Scan | Best match, realistic ranges | Nov 30, wedge fixed to PS810, tilt 0.35°: found / proved | Wedge angles of the setting found | Where the setting sits |
|---|---:|---:|---|---|
| limaçon | 73.7 µm | 77.9 / 76.3 µm | 3.89° and 9.14° | glass 1.45, screen 20 mm, gap 15 mm: all at range limits |
| trifolium | 75.5 µm | 102.6 / 98.5 µm | 8.16° and 8.67° | screen 20 mm, gap 0.5 mm, tilt 2.0°: at limits |
| rose, 1 and -10 | 149.5 µm | 163.9 / 137.7 µm | 7.93° and 10.0° | screen 20 mm, gap 0.5 mm, glass at limits |
| rose, 1 and 10, dropped samples | 350.9 µm | 500.6 / 160.0 µm | three wedges used: 7.1°, 1.3°, 10.1° | at limits |

The bench has two PS810 wedges of 3.88°. **The settings found are not the bench.** With the wedge
angle, glass and distances all free, the measured scatter (33 to 79 µm root mean square) is
larger than the effects that separate wedge angle from glass and from distance, and the fit
uses that freedom to absorb the scatter and the differences between the model and the bench
(the bench has no plate, thicker wedges, the first one reversed). Every fit runs into the ends
of its ranges, which is what that looks like. The better matches against November 30 (which is
a narrower class, so its proved values do not apply here) come from the extra freedom, not from
a better description of the bench. What these scans do determine is the size of each wedge's
circle and the speed ratio (1.9965, -1.989, -10.02 against 2, -2, -10).

So on these measured scans, full recovery of the 18 numbers does not work: the data do not
contain them. With the wedge type and glass known (the class of November 30) the same scans gave
consistent levers of 41 to 42 mm and 45 to 47 mm in three independent scans.

One seed was started and stopped before this run (20261206, 13 scans done, all recovered):
a fit that ended exactly on the limit 1.55 was rejected by the exact comparison and the finder
then tried every other proposal for many minutes. The search limits now sit a hair inside the
ranges and a scan has a time limit of 150 s. The reported run uses a new seed.

**The proved solver with the wedge angle unknown** (`real_class_constants.py`, `proved_real.py`).
The mathematics behind the proofs of November 30 treats the wedge slopes as variables; only the
class it was run on fixed them to one catalogue wedge. Proved model bounds for classes with each
wedge angle free between 1° and a limit, tilt up to 2°, screen 50 to 200 mm, gap 2 to 15 mm,
offset 5 mm, glass 1.51509:

| Wedge angle up to | Beyond ninth order | All combination tones | Tones to model one by one | What is left |
|---|---:|---:|---:|---:|
| 4° | under 0.01 µm | 0.6 mm | 70 | 0.8 µm |
| 6° | 0.16 µm | 1.4 mm | 88 | 0.8 µm |
| 8° | 2.1 µm | 2.9 mm | 88 | 5.2 µm |
| 10° | 17 µm | 5.2 mm | 163 | 19 µm |
| 12° | 102 µm | 8.8 mm | 184 | 105 µm |

So the proved bounds are good enough up to about 8° of wedge angle at a 10 µm tolerance, and
not beyond. Running the unchanged solver on the class "1° to 4°, tilt 2°" does not give an
answer yet: on a trial scan its first stage took 393 s (seconds for the catalogue wedge) and
ended with 1,048 cells of speeds and the wedge circles known to 0.03 mm, which is correct and
sharp; the second stage then starts from boxes that span the whole 2° of tilt and the whole
range of gap and distance, and did not finish. Both trial scans ended OUT at a limit of 120 s,
with a fit and with a moved spot. **There is no proved yes or no with unknown wedge angles yet.**
The glass is fixed in this mathematics; a range of glass is not worked out.

## Reproduce

Single thread. About 5 minutes for the first two, 15 for the third.

~~~powershell
python -B baseline.py 40 20 20261201
python -B diagnose.py 20261201 40
python -B speed_readers.py 20261201 40
python -B run_finder.py 20261201 40
python -B run_finder.py 20261202 60
python -B run_finder.py 20261203 100
python -B full_turn_check.py 20261204 40
python -B summary.py
python -B fan_law.py 2000 20261205
python -B fan_real.py
python -B fan_search.py 20261203 0
~~~

The stored results for seed 20261202 are those of its first run (59 of 60). The finder changed
after that run, so a rerun will differ: the missed scan (number 38) is recovered by the final
finder, which was checked on that scan alone; the other 59 were not run again.

## Files

| File | Purpose |
|---|---|
| finder.py | the blind finder: speed proposals, optical fit, exact check |
| baseline.py | the finder of November 18 on random setups of the whole prior |
| diagnose.py | for every miss of the baseline: were the speeds read right |
| speed_readers.py | how often each speed reader is right |
| run_finder.py, finder_results_*.json, finder_*.log | the blind runs |
| full_turn_check.py, full_turn_results_20261204.json | start angles free |
| summary.py | the numbers above from the stored results |
| fan_law.py | the fan law: statement, proof, numerical check |
| fan_real.py, fan_real_results.json | the fan law on the four measured scans |
| fan_search.py | the proved speed search from the fan law alone (stalls, see above) |
| realistic.py, realistic_*_results_*.json, realistic_*.log | the realistic class, its exact check, the blind runs |
| diag_realistic.py, retry_misses.py, retry_misses*.log | why the realistic runs missed; the misses rerun |
| frozen_2026_12_01_v2.sha256 | hashes of finder.py and realistic.py before the fresh runs of version 2 |
| real_realistic.py, real_realistic_results.json, real_realistic.log | the measured scans with realistic ranges |
| real_class_constants.py, proved_real.py | proved model bounds with unknown wedge angles; first trial of the proved solver on that class (no answer yet) |
