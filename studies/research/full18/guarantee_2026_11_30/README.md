# Certified yes or no for two-wedge and three-wedge scans

November 30, 2026; the measured scans, the clock checks and the wide classes in the night to December 1.
Coupled vector-Snell stock model, PS810 wedges, bench ranges.

**What this is.** The solver is handed exposure times, spot positions and a tolerance. It ends
with a proof either way: a setting that fits, checked by the exact verifier, or a proof that no
setting of the bench class can fit. When it can do neither it says so and claims nothing.

**Measured scans, added at night.** The solver has now been run on real measurements for the
first time, and it works on them. The measurements are four scans recorded with a beam profiler on
a real two-wedge bench of PS810 wedges, read out of a figure in a Thorlabs application note
(folder `real_scans/`, with its own README). For each scan the solver returned a complete setting
that reproduces the measured spots, and a proof of how close any setting can get. For the first
scan: every one of 128 spots within 77.9 µm, and a proof that no setting gets every spot within
76.3 µm. The speed ratios it found, 1.996, -1.998, -10.04 and 10.02, are those of the bench
(2, -2, -10 and 10). Two things limit what this shows. The note does not print the clock, and
no recorded clock can be obtained, so the rows were taken to be equally spaced in time; how long
the step is does not matter, because the proofs hold for every evenly ticking clock (added on
December 1). And real spots scatter: in the three scans without dropped
samples the worst spot is 78 to 164 µm from the best setting, so at the 10 µm tolerance of the
simulated runs the right answer for all four scans is NO, which the solver proves in a tenth of
a second.

**One command, added at night.** `solve_scan.py` takes a scan file and answers for a tolerance,
or brackets the best possible match:

~~~powershell
python -B solve_scan.py real_scans\thorlabs_fig10_limacon_1_2.csv --class note --dt 0.4 --skip 16 --best
~~~

**Close speeds, added later the same day.** The first version of the solver refused every scan
in which two wedges turn at nearly the same rate, or one wedge barely turns. That was 78 of 200
scans with random speeds. It now answers 196 of those 200, each with a fit that passes the exact
check, and all 60 three-wedge scans of November 24 (before: 42).

**Very close speeds and a parked wedge, added next.** Scans whose two closest speeds
are less than a quarter turn apart over the recording now get a fit as well: 80 of 80 such scans,
20 of 20 with one wedge standing still, and 18 of 20 with two wedges turning at exactly the same
rate, every one checked exactly. With all stages switched on, the 200 random-speed scans are
answered 200 of 200.

**Two-wedge scans, added after that.** In the stock model a two-wedge scan uses the same three
elements with one of them flat. The solver now handles that class too, without being told which
element is flat: 198 of 200 simulated two-wedge scans and 59 of the 60 two-wedge scans of November 24
answered, each with a fit that passes the exact check, typically in under a second.

**Airtight arithmetic, added last.** A computer rounds almost every calculation it makes. Until
now a NO relied on small safety margins plus one thing that was assumed and never proved: that
rounding moves the computed spot positions by less than a billionth of a millimetre. For the
first version of the solver (three wedges at clearly different speeds) that assumption is gone.
Every number a NO depends on is now computed as a pair, one value that is certainly too low and
one that is certainly too high, using only additions, subtractions, multiplications, divisions
and square roots, whose rounding is fixed by the processor standard. The cosine, sine and
exponential of the software library are not trusted; they are rebuilt from those five operations.
The answers did not change: NO in 30 of 30 scans with a moved spot, in about 8 s each instead of
1.5 s.

**Airtight arithmetic for close speeds and two wedges, added at night.** The same has now been
done for the close-speed stage and for two-wedge scans (`airtight_joint.py`). On 150 scans from the earlier runs it gave the same answer as the ordinary solver every time: 73 NO, 69 YES (each checked twice, in bracketed arithmetic and by the exact verifier), 3 UNDECIDED and 5 OUT. No answer changed direction. It takes four to eight times as long: about 4 s for a two-wedge scan and 9 s for a three-wedge scan with close speeds.
Not covered: the extra stage for speeds within about a tenth of a turn of each other (pair
boxes), which still uses the earlier safety margins.

**Wider ranges, added on December 1.** The solver now also covers the lengths and the source
offset of the full stock range: gap 2 to 15 mm, screen 50 to 200 mm, offset up to 5 mm, for three
wedges and for two. On scans drawn from that wide class it answered 99 of 100 three-wedge and
57 of 60 two-wedge scans that have a fit, each checked exactly, and proved NO for 40 of 40 and
27 of 30 scans with a moved spot. The launch direction is still limited to 0.35 degrees.

**Still weak:** proving that there is no fit when two wedges turn within about a quarter turn of
each other. The solver finds a fit there when one exists. When none exists it proved that in only
9 of 29 test scans, and otherwise said OUT or UNDECIDED. For a wedge that barely turns or stands
still the proof worked in 16 of 21.

**Still missing:** a proof that the solver always answers. Each run proves its own answer, but
one statement covering all scans is not proved.

## What one test is

1. Pick a setting: three wedges, their speeds and starting angles, the gap, the screen distance,
   the launch direction and the source offset.
2. Trace the spot with the exact model at every exposure time. Round to 1 µm and add a bounded
   error to every coordinate.
3. Hand the solver the times, the spots and the tolerance. Nothing else.
4. The solver answers YES with a setting, NO, UNDECIDED or OUT (no claim).

**Gap** means, in every table below: take the three wedge speeds and zero, and find the two that
are closest. The gap is their difference counted in turns over the whole recording. A gap of 1
means that during the recording one wedge makes one turn more than another, or that the slowest
wedge makes one turn in total. For a 16 second recording a gap of 0.1 is a speed difference of
0.006 turns per second.

## Results

All scans: 225 to 320 spots at 16 Hz with timing jitter, tolerance 10 µm, one thread. Rules and
seeds were fixed in the scripts before the runs. Every draw is kept.

### Scans that have a fit

| Run | Scans | YES, checked exactly | OUT (no claim) | Wrong |
|---|---:|---:|---:|---:|
| A, first version: random speeds, error up to 5 µm | 200 | 122 | 78 | 0 |
| A2, the same 200 scans, with the close-speed stage | 200 | 196 | 4 | 0 |
| B, first version: gap at least 2.6, error up to 9 µm (0.5 µm to spare) | 100 | 100 | 0 | 0 |
| D: one gap forced between 0 and 2.2, error up to 5 µm | 150 | 140 | 10 | 0 |
| F: as D with error up to 9 µm (0.5 µm to spare) | 60 | 57 | 3 | 0 |
| November 24 bench-like three-wedge scans (same seeds as then) | 30 | 30 (was 26) | 0 | 0 |
| November 24 any-speed three-wedge scans (same seeds) | 30 | 30 (was 16) | 0 | 0 |

"Wrong" would be a YES that fails the exact check, a NO for a scan that has a fit, or a region
ruled out that contains the setting the scan was made from. In runs A2, D and F the setting each
scan was made from is known, and it was inside the region the solver kept in all 393 answered
scans.

The same three runs by gap (410 scans):

| Gap in turns | Scans | YES | OUT | Time per YES |
|---|---:|---:|---:|---|
| 2.2 or more | 124 | 124 | 0 | median 2.3 s, slowest 10.1 s |
| 1.0 to 2.2 | 140 | 140 | 0 | median 2.1 s, slowest 5.2 s |
| 0.5 to 1.0 | 70 | 70 | 0 | median 2.4 s, slowest 5.5 s |
| 0.25 to 0.5 | 19 | 19 | 0 | median 3.2 s, slowest 7.3 s |
| 0.1 to 0.25 | 31 | 28 | 3 | median 4.6 s, slowest 12.1 s |
| 0.05 to 0.1 | 11 | 8 | 3 | median 3.1 s, slowest 9.9 s |
| below 0.05 | 15 | 4 | 11 | median 4.6 s, slowest 8.7 s |

So every scan with a gap of a quarter turn or more was answered (353 of 353). Below a tenth of a
turn fewer than half were.

### Scans that have no fit

| Test | Result |
|---|---|
| C, first version: gap at least 2.6, one coordinate of one spot moved by 30 µm | NO in 30 of 30, in 1.1 to 2.2 s |
| C: tolerance lowered until the answer turns to NO | a fit is found down to 5.30 to 5.44 µm, and a proof of NO starts 0.016 to 0.047 µm below that |
| E: 40 scans, gap forced between 0 and 2.2, one coordinate of one spot moved by 30 µm | NO in 35 of 40: all 33 with a gap of a quarter turn or more, and 2 of the 7 below. Median 1.7 s, slowest 8.8 s. The other 5 (gaps 0.05 to 0.14): 4 OUT, 1 UNDECIDED |
| E: tolerance lowered until the answer turns to NO (first 12 scans) | a proof of NO was reached in 11 of 12. In 10 it starts 0.026 to 0.046 µm below the smallest error for which a fit was found. In one the search for the best fit stopped early, at 8.5 µm, 3.2 µm above the proof. The twelfth (gap 0.14) gave OUT |
| A NO at a tolerance that a known setting meets (would be a wrong NO) | 0 in runs C and E |

### Second pass with a retry rule

After runs A2, D and F a retry rule was added: when the answer is OUT, the solver regroups what
the first stage found into larger or smaller boxes and tries the second stage again. It runs only
after an OUT, so it cannot change an answer. Because the rule was written after seeing which
scans were OUT, the first line below is not a blind test. Run G is: 100 new scans drawn as in D,
seed fixed before running.

| Test | Result |
|---|---|
| The 17 scans left OUT in A2, D and F, again | 5 now YES and checked exactly (gaps 0.02, 0.04, 0.07, 0.11, 0.23), 12 still OUT (11 with a gap below 0.1, and one in which three of the four speeds, zero counted, lie within half a turn). Up to 79 s each |
| 16 scans that already had an answer, again | identical answers and identical counts |
| The 5 moved-spot scans of run E without a NO, again | no change: 4 OUT, 1 UNDECIDED |
| G: 100 new scans, one gap forced between 0 and 2.2 | 96 YES, all checked exactly; 4 OUT (gaps 0.01, 0.02, 0.02, 0.06); 0 wrong. All 93 scans with a gap of 0.1 or more were answered. Median 3.4 s, nine in ten under 6 s, slowest 40 s |

### Very close speeds and a parked wedge

A third stage was added for scans in which the data fix only the sum of two tones:
two wedges at nearly the same speed, or a wedge that barely turns (PROOFS.md, section 11). It too
runs only after an OUT. Rules and seeds of runs H, P and M were fixed in `evidence_pairs.py`
before running.

| Test | Result |
|---|---|
| H: 80 scans, one gap forced between 0 and 0.25 | 80 YES, all checked exactly. Median 5.3 s, slowest 29 s |
| P: 20 scans with one wedge standing still | 20 YES, all checked exactly |
| P: 20 scans with two wedges at exactly the same speed | 18 YES, all checked exactly; 2 OUT |
| The 16 scans still OUT in A2, D, F and G after the retry rule, again | 15 YES, all checked exactly; 1 OUT (two speeds 0.001 turn apart) |
| M: one spot moved by 30 µm, the close pair is a slow or parked wedge and zero (21 scans) | NO in 16 of 21, median 3 s, slowest 43 s; 2 UNDECIDED, 3 OUT |
| M: one spot moved by 30 µm, the close pair is two wedges (29 scans) | NO in 9 of 29, median 9 s, slowest 62 s; 6 UNDECIDED, 14 OUT |
| The 5 moved-spot scans of run E without a NO, again | still no NO: 3 UNDECIDED, 2 OUT |

### Two-wedge scans

Same solver with the two-wedge class (PROOFS.md, section 12). The scans use the two-wedge clock of
the November 24 batch: 145 to 200 spots, one every 0.75 s, speeds up to 5/72 turns per second.
Rules and seeds of runs Q, R and S were fixed in `evidence_two.py` before running.

| Test | Result |
|---|---|
| Q: 200 two-wedge scans, any speeds in the motor range, error up to 5 µm | 198 YES, all checked exactly; 2 OUT (gaps 0.01, 0.07); 0 wrong. Median 0.7 s, slowest 23 s |
| R: 60 such scans with error up to 9 µm (0.5 µm to spare) | 60 YES, all checked exactly; 0 wrong. Median 0.9 s, slowest 5 s |
| S: 40 such scans with one coordinate of one spot moved by 30 µm | NO in 38 of 40, median 0.5 s, slowest 9 s; 2 UNDECIDED (gaps 0.13, 0.42) |
| November 24 bench-like two-wedge scans (same seeds as then) | 30 of 30 YES, all checked exactly |
| November 24 any-speed two-wedge scans (same seeds) | 29 of 30 YES, all checked exactly; the other one OUT |

In runs Q and R the setting each scan was made from was inside the region the solver kept in
every answered scan.

### Measured scans

One test: take the measured spots of one scan and give each row the time 0.4 s times its row
number (the note prints no clock). Leave out the first 16 rows, in which the motors start up.
Hand the times and the spots to the solver, with the class of that bench: two PS810 wedges, the
detector 20 to 80 mm behind them. First ask at 10 µm. Then ask for the best possible match: a
setting and its largest distance from a measured spot ("found"), and a tolerance for which it is
proved that no setting exists ("proved"). The rule was fixed in `real_scans/run_real.py` before
the first run.

| Scan | Spots | At 10 µm | Found: every spot within | Proved: no setting within | Proof repeated in airtight mode | Speed ratio found (bench) |
|---|---:|---|---:|---:|---|---|
| limaçon | 128 | NO | 77.9 µm | 76.3 µm | NO, 53 s | 1.996 (2) |
| trifolium | 128 | NO | 102.6 µm | 98.5 µm | NO, 69 s | -1.998 (-2) |
| rose, speeds 1 and -10 | 704 | NO | 163.9 µm | 137.7 µm | NO, 148 s | -10.04 (-10) |
| rose, speeds 1 and 10 (dropped samples) | 703 | NO | 500.6 µm | 160.0 µm | NO, 2 s | 10.02 (10) |

The whole procedure took 2 minutes for each short scan and 10 to 16 minutes for each long one.
The fourth scan lost samples during recording, so equal time steps are wrong for it, and its
numbers show that: the best setting found is half a millimetre off. Details, the figure and what
the scans do not show are in `real_scans/README.md`.

The clock of these scans was never recorded and cannot be obtained. On December 1 the step was
taken out of the assumptions: with the row number as the clock and the motor limit replaced by
half a turn per row, a NO holds for every clock with equal steps and for all speeds. The four
"proved" values came out the same (76.3, 98.5, 137.7 and 160.0 µm), each also in airtight mode.
Counting the two long steps of the fourth scan as missed rows, by a rule fixed beforehand,
improves its best match only from 501 to 420 µm.

### Wide class

One test: draw a setting from the wide class (gap 2 to 15 mm, screen 50 to 200 mm, source offset
up to 5 mm; everything else as for the bench class), trace its spots with the exact model, round
to 1 µm and add an error of up to 5 µm. The solver gets the times, the spots, the tolerance
10 µm and the class. The rule was fixed in `evidence_wide.py` before running.

| Test | Result |
|---|---|
| W1: 100 three-wedge scans of the wide class, any speeds, error up to 5 µm | YES in 99, each replayed by the exact verifier and in bracketed arithmetic; OUT in 1 (gap 0.18); 0 wrong. Median 3.0 s, slowest 26 s |
| W2: 40 three-wedge scans, gap at least 2.6, one coordinate of one spot moved by 30 µm | NO in 40 of 40. Median 2.0 s, slowest 7 s |
| W3: 60 two-wedge scans of the wide class, any speeds in the motor range | YES in 57, each replayed both ways; OUT in 3 (gaps 0.04, 0.15, 0.23); 0 wrong. Median 0.8 s |
| W4: 30 two-wedge scans, one coordinate of one spot moved by 30 µm | NO in 27 of 30; UNDECIDED in 2, OUT in 1 (gaps 0.06, 0.11, 0.17). Median 0.8 s |
| W5: the first 10 scans of each run once more with the airtight solver | the same answer on 40 of 40 (20 YES, 18 NO, 1 UNDECIDED, 1 OUT); no answer changed direction |

The rule asked for at least 85 of 100, 32 of 40, 51 of 60, 24 of 30 and 36 of 40, and for nothing wrong. Reached: 99, 40, 57, 27 and 40; the setting each scan of W1 and W3 was made from lay inside the kept region in every answered scan. Unanswered scans are again those with two speeds, or one speed and zero, within a quarter turn
of each other.

### Airtight mode for close speeds and two wedges

One test: the same scan goes to the ordinary solver (`joint.decide`) and to the airtight one
(`airtight_joint.decide`). The scans are those of the earlier runs S, Q, E and D, drawn again
from the same seeds. The rule was fixed in `evidence_airtight_joint.py` before running.

| Test | Ordinary solver | Airtight mode |
|---|---|---|
| J1: the 40 two-wedge scans of run S, one spot moved by 30 µm | NO in 38, UNDECIDED in 2; median 0.5 s | the same answer on 40 of 40; a NO takes 3.8 s (median), 35 s at most |
| J2: the first 40 two-wedge scans of run Q, which have a fit | YES in 40; median 0.5 s | the same answer on 40 of 40; each YES checked in bracketed arithmetic and by the exact verifier; a YES takes 2.9 s (median), 7 s at most |
| J3: the 40 three-wedge scans of run E (one gap between 0 and 2.2 turns), one spot moved by 30 µm | NO in 35, UNDECIDED in 1, OUT in 4; median 1.8 s | the same answer on 40 of 40; a NO takes 9.3 s (median), 39 s at most |
| J4: the first 30 three-wedge scans of run D, which have a fit | YES in 29, OUT in 1; median 2.5 s | the same answer on 30 of 30; each YES checked in bracketed arithmetic and by the exact verifier; a YES takes 10.6 s (median), 34 s at most |
| Answers that changed direction, all runs | | 0 of 150 |

The rule asked for NO in at least 34 of the 38 scans of J1 and 30 of the 35 scans of J3 in which the
ordinary solver proves NO, and for YES in nine of ten of the scans in which it says YES. Reached: 38 of 38,
35 of 35, and 69 of 69.

### Airtight mode (first version of the solver)

One test: take a simulated scan that has a fit and move one coordinate of one spot by 30 µm,
three times the tolerance. The right answer is NO. The scan goes to the ordinary solver
(`certified.decide`) and to the airtight one (`airtight.decide`), which makes the same decision
with every number bracketed between a too-low and a too-high value. The rule was fixed in
`evidence_airtight.py` before running: NO in at least 27 of 30 scans in airtight mode, and no
answer anywhere that changes direction (a NO where the ordinary solver says YES, or the reverse).

| Test | Ordinary solver | Airtight mode |
|---|---|---|
| K1: the 30 scans of run C with one spot moved by 30 µm | NO in 30, median 1.5 s | NO in 30, median 8.0 s, slowest 9.8 s |
| K2: the same 30 scans untouched | YES in 30 | YES in 30, all checked exactly; the setting each scan was made from was inside the kept region in all 30; median 9.5 s, slowest 14 s |
| K3: 12 of those scans, tolerance set just below the smallest error any setting reaches (5.27 to 5.40 µm) | NO in 12 | NO in 12, median 14 s, slowest 26 s |
| K3: the same 12 scans, tolerance 0.02 to 0.05 µm higher | YES in 12 | YES in 12, all checked exactly |
| K4: 40 scans with random speeds (the first 40 of run A) | 28 YES, 12 OUT | the same answer on all 40; the 28 YES checked exactly |
| Answers that changed direction, all runs | | 0 |

What it costs: four to five times the running time. What it buys: the safety margin for rounding in
the model, assumed to be a billionth of a millimetre before, is now computed for every box, and it
came out near two trillionths of a millimetre (1.1e-12 to 1.8e-12 mm).

## Scope in plain terms

Measured, not proved:

- **Finding a fit** now works at every gap. With all stages, 589 of the 590 scans of runs A2, D,
  F, G and H were answered and checked; the one miss has two speeds 0.001 turn apart. With the gap
  exactly zero (run P), 38 of 40.
- **Proving that there is no fit** always worked with a gap of a quarter turn or more (33 of 33
  in run E, 30 of 30 in run C). Below a quarter turn it depends on which two speeds are close.
  If it is one wedge and zero (a slow or parked wedge), the proof was reached in 16 of 21 scans of
  run M. If it is two wedges, in 9 of 29.

Why two close wedges are harder than a parked one: in both cases the data fix only the sum of two
things. For a parked wedge the second thing is a constant offset, which enters the model in the
simplest possible way. For two wedges both parts shape the fine structure of the pattern, the
boxes that cover the possibilities start with an error bar of about 40 µm (four times the
tolerance), there are hundreds of them, and shrinking each one is too slow. The solver detects
which case it is in from the scan itself, so nothing has to be assumed.

## What is proved and what is not

Proved (PROOFS.md):

- A NO means no setting of the bench class fits. A YES is replayed by the exact stock verifier.
- UNDECIDED comes with a proven lower value and a found upper value for the best possible error.
- For close speeds (section 10): every combination of speeds the solver rules out is ruled out by
  one inequality that holds for all settings of the class. The solver's own least squares solves
  only suggest where to look; the inequality is checked afterwards and does not depend on them.
- For very close speeds (section 11): the small boxes that replace the too-large ones are proved
  to contain every fit. The proof uses the size each tone must have for its position in the setup.
- The model constants behind the proofs come from an exact expansion of the ray trace to ninth
  order (11,758 terms in exact fractions) and a proven bound of 6.3e-6 mm on everything beyond.
  For close speeds the 24 largest combination tones of that expansion are bounded one by one
  (0.6 to 10.7 µm each), and everything else together by 0.71 µm.

- For the first version of the solver the arithmetic is part of the proof (section 14). A NO from
  `airtight.decide` assumes about the computer only that additions, subtractions,
  multiplications, divisions and square roots are rounded correctly and that sums are built from
  them. It does not rely on the library's cosine, sine or exponential, on the floating point ray
  trace, or on the linear programming solver.
- The same holds for the close-speed stage and for two-wedge scans (section 16,
  `airtight_joint.decide`), with the exception of the pair boxes.
- A YES for the class of the measured bench is checked in bracketed arithmetic (section 15): the
  setting is in the class, every ray passes the three elements, every spot is within the
  tolerance. The exact verifier of November 18 does not cover that class, because it asks for a
  screen at least 50 mm away.
- A box on which the model bounds do not exist is cut into parts on which they do (section 15).
  Before, such a box ended the run without an answer. This is switched on for the class of the
  measured bench only. For the two stock classes the solver is unchanged, so every stored run is
  reproduced.

Not proved:

1. **One bound for all scans.** A first attempt at a promise worked out for given exposure times
   did not succeed (PROOFS.md, section 13): with every step taken at its proved worst case, the
   first steps guarantee far less than the last step needs. Each run computes how much room it
   needs to guarantee a YES. That
   number was small in every run, but there is no proof of a single bound valid for every scan.
   So "always answers when the gap is large enough" is measured, not proved. The same holds for
   the running time of the new first stage: it tested a few hundred to a few thousand
   combinations of speeds per scan, and no bound on that count is proved.
2. **A reliable proof of NO for two wedges within about a quarter turn of each other.** A fit is
   found when one exists. When none exists the proof was reached in 9 of 29 scans of run M (1 of
   10 when the two speeds are exactly equal). Three ways to get the proof were tried
   (one linear program per box, branch and bound, a program on the first-order model alone) and
   none finishes in reasonable time. Also OUT, rarely: three speeds within a tenth of a turn, two
   wedges that both barely turn, and two wedges whose tones cancel.
3. **A launch direction beyond 0.35 degrees.** The lengths and the offset of the full stock
   range are covered since December 1 (gap 2 to 15, distance 50 to 200, offset 5 mm). The launch
   is not: the model bounds would carry about 4 degrees with less than a micrometre of extra
   margin, but no such class was set up or tested, and the 25 degrees of the full stock range are
   beyond the expansion used here.
4. **Bench data with a recorded clock, and any measured three-wedge scan.** The four measured
   scans are two-wedge scans from one published bench. Their clock was not recorded and cannot be
   obtained; what is assumed about it is only that the rows were equally spaced in time.
5. **Airtight arithmetic for pair boxes.** The stage for speeds within about a tenth of a turn of
   each other still uses the earlier safety margins, including the assumed billionth of a
   millimetre. Also taken as given in airtight mode: the written proofs (not checked by a proof
   assistant) and the model constants, which come from exact fractions and 60-digit interval
   calculations done by other software.

## Other checks

| Check | Result |
|---|---|
| Expansion against the numerical ray trace, 200 settings | difference 2.8 µm at order 3, 0.04 µm at order 5, 0.0012 µm at order 7 |
| Linearization bound against sampled worst cases, 380 random boxes | 0 violations; bound over sampled worst case 1.07 to 9.1, median 1.36 |
| Tone and line constants against a direct Fourier analysis of the exact trace, 600 settings including class corners | 0 violations; largest tones seen 92.2 µm against the proven 119.65 µm |
| The 24 combination-tone bounds against the same Fourier analysis, 300 settings (`test_modes.py`) | 0 violations; the remainder reached 0.54 µm against the proven 0.71 µm |
| The new cell test against errors of full tolerance size, signs chosen against the test (`test_cells.py`) | 1,920 tests at all cell sizes: the true combination of speeds was never ruled out, and the true tones were always inside the claimed disks |
| Results of the first version after the code was reorganized | 14 stored scans rerun, identical answers and identical counts |
| Bracketed cosine, sine, exponential, sums, model and its slopes against values computed with 50 digits (`test_rigor.py`) | all of about 13,600 values lie inside their brackets; the bracket of a spot coordinate is about 2e-12 mm wide |
| Every airtight piece against 50-digit arithmetic or exact fractions (`test_airtight.py`) | 0 failures. The 13 class constants are on the safe side, within 1.2e-12 relative. Sampled kernel values and spectral sums are inside their bounds. In 40 boxes with a known setting inside: the model error was at most 23 percent of the error bar, the class conditions held, and the setting was never cut away. The final inequality on 40 random programs was on the safe side of the exact value and within 5e-14 relative |
| Every stored NO of the moved-spot runs C, E, M and S replayed after the correction below (`check_class_rows.py`) | 128 of 128 reproduced with the same answer and the same count of linear programs; the corrected corner case occurred 0 times in 11,674 evaluations |
| Every piece of the airtight close-speed stage against 50-digit arithmetic, and against known settings with errors of full size (`test_airtight_joint.py`) | 0 failures. Sampled entries of all columns lie within their stated radii; the bounds on inner products are on the safe side and within 1e-9 relative; the disks contain the exact ones. In 144 tests the cell of the true setting was never dropped, its disks contained the true tones, and a box contained the setting. 72 two-wedge boxes with a known setting inside passed the box checks |
| The earlier checks and stored answers after the changes of the night | `test_rigor.py` and `test_airtight.py` rerun: 0 failures. The ordinary solver on the 150 scans of J1 to J4 (`compare_stored.py`): the stored answer on 150, and the stored count of linear programs too on 150. Every stored NO of runs C, E, M and S replayed once more (`check_class_rows.py`): 128 of 128 identical, answer and count |

## Things that went wrong on the way

First version:

- One version of the box stage read a solver status "infeasible" as an exclusion. That is not a
  proof. It was replaced before any run reported here by a bound that is valid for whatever
  multipliers the solver returns, and a failed solve now gives no bound.
- The linear programming solver (HiGHS) stalled on one program in the first evidence run and the
  run had to be stopped. Each program now has a 2 second limit and a second method to fall back
  on. This affects speed only.

Close-speed stage:

- The first draft of the close-speed stage took up to 16 s for its first step. Two changes
  brought that to 0.2 to 3 s; the cells it keeps were identical before and after.
- A trial run crashed on a scan with one moved spot, in a case the code had not provided for (a
  wedge was required somewhere and no speed in the motor range could supply it). The correct
  reading is that the tried combination is impossible; fixed before any run reported here.
- Run E was first started with a full bisection on all 40 scans. That takes about six minutes per
  scan, so the run was stopped after two scans and started again with the bisection limited to
  the first 12 scans. The two finished results were reproduced.

Pair boxes:

- The first version produced up to 5,700 boxes for one scan and took 97 s. A coarser treatment of
  the gap range and a finer test of each square brought that to one to three thousand boxes.
- The direct search for a fit first converged to settings that match the data to 6 µm but have
  wedge angles 5 percent outside the allowed band, so its results could not be used. It now moves
  only through settings of the class. This showed something worth knowing: the data alone do not
  fix how a close pair of wedges shares its tone; the wedge tolerance does.

Measured scans and airtight mode for the later stages (night):

- **A real bug, caught before it reached a result.** The airtight version of one step treated the
  flat third element of a two-wedge scan as a wedge of size zero plus rounding, and then declared
  every two-wedge box empty. Every airtight NO for a two-wedge scan would have been worthless. It
  showed up as a proof on a measured scan that came back in 0.6 s where the ordinary solver needed
  9 s. Fixed, and a check was added that the old code fails on all 72 of 72 boxes and the new
  code on none. The ordinary solver and the three-wedge airtight results of the afternoon are not
  affected.
- On the measured scans the solver first gave no answer between 30 and 80 µm. At those tolerances
  its boxes are larger than the range in which its error bounds were proved. Two changes: such a
  box is now cut into parts, and the proof of the bounds was redone for a range half again as
  wide for the class of that bench, at a cost of 0.27 µm.
- The best fit of a measured scan sits exactly on the edge of the allowed ranges (a wedge angle
  at the catalogue limit, the launch direction at its limit). The strict check rejected such
  settings by one rounding. They are now moved a billionth inside before the check.
- Finding the first fit by running the full solver at ever looser tolerances took minutes. A
  direct search from the result of the first stage now does it in seconds; the solver is then
  run only near the best error.
- Cutting oversized boxes was first switched on for every class. On simulated scans with very
  close speeds, where the boxes are hopelessly large, the solver then spent minutes cutting before
  it moved on, and the stored runs were no longer reproduced count for count. Cutting is now a
  property of the class of the measured bench, and the two stock classes run exactly as before.
  The paired airtight runs and the replay of the stored answers were repeated after that change;
  the numbers reported are from the repeat.
- The first two runs of the protocol on the measured scans were stopped (one at a loose tolerance
  that took minutes, one on the scan with dropped samples). A time limit of four minutes per run
  was added; a run that reaches it answers OUT. The reported results are from the third run, all
  four scans from start to end under the same rule.

Airtight mode:

- The first trial of the second stage stopped with a false alarm: the bracket of 0 times 0
  reached a hair below zero and the square root refused it. Squares are now computed so that they
  cannot go below zero. Fixed before any run reported here.
- While the class conditions were rewritten with brackets, one condition of the ordinary solver
  turned out to be wrong in a corner case: a tone whose possible range is so wide that it reaches
  around zero. In that case the condition is now left out. No reported result depended on it: all
  128 stored NO answers of the moved-spot runs were replayed with a counter, the case never
  occurred (the widest tone range seen reached 84 percent of the size at which it begins), and
  every answer was reproduced.

## Files

| File | Purpose |
|---|---|
| PROOFS.md | statements and proofs (section 10: close speeds; section 14: airtight arithmetic) |
| series.py | exact expansion of the ray trace |
| bounds.py | guaranteed bounds from the expansion, tail bound |
| chart.py, model.py | the exact model in working and native coordinates |
| certified.py | the first version: first stage for clearly different speeds, and the box stage |
| joint.py | the close-speed version: first stage for any speeds, then the same box stage; pair boxes for very close speeds |
| rigor.py | arithmetic that brackets every result between two doubles; the bracketed model, its slopes and its error bar |
| airtight.py | the first version of the solver with every number of a NO proof bracketed |
| exact.py | hands a YES to the exact stock verifier |
| solve_scan.py | the single command: a scan file in, an answer or the best possible match out |
| airtight_joint.py | the close-speed stage and two-wedge scans with every number of a NO proof bracketed |
| real_scans/ | the four measured scans: extraction from the note, protocol, results, figure, README |
| evidence_airtight_joint.py, evidence_airtight_joint_results.json | airtight runs J1 to J4 |
| test_airtight_joint.py | checks of the airtight close-speed stage against 50-digit arithmetic and known settings |
| compare_stored.py | the ordinary solver's answers after the changes of the night against the stored ones |
| evidence_wide.py, evidence_wide_results.json | runs W1 to W5 on the wide classes |
| real_scans/run_clock_checks.py, real_clock_checks.json | the measured scans for every even clock, and the fourth scan with missed rows counted |
| evidence.py, evidence_results.json | runs A, B, C |
| evidence_close.py, evidence_close_results.json | runs A2, D, F, E |
| evidence_retry.py, evidence_retry_results.json | second pass and run G |
| evidence_pairs.py, evidence_pairs_results.json | runs H, P, M and the third pass |
| evidence_two.py, evidence_two_results.json | two-wedge runs Q, R, S |
| run_nov24_pairs.py, nov24_pairs_both.json | the November 24 two-wedge scans |
| run_nov24_scans.py, run_nov24_close.py and their json files | the November 24 three-wedge scans, before and after |
| evidence_airtight.py, evidence_airtight_results.json | airtight runs K1 to K4 |
| test_rigor.py, test_airtight.py | checks of the bracketing against 50-digit arithmetic and exact fractions |
| check_class_rows.py, check_class_rows_results.json | replay of every stored NO after the corner-case correction |
| promise.py | the attempt of PROOFS.md section 13 (no usable result) |
| test_bounds.py, test_decomposition.py, test_modes.py, test_cells.py | the model checks above |
| method.py, explore1.py | the first, uncertified version and the scan generator |

## Reproduce

Single thread, from this folder. The runs of the first version take about 45 minutes, the close-speed runs
about two and a half hours (run E alone about one hour), the runs for very close speeds about
two hours, the airtight checks and runs about 35 minutes, the airtight runs for the later stages
about 50 minutes, the measured scans 30 minutes and their clock checks 50 minutes, the wide classes about 50 minutes.

~~~powershell
python -B bounds.py
python -B test_bounds.py 400
python -B test_decomposition.py 600
python -B evidence.py all
python -B run_nov24_scans.py both
python -B joint.py
python -B test_modes.py 300
python -B test_cells.py 40
python -B evidence_close.py all
python -B run_nov24_close.py both
python -B evidence_retry.py all
python -B evidence_pairs.py all
python -B evidence_two.py all
python -B run_nov24_pairs.py both
python -B test_rigor.py 12
python -B test_airtight.py 40
python -B evidence_airtight.py all
python -B check_class_rows.py
python -B test_airtight_joint.py 12
python -B evidence_airtight_joint.py all
python -B compare_stored.py
python -B evidence_wide.py all
cd real_scans
python -B extract_thorlabs.py
python -B run_real.py
python -B run_clock_checks.py
python -B plot_real.py
~~~
