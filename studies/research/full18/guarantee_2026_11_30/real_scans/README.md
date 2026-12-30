# Four measured scans from a real two-wedge bench

Night of November 30 to December 1, 2026. First run of the certified solver on measured spots.

## Where the scans come from

No scan from a bench of ours exists in the project, in the mail archive or in the session logs.
The scans used here are the only measurements I could find: Figure 10 of the Thorlabs application
note "Risley Prism Scanner" (Revision 1), page 18, available from Thorlabs at
https://www.thorlabs.de/images/tabimages/Risley_Prism_Scanner_App_Note.pdf (the local copy,
`resources/References/Thorlabs_Risley_Prism_Scanner_App_Note.pdf`, is not distributed here). The note describes a bench built for it (its section 5.1):

- a 635 nm laser through a fibre collimator,
- two PS810-A wedges in PRM1Z8 motorized rotation mounts, flat faces towards each other,
- a BS106-VIS beam profiler that records the spot position.

PS810 wedges are the wedges of the stock model, and the motor limit of the two-wedge class
(25 degrees per second) is the limit of that mount. So this is the bench the model was written
around. Figure 10 shows four scans "measured with a beam profiler", with the wedges at constant
speeds in the ratios 1 to 2, 1 to -2, 1 to 10 and 1 to -10.

The figure is stored in the PDF as drawing commands. Every measured point is a small circle with
coordinates on a grid of 0.06 point, and one millimetre is 25.7 points. `extract_thorlabs.py`
reads the centre of every circle, in the order in which they are stored, and converts to
millimetres with the tick marks of the axes. Nothing is fitted or smoothed. A centre is known to
about 1.2 µm and the scale to 0.03 percent. Two of the four series are stored twice in the
figure; the first copy is used.

| Scan | Points in the figure | Distinct points |
|---|---:|---:|
| limaçon, speeds 1 and 2 | 144 | 144 |
| trifolium, speeds 1 and -2 | 144 | 144 |
| rose, speeds 1 and -10 | 1440 | 720 |
| rose, speeds 1 and 10 | 1438 | 719 |

## What is real and what is assumed

**Real:** the spot positions, in the order they were recorded.

**Assumed: the clock.** The note prints no times, and no recorded clock can be obtained: these
four scans are all the measured data there is. Each row was given the time 0.4 s times its row
number. Only the equal steps matter: another step length would rescale the speeds and change
nothing else. The step 0.4 s puts the faster wedge at about 22 degrees per second, below the limit
of the mount. There is some support for equal steps in the data: in all four scans the faster
wedge advances 8.8 to 9.2 degrees per row. Since December 1 the step length is no longer part of
the assumptions (see "Every even clock" below).

**Left out: the first 16 rows of every scan.** The motors start from rest at the home position.
The distance between consecutive spots grows over the first dozen rows, and a constant speed is
what the model assumes.

**Known to be off: the scan with speeds 1 and 10.** It has 719 points where its mirror image has
720, and two of its steps are twice as long as their neighbours (rows 255 and 261). The profiler
dropped samples there, so equal time steps are wrong for the rows after them. The scan was run
like the others, under the same rule, and the result is reported as it came out.

**The class** (`certified.NOTE`, PROOFS.md section 15): two PS810 wedges and one flat plate, in
any of the three places; wedge angle 3.8750 to 3.8917 degrees (the catalogue tolerance); gap
between elements 0.5 to 12 mm; last element to detector 20 to 80 mm; launch within 0.35 degrees;
source offset within 0.7 mm; speeds up to 25 degrees per second. The note does not give the
distances of its bench, so the ranges are wide. The stock model is not exactly that bench: it has
three elements of 3 mm, flat face first, where the bench has two wedges of 3.86 mm with the first
one reversed and no plate.

The solver was given the times, the spots, the tolerance and this class. Nothing else: not the
speed ratios, not which place holds the plate.

## What was asked, and the rule

Fixed in `run_real.py` before the first run of the certified solver on these scans:

1. Is there a setting of the class that puts every spot within 10 µm, the tolerance of all the
   simulated runs?
2. What is the best possible match? The answer has two parts. **Found:** a setting, and the
   largest distance between its spots and the measured ones, checked in bracketed arithmetic.
   **Proved:** a tolerance for which it is proved that no setting of the class puts every spot
   that close.
3. The proof of part 2 once more in airtight mode.

Before that first run I had looked at the scans with ordinary least squares, to find the dropped
samples and the start-up of the motors. The rule above was written after that look and before any
certified result. While the solver was being made to cope with these scans the run was started
three times; the numbers below are from the third run, all four scans from start to end. One
later change to the solver (box cutting became a property of this class, where it stays switched
on) does not touch this run; the first scan was run again afterwards and gave the same numbers.

## Results

**Question 1.** For all four scans the answer at 10 µm is NO, proved in a tenth of a second by the
first stage. That is the expected answer: the measured spots scatter by far more than 10 µm.

**Questions 2 and 3.**

| Scan | Spots used | Found: a setting with every spot within | Proved: no setting with every spot within | The same proof in airtight mode | Speed ratio of the setting found (the note says) | Time |
|---|---:|---:|---:|---|---|---:|
| limaçon | 128 | 77.9 µm | 76.3 µm | NO at 76.3 µm, 53 s | 1.9957 (2) | 105 s |
| trifolium | 128 | 102.6 µm | 98.5 µm | NO at 98.5 µm, 69 s | -1.9981 (-2) | 143 s |
| rose, speeds 1 and -10 | 704 | 163.9 µm | 137.7 µm | NO at 137.7 µm, 148 s | -10.041 (-10) | 592 s |
| rose, speeds 1 and 10 (dropped samples) | 703 | 500.6 µm | 160.0 µm | NO at 160.0 µm, 2 s | 10.023 (10) | 968 s |

How to read a row: for the limaçon, the solver returned a full setting whose path passes within
77.9 µm of every one of the 128 measured spots, in x and in y, and it proved that no setting of
the class gets every spot within 76.3 µm. So the best possible match of that scan is pinned to an
interval 1.6 µm wide. "Time" is the whole procedure for that scan, single thread.

![measured spots and the path of the setting found](real_scans_fit.png)

### What the settings look like

| Scan | Wedges in places | Turn per row, slow and fast wedge | Gap | Last element to detector | Launch |
|---|---|---|---:|---:|---|
| limaçon | 1 and 3 | 4.427° and 8.836° | 0.62 mm | 41.97 mm | 0.350°, -0.262° |
| trifolium | 2 and 3 | -4.413° and 8.818° | 3.26 mm | 41.68 mm | 0.350°, 0.350° |
| rose, 1 and -10 | 2 and 3 | -0.890° and 8.940° | 2.02 mm | 41.22 mm | -0.350°, 0.350° |
| rose, 1 and 10 | 1 and 2 | -0.920° and -9.218° | 5.80 mm | 32.81 mm | 0.350°, 0.105° |

"Turn per row" does not depend on the assumed clock. All 18 numbers of each setting are in
`real_results.json` and in `run_real.log`.

### What this shows

- **The solver works on measured spots.** It was handed spots and a clock and returned, without
  being told anything else, a setting that reproduces each scan, and a proof of how good a match
  is possible at all. Each proof was repeated in airtight mode with the same answer.
- **The speeds agree with the bench.** The note gives the speed ratios 2, -2, -10 and 10. The
  settings found have 1.996, -1.998, -10.04 and 10.02.
- **The geometry is consistent between scans.** In the three scans without dropped samples the
  wedge nearer the detector comes out at an effective distance of 41.2 to 42.0 mm from it and the
  other one at 45.2 to 47.2 mm, and the nearer wedge is the faster one each time. These scans
  were solved independently.
- **A 10 µm tolerance is far from what this bench delivers.** In the three good scans the
  measured spots are off the setting found by 33 to 79 µm (root mean square) along the path and
  by 37 to 54 µm across it (`residuals.py`), and the worst spot is 78 to 164 µm away. That is the
  scatter of the measurement, not a limit of the solver: the proof says no setting of the class
  does better. (Corrected on December 1; the first version of this README gave 33 to 52 µm,
  which was not computed from the stored settings.)
- **The fourth scan shows what a wrong clock does.** With equal time steps no setting gets
  closer than 160 µm (proved), and the best one found is 501 µm off at its worst spot. Its
  misfit is 300 µm along the path against 77 µm across it, the signature of spots that were
  recorded later than the clock says. Between 160 and 501 µm the solver gave no answer within
  its time limit of four minutes per run.

### Every even clock (December 1)

The step of 0.4 s was a guess. It can be taken out. If the rows were recorded at equal steps, the
spots depend on the wedge angles at the row numbers only, and turning a wedge by a whole extra
turn per row changes nothing. So it is enough to use the row number as the clock and to allow
every speed up to half a turn per row: a proof of NO for that covers every clock with equal steps,
whatever the step, and every motor speed (PROOFS.md, Lemma 27). `run_clock_checks.py`, rule fixed
before the run.

| Scan | Found: every spot within | Proved for every even clock: no setting within | The same in airtight mode | The setting found respects the motor limit if a row took at least |
|---|---:|---:|---|---:|
| limaçon | 77.9 µm | 76.3 µm | NO | 0.35 s |
| trifolium | 102.6 µm | 98.5 µm | NO | 0.35 s |
| rose, speeds 1 and -10 | 163.9 µm | 137.7 µm | NO | 0.36 s |
| rose, speeds 1 and 10 (dropped samples) | 500.6 µm | 160.0 µm | NO | 0.37 s |

Nothing changed: the same settings, the same proved values. The last column is a by-product. If
the mounts stayed within their rated 25 degrees per second, a row took at least 0.35 to 0.37 s,
so the profiler recorded at most about 2.8 rows per second, and all four scans agree on that.

**The fourth scan with its missed rows counted.** Rule, fixed before the run: a step between
consecutive spots longer than 2.2 times the median step of its scan is one missed row. The rule
changes only the fourth scan (after rows 255 and 261). With the two rows counted, its best match
improves from 501 to 420 µm and the proved value stays at 160 µm. So two missed rows are not
the whole story of that record, and it remains the one scan that no setting reproduces well.

### What it does not show

- **The clock was not recorded.** What is assumed is that the rows were equally spaced in time.
  The step itself is not assumed. Nothing in these scans can check more, and no recorded clock
  can be obtained.
- **Only the existence question was asked.** The setting found is one setting that reproduces
  the scan. It is not claimed to be the bench: the data fix the two tone sizes, and gap, distance
  and the place of the plate can share them in several ways (the table of settings above shows
  that they do).
- **The class ranges are active.** In every setting found the launch direction sits at its limit
  of 0.35° and the wedge angles at an end of the catalogue band. A class with wider ranges could
  allow a slightly better match. The proofs hold for the class as stated.
- **One bench, two wedges.** No measured three-wedge scan was available.
- **Loose tolerances are slow.** With 704 spots one solver run near the best error takes one to
  one and a half minutes, and the interval between "found" and "proved" is 26 µm wide for the
  third scan, against 1.6 and 4.1 µm for the two short scans.

## Reproduce

Single thread. About 30 minutes for `run_real.py` and 50 minutes for `run_clock_checks.py`.

~~~powershell
python -B extract_thorlabs.py
python -B run_real.py
python -B run_clock_checks.py
python -B plot_real.py
python -B residuals.py
~~~

One scan, by the general command of the folder above:

~~~powershell
python -B ..\solve_scan.py thorlabs_fig10_limacon_1_2.csv --class note --dt 0.4 --skip 16 --best --airtight
~~~

## Files

| File | Purpose |
|---|---|
| extract_thorlabs.py | reads the measured points out of the PDF figure |
| thorlabs_fig10_*.csv | the four scans: row number, x and y in millimetres |
| thorlabs_fig10_extraction.json | scale and counts of the extraction |
| run_real.py, run_real.log, real_results.json | the protocol, its log and every step of every run |
| run_clock_checks.py, run_clock_checks.log, real_clock_checks.json | the same for every even clock, and the fourth scan with missed rows counted |
| plot_real.py, real_scans_fit.png | the figure |
| residuals.py, real_residuals.json | misfit of the settings found, along the path and across it |
