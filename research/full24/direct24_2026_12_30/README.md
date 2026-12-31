# Direct solver for all 24 unknowns

**December 30, 2026.**

**What the solver is told:** 200 spots and their times, the prism thickness of 3 mm, the reference distance of 6 mm for the offset, and the ranges of the screen distance, gap and glass, which it uses only to choose one starting setup. **What it is not told:** any of the 24 numbers, the order of the prisms, or which faces are tilted.

**Status in one line:** it recovers all 24 numbers from exact spots on the three setups it was run on, in 10 or 11 steps and about 0.3 s. It has not been run on random scans.

The numbers below are in the units of the code: thickness 3 mm and 20 exposures per second. Divide lengths by 3 and speeds by 20 for the pure numbers of the manuscript.

## Motivation

The December 29 search ([recover24_2026_12_29](../recover24_2026_12_29/README.md)) tries 60 starting setups and lets a standard fit work from each. On the reference scan with exact spots only the 10 starts with the prisms in the right order arrive, and the first of them needs 240 steps ([old_solver_trace.log](old_solver_trace.log)). The reason is its choice of unknowns. The scan does not depend on the glass or on a face tilt separately. It depends on certain combinations. [cubic_theory.md](cubic_theory.md) works out which, by writing Snell's law to third order, and the solver uses those combinations as its unknowns.

## Method

1. The three strongest lines of the spectrum give the speeds, the three circles and the center: 11 numbers.
2. For each of the six prism orders there is one start: symmetric prisms, middle gap, middle glass, screen at the far end of its range. Newton steps on the 11 big numbers, then on 21, with the glass held at 1.5.
3. The order with the smallest misfit is kept.
4. The glass is released and the steps continue on all 24.

Every step is one linear least-squares problem on the exact ray trace. There are no random numbers. [direct24.py](direct24.py) is the whole solver.

## Exact spots

[run_exact.py](run_exact.py), [run_exact.log](run_exact.log). The setups are in [setups.py](setups.py). Reference and tilted were chosen on December 29. Edge has every face tilted by 17 degrees (the class allows 18) and a far screen. It was written down before anything was run on it, and it was solved on its first run. After that run the starting screen distance was changed from the middle to the far end of the range, for the reason given in the code. That cut the steps on edge from 16 to 6 before the glass is released.

| Setup | Steps to rounding level | Time | Best wrong order stops at | Largest error in the 24 numbers | Exact check |
|---|---:|---:|---:|---:|---|
| Reference | 11 | 0.2 s | 61 um | 7.5e-13 | YES, 4.3e-10 um |
| Tilted | 11 | 0.3 s | 85 um | 1.7e-13 | YES, 4.1e-10 um |
| Edge | 10 | 0.3 s | 791 um | 1.4e-13 | YES, 1.4e-9 um |

The December 29 search took 17 s and 18 s on the first two.

## Spots with errors

[run_noisy.py](run_noisy.py), logs `run_noisy_*.log`, all numbers in `ranges_*.json`. Every coordinate is within 5.5 um of the true spot. The answer to such a scan is a range for each number: how far it can go with all 400 coordinates still within 5.5 um ([ranges.py](ranges.py)). Each end of each range is an explicit setup, and all 126 ends pass the exact checker of December 29. So the true ranges are at least this wide. That they are not wider is not proved.

| Number | Reference: true, range | Tilted: true, range | Edge: true, range |
|---|---|---|---|
| Speeds (turns per second) | within 4.4e-6 | within 4.0e-6 | within 1.4e-6 |
| Screen (mm) | 125, 124.06 to 125.84 | 125, 124.19 to 125.91 | 185, 184.89 to 185.19 |
| Gap (mm) | 8, 7.54 to 8.53 | 8, 7.52 to 8.47 | 3, 2.92 to 3.05 |
| Glass 1 | 1.475, whole window | 1.475, whole window | 1.460, 1.450 to 1.475 |
| Glass 2 | 1.525, 1.487 to 1.550 | 1.525, 1.482 to 1.550 | 1.540, 1.533 to 1.548 |
| Glass 3 | 1.500, 1.476 to 1.528 | 1.500, 1.479 to 1.532 | 1.490, 1.486 to 1.493 |

The window is 1.45 to 1.55. With exact spots and the three glasses set to any corner of the window, the other 21 numbers can be retuned to match every spot of the reference scan within 3.8 um and of the tilted scan within 4.3 um ([check_theory.log](check_theory.log)).

## Effect of the laser direction on the glass index

The theory says the glass of a prism shows only through the direction the beam has when it reaches that prism. For the first prism that is the tilt of the laser. [run_beam.py](run_beam.py) repeats the reference scan with the laser tilted and shifted, same errors:

| Laser | Glass 1 (true 1.475) | Glass 2 (true 1.525) | Glass 3 (true 1.500) |
|---|---|---|---|
| 1.8 degrees, 3.6 mm off axis | whole window | 1.487 to 1.550 | 1.476 to 1.528 |
| 5 degrees, 3.6 mm | whole window | 1.509 to 1.550 | 1.486 to 1.528 |
| 10 degrees, 8 mm | 1.456 to 1.503 | 1.518 to 1.537 | 1.492 to 1.509 |

Apertures are not modeled. Whether 10 degrees and 8 mm fit through real mounts was not checked.

## Speeds above 100 Hz

[run_speed.py](run_speed.py), [run_speed.log](run_speed.log). The solver uses turns per exposure, so the range in Hz depends on the camera: at equally spaced exposures every speed below half the frame rate can be read, in either direction. With 1000 frames per second that is -500 to 500 Hz. The three setups with the speeds 455, -320 and 130 Hz were solved from exact spots in 0.2 to 0.3 s, with speed errors below 1e-13 Hz and errors of the other 21 numbers below 1e-10. With spot errors of up to 5.5 um the speeds came back within 1e-4 Hz. A speed of 620 Hz comes back as -380 Hz, because it gives the same spots.

## Exceptional setups

[exceptions.py](exceptions.py), logs `exceptions_part*.log`. The table counts how many of the 24 numbers 23 exact spots fix locally. 24 means no other setup close by gives the same spots. It does not rule out a distant one.

| Setup | Numbers fixed |
|---|---:|
| Reference | 24 |
| Same glass in all three prisms | 24 |
| All three entrance faces square to the axis | 24 |
| Three identical catalogue wedges (3 degrees 53 minutes), laser off the axis | 24 |
| The same with the first prism turned round | 24 |
| The same with speeds 1, -1, 2 | 24 |
| The same with the laser exactly on the axis | 23 |
| Third prism a flat window square to the axis | 23 |
| First prism a flat window square to the axis | 22 |

Two more from [sens24.log](../recover24_2026_12_29/sens24.log): first prism not turning 19, speeds 5, 10, -5 at 20 spots per second 11.

The general theorem was first proved only for the setups that can be reached from the reference setup without the light ever being cut off. That restriction is gone since Proposition D of [unknown_times.md](../unknown_times_2026_12_30/unknown_times.md). Before that, [family.py](family.py) found such a route for all 200 random setups of the December 29 test, in floating point at 1,000 points per leg ([family.log](family.log)).

## Not done

- No random scans. Three setups say nothing about how often the solver succeeds.
- The speeds are read as the three strongest lines. A prism so weak that its circle is smaller than the lines of the second layer will be misread. The December readers handle more of those cases and are not connected here.
- Other setups are not excluded, near or far. A fit is certified, its uniqueness is not.
- The edition of December 29 describes only the search of that day. The [paper of December 30](../../../manuscript/edition_2026_12_30/README.md) describes both programs in Sections 3C and 5.
