# Blind search for all 24 unknowns of three general wedges

**December 29, 2026.**

**What the search is told:** 200 spots and their times (20 per second), the tolerance, the prism thickness of 3 mm, the reference distance of 6 mm for the offset, and the limits of its search (below). **What it is not told:** any of the 24 numbers, the order of the prisms, or which faces are tilted. The December 1 finder solved for 18 numbers with the six entrance slopes fixed at zero. Here they are unknowns like the rest.

**Status in one line:** on 200 random scans with errors of up to 5.5 um the search returned an exactly checked setup for 193 and missed 7. The returned setups reproduce the scans and have the right speeds. Their glass indices and face tilts are often not those of the generating setup.

## Limits of the search

| Quantity | Limit |
|---|---|
| Rotor rates | at most 3.5 turns per second |
| Each of the six faces | tilted by at most 18 degrees, toward any direction |
| Glass index | 1.45 to 1.55 |
| Screen distance | 50 to 200 mm |
| Gap | 2 to 15 mm |
| Incident ray | each tilt within 2 degrees, each offset within 5 mm |

## How it works

1. **Speeds.** The speed readers of [blind_full_prior_2026_12_01/finder.py](../blind_full_prior_2026_12_01/finder.py) propose signed speed triples. That file is imported and unchanged.
2. **Start.** To first order a wedge acts through its wedge vector, the exit slope minus the entrance slope. The three tones of the scan give the three wedge vectors once an index and the distances are guessed. Starts: five guesses for index and distances, six prism orders, two ways to share the wedge vector between the faces. Sixty starts for each speed triple.
3. **Fit.** Least squares on the ray trace in all 24 numbers, then linear programs that push down the largest error ([finder24.py](finder24.py), model in [model24.py](model24.py)).
4. **Decision.** [checker24.py](checker24.py) traces the returned setup with interval arithmetic and outward rounding. Only a YES from it counts. It is separate code from the fitting model.

## The 200-scan test

One test, run once on December 29, 2026, with seed 20261230 ([realistic24.py](realistic24.py)). Each scan comes from 24 numbers drawn independently and uniformly over the whole class above. A draw is discarded when the ray does not pass all six faces at all 200 exposures (35 draws). Each coordinate is rounded to 1 um and gets an added error of up to 5 um. The tolerance is 10 um per coordinate and the time limit 300 s per scan. A scan counts as solved only when the exact check says YES.

Order of events:

1. A practice run on another seed (777, 8 scans, folder `practice/`) to see that the harness runs. All 8 were solved.
2. The hashes of the search, model, checker and test files, and of the two December files they import, were written to `frozen_2026_12_29.sha256`.
3. The test ran once, in four processes. The hashes were checked after the run and again after the summary. They match.
4. The seven misses were not examined. Nothing in the search was changed afterward and nothing was rerun.

| Result | Value |
|---|---|
| Solved and exactly checked | 193 of 200 |
| Missed, time limit reached | 7 (scans 14, 41, 57, 58, 109, 122, 199) |
| Search time over all 200 | median 15.3 s, 90th percentile 36.8 s, largest 334.9 s |
| Speed reader that produced the accepted triple | Fourier combinations 178, matrix pencil 5, three largest peaks 5, strongest signed lines 3, two wedges subtracted 2 |

How far the 193 returned setups are from the setups that generated the scans, largest component in beam order:

| Quantity | Median | 90th percentile | Largest |
|---|---:|---:|---:|
| Checked bound on the largest spot error (um) | 6.236 | 6.867 | 7.300 |
| Speed (turns per second) | 1.4e-6 | 6.5e-6 | 9.6e-5 |
| Face tilt (degrees) | 0.382 | 0.940 | 3.43 |
| Wedge vector (degrees) | 0.610 | 1.596 | 3.345 |
| Glass index | 0.0295 | 0.0709 | 0.0988 |
| Screen distance (mm) | 0.118 | 0.618 | 1.936 |
| Gap (mm) | 0.0624 | 0.286 | 0.836 |
| Incident tilt (degrees) | 0.00143 | 0.00687 | 0.0600 |
| Offset (mm) | 0.00416 | 0.0194 | 0.0739 |

What this says in plain words:

- The speeds come back to 0.0001 turns per second in every solved scan, in beam order.
- The glass index does not come back. 47 of the 193 fits are off by more than 0.05 in an index, and the search window is only 0.1 wide. 118 are off by more than 0.30 degrees in a face tilt. 119 are off in one or the other, and 17 of those reproduce the scan within 5.5 um, the size of the errors that were put in.
- Scan 65 gives two setups that both pass the exact check against the same scan (5.488 um and 6.027 um). Their screen distances are 189.20099 and 187.26507 mm. No method can know the screen distance from that scan to better than half the difference, 0.968 mm.
- All 193 generating setups pass the exact check against their own scans, largest error 5.500 um.
- A miss means "not found in 300 s". A setup in the class exists for each of the seven missed scans, the one that generated it, so each miss is a failure of the search.

Files: `realistic24_results_20261230_part{0..3}of4.json` (every scan, the generating numbers, the returned numbers and the scan itself), `realistic24_20261230_part{0..3}.log`, [summary24.py](summary24.py) with `summary24_20261230.log` and `.json`.

## Two chosen setups

Both setups were chosen before any run ([one_scan.py](one_scan.py)). "Reference" is the reference setup of the proof note. "Tilted" is the same three wedges, each tilted as a whole in its mount by 9 to 11 degrees. A tilt of a whole prism does not show in the first-order trace, so it is the hard case for step 2.

| Setup | Spots | Time | Exact check | Largest spot error | Numbers returned |
|---|---|---:|---|---:|---|
| Reference | exact (double precision) | 17 s | YES | 4.4e-10 um | all 24, differences at most 2.3e-13 (index), 6.8e-13 mm |
| Tilted | exact (double precision) | 18 s | YES | 4.1e-10 um | all 24, differences at most 2.9e-13 (index), 2.7e-12 mm |
| Reference | rounded to 1 um plus up to 5 um error | 15 s | YES | 6.73 um | rates to 2e-6; slopes to 0.0056; indices off by up to 0.025; screen 0.25 mm |
| Tilted | rounded to 1 um plus up to 5 um error | 22 s | YES | 6.21 um | rates to 8e-7; slopes to 0.0047; indices off by up to 0.015; screen 0.07 mm |

Logs: `one_scan_exact.log`, `one_scan_noisy.log`, `one_scan_crooked_exact.log`, `one_scan_crooked_noisy.log`, with the full numbers in the JSON files beside them. In every run the first speed proposal was accepted.

With exact spots the 24 numbers come back because of the [theorem on consecutive exposures](../audit_2026_12_29/general_wedge_proof.md): for a generic setup no other setup has the same exact scan. With errors of 5 um the search returns a setup that reproduces the scan, and the glass index in particular is not pinned down. In the reference run the first index ended on the lower limit of the search.

## Other checks

- [check_model24.py](check_model24.py): the fitting model agrees with the independent tracer of the audit folder to 1e-12 mm on general wedges, and with the 18-number model of the December 25 edition to 5e-13 mm on square entrance faces.
- [sens24.py](sens24.py) with `sens24.log`: the sensitivity numbers of Section 7 of the edition of December 29 for 24 unknowns at the reference setup (singular values, exposure counts, screen distance, index shifts with the other 23 numbers refitted, ranks in the special operating conditions).

## Not done

- The seven misses were not looked at and the search was not adjusted to them. The count is 193 of 200 for this search on this class, from one seed.
- No proof that a scan has no setup in the class. A miss means "not found".
- Random scans with exact spots were not run. The exact-spot result is for the two chosen setups only.
- Thickness is given and the two gaps are equal, as in the manuscript.
