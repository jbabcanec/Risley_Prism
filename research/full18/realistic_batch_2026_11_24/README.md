# Fresh blind test on realistic Risley scans

November 24, 2026. A new batch of simulated scans from stock Thorlabs PS810 wedges was given to the public solver. It received only the timed spots and the 10 µm tolerance. **It returned a verified scanner for 120 of 120 scans**, each with the default fast search. There were no misses. A second batch aimed at the solver's weak spots is reported below: 108 of 120, with every miss traced to one compute cap.

| Tier | What varies | Pairs | Triples | Typical time | Slowest |
|---|---|---:|---:|---:|---:|
| 1. Bench-like, Codex's own November 18 rule with new seeds | Speeds away from zero, starting angles within ±15°, wedge angle ±29″, spacing, distance, alignment, schedule | 30 of 30 | 30 of 30 | 1.5 to 1.7 s | 7.5 s |
| 2b. Any speed and any orientation | Each rotor anywhere in its motor range, any starting angle over the full turn, wedge angle ±30″, pair in any two of the three slots | 30 of 30 | 30 of 30 | 1.4 to 1.6 s | 2.5 s |

Times are for a new Python process each time, so about 1.2 s of each is startup. Tier 2b included a rotor turning at 0.0019 Hz and two rotors whose speeds differ by 0.00014 Hz.

## How the scans were made

A known scanner is traced through the coupled Snell model, each spot is rounded to 1 µm, and a bounded error of 4 to 6 µm is added to each coordinate. The generator then certifies that the generating scanner fits its own scan at 10 µm, so every scan has a solution. Pairs have 145 to 200 spots every 0.75 s with 20 ms timing jitter. Triples have 225 to 320 spots at 16 Hz with 2.4 ms jitter. Screen distance is 100 to 150 mm, gap 6 to 11 mm, launch tilt within 0.35°, source offset within 0.7 mm.

The sampling rule and the seeds were written into `fresh_batch.py` before any scan was drawn. Every draw was kept.

## The tier that tested nothing

Tier 2 as first written drew full-turn starting angles but used a scan generator that only accepts the narrow original phase range. That generator rejected all 60 draws, so the solver never ran on them. Those rows are in the results file as rejected. Tier 2b is the corrected version, with new seeds and the full-turn stock tracer that Codex's own stock tests use. Its rule was also fixed before drawing.

## What this does not show

- The scans are simulated from the same model the solver uses. Nothing here is bench data.
- Sampling is regular. Sparse or widely spread exposure times are the known weak spot and are not in this batch.
- Geometry stays in a bench-like range, not the whole allowed range (screen 50 to 200 mm, gap 2 to 15 mm, tilt to 25°).
- The added error leaves 4 to 6 µm of room inside the 10 µm tolerance. Scans that sit right at the tolerance edge are a different test.
- 120 of 120 is a finite test. It does not prove the fast search never misses.

## Weak spots

A second batch of 120 scans, same day, same solver, same hardware. Each condition changes one thing from the "any speed and any orientation" tier above. Ten pairs and ten triples per condition. Rules and seeds were fixed in `weak_spots.py` before drawing.

| Condition | What changes | Pairs | Triples |
|---|---|---:|---:|
| Wide geometry | Screen 50 to 200 mm, gap 2 to 15 mm, source offset to 5 mm, launch tilt to 25°, uniform over the whole stock range | 10 of 10 | 10 of 10 |
| Edge, 1 µm | Every coordinate pushed 9 µm from the truth, random sign | 10 of 10 | 10 of 10 |
| Edge, 0.1 µm | Every coordinate pushed 9.9 µm from the truth, random sign | 10 of 10 | 10 of 10 |
| Random times, 10 minutes | 60 to 100 exposures at random instants over 10 minutes | 10 of 10 | 10 of 10 |
| Random times, 1 hour | Same over one hour | 10 of 10 | **8 of 10** |
| Random times, 6 hours | Same over six hours | 10 of 10 | **0 of 10** |

**108 of 120 solved and verified.** Solved scans took 1.4 to 1.9 s each, startup included. In the wide geometry condition about two draws in five were skipped by the generator because the generating scanner clipped an aperture; drawing continued until ten valid scans per profile.

### Why the 12 misses happened

All 12 are three-wedge scans with random exposure times spread over an hour or more. In every one the solver's own diagnostics say the same thing: its wide-offset frequency search was skipped because an internal work estimate exceeded a fixed cap of 180,000,000 (`clock_recovery_2026_11_19/offset_spectrum.py`). The two one-hour misses were at 229 and 234 million. The six-hour scans were at 0.77 to 1.71 billion.

`cap_experiment.py` reruns those 12 scans with that cap raised to 3 billion. The change is made to a copy of the module held in memory; no solver file is edited. **All 12 then return a verified scanner, in 0.5 to 2.9 s each** in one warm process. So on these scans the cap, and nothing else, caused the miss, and the work estimate overstates the real cost by a wide margin.

This is an experiment, not a fix. The cap is still 180,000,000 in the solver. Raising it would change the behaviour that Codex's clock-stress check documents (a miss at a 20,090 s offset span), so that check and its README would need updating with it. Longer spans raise the work estimate further; where a raised cap stops being cheap was not measured.

### One step that did not run

The rule as first written retried the first three misses of each condition with a 30 second budget. The stock-profile command has no time-budget option and rejected the argument, so no retry ran. The retry was removed and the script now records the solver's diagnostics for each miss instead.

### Still not covered

Bench data. Scans with only a short arc of motion. Tolerances much tighter than 10 µm. Spans longer than six hours.

## Reproduce

Single threaded, about seven minutes in total. Run from the repository root.

~~~powershell
python -B research/full18/realistic_batch_2026_11_24/fresh_batch.py
python -B research/full18/realistic_batch_2026_11_24/fresh_batch.py tier2b
python -B research/full18/realistic_batch_2026_11_24/fresh_batch.py summary
~~~

The first command reruns tier 1 and the rejected tier 2 and rewrites the results file. The second appends tier 2b. Results: [fresh_batch_results.json](fresh_batch_results.json).

The weak-spot batch takes about six minutes and the cap experiment about one.

~~~powershell
python -B research/full18/realistic_batch_2026_11_24/weak_spots.py
python -B research/full18/realistic_batch_2026_11_24/weak_spots.py summary
python -B research/full18/realistic_batch_2026_11_24/cap_experiment.py
~~~

Results: [weak_spots_results.json](weak_spots_results.json) and [cap_experiment_results.json](cap_experiment_results.json).
