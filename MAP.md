# Repository map and timeline

Updated December 3, 2026. Start here, then read the latest entries of `DIARY.md`, the full research
log. `README.md` is the public overview. `LOCAL_ONLY.md` lists what is kept out of git.

## Where things are

| Folder | What it holds |
|---|---|
| `research/full18/` | Current work on the coupled vector Snell model with all 18 numbers unknown. Its `README.md` and `REPORT.md` are the guide. One dated folder per study, listed below. |
| `experiments/` | Reproducible batteries and studies for the frequency lattice method and the September to November 2026 closure work. Dated folders hold one study each; `results/` holds their outputs. |
| `risley_lattice/` | The frequency lattice package (speeds, angles, `solve9`, `solve18`) and the validated arithmetic and certificate modules built on it. |
| `formal/` | Lean 4 proofs: certificate logic, model algebra and generated certificate instances. The build lives outside Dropbox (see `formal/README.md`). |
| `paper/` | The Inverse Problems manuscript (`main.tex`), figures, notes, theory drafts (`P2_THEORY_2026_09_28/`) and the baseline scripts the paper compares against. |
| `reverse_problem_v2/` | The canonical forward model `core.py` used by the earlier solvers. |
| `forward_problem/`, `_old/` | Legacy forward model and gallery. Different physics from the paper; kept for history. |
| `resources/` | Reference list (`REFERENCES.md`), the MATLAB model and early notes. |
| `output/` | Example galleries. |

### `research/full18/`, by date

| Folder | Study |
|---|---|
| `REPORT.md`, `theory/`, `solver/`, `certificate_engine/`, `stable_model/`, `structure/` and the undated folders | The exact inverse imported on October 6, 2026: the complete compatible set for a finite record, in principle |
| `continuation_2026_10_12` to `continuation_2026_10_23` | Computational reformulations of that inverse and a layered exact inverse |
| `feasibility_2026_11_18`, `practical_2026_11_18`, `phase3_2026_11_18` | From a timed workpiece to one verified scanner; 200-spot feasibility; slow scans and a single altered spot |
| `global_2026_11_18`, `global_separation_2026_11_18`, `total_decision_2026_11_18` | Global certificates read one reading at a time; the Any Refinement decision procedure |
| `realistic_yes_2026_11_18`, `yes_guarantee_2026_11_18` | Fast YES on catalogue benches; YES over a full-turn stock range |
| `clock_recovery_2026_11_19`, `tracking_limits_2026_11_20`, `tracking_boundary_2026_11_22` | Recovering a scanner from clock phases; how fast two or three wedges can track a field |
| `realistic_batch_2026_11_24` | Fresh blind test on realistic scans |
| `guarantee_2026_11_30` | Certified yes or no for two-wedge and three-wedge scans; the four measured Thorlabs scans (`real_scans/`) |
| `blind_full_prior_2026_12_01` | Blind recovery of all 18 numbers over realistic ranges; the real scans |
| `proof_search_2026_12_03` | Proof search on the measured limaçon scan, fixed test in `TARGET.md`; still open |
| `two_screen_2026_12_03` | A second scan with the detector moved back: model check and a measurement plan |

### `experiments/`, dated folders

| Folder | Study |
|---|---|
| `p2_theory_2026_09_28` | Reproducers for the theory drafts, including the two-screen inverses of October 1 |
| `meeting_oct6` | Follow-ups for the October 6 meeting |
| `decision_2026_11_01`, `solver_finish_2026_11_01` | Solve-or-decide on actual records; solver integration |
| `global_recovery_2026_11_01`, `global_exclusion_continue_2026_11_01`, `global_joint_exclusion_2026_11_01` | Global recovery and exclusion attempts over the full prior (unresolved) |
| `apriori_bounds_2026_11_02`, `bound_first_2026_11_02`, `recoverability_2026_11_02`, `observation_ambiguity_bound_2026_11_02`, `global_dual_bound_2026_11_02`, `global_positive_lp_2026_11_02` | Accuracy decisions from the observations alone |

## How far we have come

| When | What changed |
|---|---|
| April and May 2024 | First forward model of the scanner. |
| August and September 2025 | Simulation and workpiece projection; a first reverse model. |
| April 2026 | First inverse solver and paper draft: fit all numbers by global optimisation, starting from FFT speeds and a trained network. It worked only when the start landed close to the answer. |
| July 2026 | Frequency lattice method: speeds from the spectrum, then angles, with no brute force. On simulated noise-free scans, all 18 numbers recovered to 1e-11 with nothing assumed known, in 26 of 30 cases. |
| August 2026 | Error control made deterministic: worst-case certificates in validated arithmetic, no statistics. Lean formalization of the certificate logic begins. |
| September 2026 | Lisa's large simulated campaign classified; local identifiability proved at every admissible failure; identifiability theory (layer stripping). |
| October 1, 2026 | Two screen planes in theory: with wedges stopped at chosen angles and read at two planes, every number follows from direct formulas. |
| October 6, 2026 | Exact inverse for the coupled vector model, all 18 unknown: the complete set of compatible setups for a finite record, in principle. Its computing cost is the open problem. |
| November 2026 | The target restated: for a scan, either a setup within tolerance or a proof none exists. Global certificates, a two-sided decision procedure, tracking limits, blind tests. |
| November 30, 2026 | First measured scans (Thorlabs application note, two wedges). For a class with two catalogue wedges, the best possible match to the limaçon is pinned between 76.3 and 77.9 µm. |
| December 1, 2026 | Over realistic ranges with nothing given, a setup is found that redraws each real scan, worst spot within 1.3% to 5.6% of the pattern width. Those setups are not the real bench: one scan does not contain the 18 numbers at the bench's noise. |
| December 3, 2026 | Proof search on the limaçon (still open). Model check of a second scan at a second detector distance: it pins the screen distance, not glass against wedge angle for 4 degree wedges. |

## Where it stands

* **Exact inverse in principle:** done for the coupled vector model (October 6).
* **Finding a setup that redraws a scan:** works on simulated scans over realistic ranges, and
  redraws the four measured scans within 1.3% to 5.6% at the worst spot.
* **Proving that no setup comes closer than a tolerance, over the broad ranges:** open. Done only
  for the narrow class of November 30.
* **The real bench's numbers from one measured scan:** not possible at the bench's noise. It needs
  more measurements, such as a second detector distance or the ghost reflections.
