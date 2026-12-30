# Repository map and timeline

**December 30, 2026.** [Project overview](../README.md) · [Independent review](../CLAUDE.md) · [Research log](../DIARY.md) · [Storage and privacy](../LOCAL_ONLY.md)

## Working set

Use `research/full24/` for the current model and `tools/` for checks. [`manuscript/`](../manuscript/README.md) holds the paper and `review/` says how to check it. GitHub has the same folders. [What is not on GitHub](../LOCAL_ONLY.md) lists the differences. Open the editor workspace for a scoped search. The archive keeps the earlier models together. Opening their data may download it from Dropbox.

## Contents of the folders

The [path map](storage/paths.tsv) gives the original and current locations.

| Folder | What it holds |
|---|---|
| [`research/full24/`](../research/full24/README.md) | Current work: three prisms with both faces tilted, 24 unknowns. One dated folder per study, listed below. |
| [`archive/full18/`](../archive/full18/README.md) | Closed: first faces square to the axis, 18 unknowns. Holds the [Lean proofs](../archive/full18/research/full18/finite_2026_12_24/README.md) of the timing theorems, the [feasibility solver](../archive/full18/research/full18/realizability_2026_12_22/engine/README.md) with its [command line](../archive/full18/research/full18/solve_scan.py), the [report](../archive/full18/research/full18/REPORT.md) of October 3 and the package [`risley_lattice`](../archive/full18/risley_lattice/README.md) (speeds, angles, `solve9`, `solve18`, validated arithmetic). |
| `archive/independent-axis/experiments/` | Reproducible batteries and studies for the frequency lattice method and the September to November 2026 closure work. Dated folders hold one study each; `results/` holds their outputs. |
| `archive/independent-axis/formal/` | Earlier Lean 4 proofs of certificate logic, model algebra and generated certificate instances. The build lives outside Dropbox (see `archive/independent-axis/formal/README.md`). |
| `tools/` | [Review command](../tools/review.py), [evidence audit](../tools/audit_repository.py) and [archive input reconstruction](../tools/prepare_scan_bundle.py). |
| `archive/optics-drafts/`, `archive/frozen-paper/` | Earlier drafts of the paper. Not on GitHub. |
| `archive/independent-axis/paper/` | The earlier Inverse Problems manuscript (`main.tex`), figures, notes, theory drafts (`P2_THEORY_2026_09_28/`) and the baseline scripts the paper compares against. |
| `archive/independent-axis/reverse_problem_v2/` | The canonical forward model `core.py` used by the earlier solvers. |
| `archive/independent-axis/forward_problem/`, `archive/first-inverse/` | Legacy forward model and gallery. Different physics from the paper; kept for history. |
| `docs/references/` | Reference list (`REFERENCES.md`), the MATLAB model and early notes. |
| `archive/galleries/` | Example galleries. |

### `research/full24/`, by date

| Folder | Study |
|---|---|
| [`audit_2026_12_29`](../research/full24/audit_2026_12_29/general_wedge_proof.md) | Prisms with two tilted faces: written proof for 23 consecutive exposures, with its certificates and checks |
| [`recover24_2026_12_29`](../research/full24/recover24_2026_12_29/README.md) | Blind search for all 24 unknowns, run once on 200 random scans |
| [`direct24_2026_12_30`](../research/full24/direct24_2026_12_30/README.md) | Which combinations of the 24 numbers a scan shows, and a direct solver built on them |
| [`solver24_2026_12_30`](../research/full24/solver24_2026_12_30/README.md) | That solver as a package with examples and tests |
| [`units_2026_12_30`](../research/full24/units_2026_12_30/README.md) | The results and certificates in pure numbers |
| [`unknown_times_2026_12_30`](../research/full24/unknown_times_2026_12_30/README.md) | Written proof for 23 spots at unknown times and in unknown order |
| [`timed_positions_2026_12_30`](../research/full24/timed_positions_2026_12_30/README.md) | Written proof for chosen times (13 spots for three prisms, 10 for two) and for 17 consecutive exposures of two prisms |
| [`optics_paper_2026_12_30`](../research/full24/optics_paper_2026_12_30/README.md) | Figures and tables of the paper: third-order lines, error amplification, measured scans, timing and motor limits |

### `archive/full18/research/full18/`, by date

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
| [`passive_uniqueness_2026_12_13`](../archive/full18/research/full18/passive_uniqueness_2026_12_13/README.md) | Generic one-screen identification, rational optical reconstruction, clock dependence and sample counts |
| [`positive_majorant_2026_12_13`](../archive/full18/research/full18/positive_majorant_2026_12_13/README.md) | Uniform angular spectrum and speed exclusions over the December prior |
| [`clock_invariance_2026_12_13`](../archive/full18/research/full18/clock_invariance_2026_12_13/README.md) | Solvability and uniqueness when times, clock rate or point order are missing |
| [December 24 proof chain](../archive/full18/research/full18/finite_2026_12_24/README.md) | Global verification, optical rigidity, alignment and finite exceptional times |
| [`geometry_2026_12_25`](../archive/full18/research/full18/geometry_2026_12_25/README.md) | Timed inversion with unknown prism thicknesses |

See the [December study index](../archive/full18/research/full18/DECEMBER.md) for the initial 14 studies,
including the December 22 geometry and feasibility work and the December 23
wedge-count proofs. The [command-line entry point](../archive/full18/research/full18/solve_scan.py)
runs the coupled feasibility solver.

### `archive/independent-axis/experiments/`, dated folders

| Folder | Study |
|---|---|
| `p2_theory_2026_09_28` | Reproducers for the theory drafts, including the two-screen inverses of October 1 |
| `meeting_oct6` | Follow-ups for the October 6 meeting |
| `decision_2026_11_01`, `solver_finish_2026_11_01` | Solve-or-decide on actual records; solver integration |
| `global_recovery_2026_11_01`, `global_exclusion_continue_2026_11_01`, `global_joint_exclusion_2026_11_01` | Global recovery and exclusion attempts over the full prior (unresolved) |
| `apriori_bounds_2026_11_02`, `bound_first_2026_11_02`, `recoverability_2026_11_02`, `observation_ambiguity_bound_2026_11_02`, `global_dual_bound_2026_11_02`, `global_positive_lp_2026_11_02` | Accuracy decisions from the observations alone |

## Main steps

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
| December 13, 2026 | A proof of generic global identification from seventeen exact positions on the original clock, with a sharp minimum of ten exposures for a designed schedule. Separate uniform spectral and cancellation bounds cover the December ranges. |
| December 22, 2026 | Feasibility engine, blind and unordered scans, and tests of the effect of the observation window. |
| December 23, 2026 | Two active wedges suffice for all twelve decoded drawings under the stated model. The lower bound holds through 5% in the comparison class. See the [proof scope](../archive/full18/research/full18/end_to_end_2026_12_23/README.md). |
| December 24, 2026 | Indexed the studies, separated review outputs from proof inputs and checked the frozen sources. |
| December 29, 2026 | Both faces of every prism may be tilted, which makes 24 unknowns. [Written proof](../research/full24/audit_2026_12_29/general_wedge_proof.md) that 23 consecutive exact positions determine almost every setup. A [blind search](../research/full24/recover24_2026_12_29/README.md) found verified fits for 193 of 200 simulated scans with errors. |
| December 30, 2026 | [Written proof](../research/full24/unknown_times_2026_12_30/unknown_times.md) that 23 exact positions also determine almost every setup when their times and their order are unknown, up to an affine change of time. [Results in pure numbers](../research/full24/units_2026_12_30/README.md). [Direct solver](../research/full24/solver24_2026_12_30/README.md) for all 24 unknowns, tested on a few setups. The paper goes on GitHub. The studies with 18 unknowns move to the archive. [Written proof](../research/full24/timed_positions_2026_12_30/timed_positions.md) that 13 exact positions at chosen times are enough for three prisms and 12 are not. The [paper](../manuscript/README.md) is written again as an optics paper of 11 pages about timed scans. |

## Status

For three prisms with both faces tilted, 13 exact positions on one calibrated screen determine almost every setup when the times can be chosen, and 12 do not. For two prisms the numbers are 10 and 9. At consecutive exposures 23 positions are enough for three prisms and 17 for two. At unknown times 23 positions determine three prisms up to an affine change of time. When the entrance faces of three prisms are perpendicular to the axis, 17 consecutive exposures suffice, and ten is the smallest number when the times can be chosen ([timed theorems](../archive/full18/research/full18/finite_2026_12_24/README.md), checked by Lean). The smallest number of consecutive exposures remains open in all cases. The [guide to the proofs](proofs.md) gives the exact conditions.

The [compatible-set inverse](../archive/full18/research/full18/REPORT.md) is constructive in principle. A practical complete search across the full prior remains open. Noise can leave widely separated scanner settings compatible with the same record. Programmable reproduction has its own [decoded-mask evidence](../archive/full18/research/full18/end_to_end_2026_12_23/README.md).
