# Recovery rate under declared classes, from the saved September classification

Computed 2026-10-23 from `experiments/results/lisa_2026_09_10/classification_all/cases.jsonl`
(all 18,402 campaign failures with truths, physical status, exact-collision flags and
certified ambiguity thresholds). Class denominators are the campaign size 669,574 times the
prior fraction of each class, estimated by regenerating 60,000 cases with `model.case_at`
(same generator and speed clamp); relative error about 0.3 percent. No solver was run.
Conditions are on the true machine (a declared class). "Exact collision" means two speed
magnitudes exactly equal, which this generator produces by clamping |N| < 0.15 to 0.15; it has
measure zero in a continuous prior. Noiseless campaign, independent-axis model, T ladder to 80 s.
See `table.txt` for the output; `class_ceiling.py` reproduces it.
