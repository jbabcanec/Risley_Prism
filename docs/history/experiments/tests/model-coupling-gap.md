> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/model_coupling_gap_2026_10_23/README.md)

# Per-axis model versus coupled vector-Snell model, same parameters

Computed 2026-10-23. `model_coupling_gap.py` evaluates the production forward model
(`reverse_problem_v2/core.py`, which traces x and y in separate planes) and the coupled
3D vector-Snell model (`research/full18/.../global_exclusion/structural_rivals.py`) on the
same 18 numbers for the 30 seed-2026 battery cases, 200 samples at 20 Hz, and reports the
maximum pattern discrepancy. Coordinate mapping: our ax -> wedge a, ay -> phase phi,
d_W -> d, gap -> g, bm_ax/bm_ay -> beta, bm_px/bm_py -> b. Both use source distance 6 and
thickness 3; no sign flips were needed (checked by the paraxial case).

Result (`table.txt`): the two models agree in the paraxial regime (half-degree wedges:
5.5e-4 on a pattern of size 4) and disagree by 1.6 to 36 percent of the pattern size at
the prior's actual angle ranges. Seven of the 30 cases are physically impossible in the
coupled model (negative traversal or exit discriminant) while the per-axis model traces
them without complaint. Every recovery rate measured on the per-axis model is therefore
a statement about that model, not about a physical prism.
