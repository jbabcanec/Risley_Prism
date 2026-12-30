> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/normalized_secant/README.md)

# Source-eliminated native comparisons: bounded negative control

`normalized_secant_native_graph.py` supplements the frozen normalized temporal
graph with exact same-axis sample comparisons. At qualified ports, all three
transfer gains are positive. Dividing the exact output by `A1*A2*A3` leaves
the common term `source + 6*T0 + 3*g1`; it cancels between samples. The
remaining shared gap and screen distance remain unknown. Output nodes retain
the complete actual observation bands: no observed midpoint is imposed as
an exact output.

There are 69 added comparison equalities and 4,876 graph nodes. All original
18 native prior and target headers are unchanged. An exact cleared-
denominator polynomial identity, canonical graph reconstruction, independent
source audit, and blind-candidate interval retention pass. The candidate is
only a point control/header here. No truth is read.

`comparison.json` records the matched 256 largest exact-volume branches from
the wrong-order quartercell3 search. Baseline and new graph both empty the
same three cells. Retained volume is identical to rounding precision
(`.8129148168335231` versus `.8129148168335232`), with no speed or phase
contraction improvement. Runtime is 9.63 versus 12.80 seconds. These sweeps
are measurements; they are not separately promoted as new proof stages.

`lp_controls/summary.json` records three coupled linear relaxations: the old
graph on the proved OBBT seed, the new graph on that same seed, and the new
graph on its largest pending branch (1781). All three return numerical
phase-I objective zero and exactly replayed dual margin zero. They use
14,357, 16,415 and 16,428 inequalities respectively, with 8.18 seconds total
solver time under the 55-second aggregate budget. Numerical feasibility of a
relaxation does not prove physical compatibility. Native promotion of any
future positive linear witness must additionally replay its complete bound
snapshot and native scope chain; the control reports say this explicitly.

The experiment therefore exposes a remaining nonlinear dependency problem.
Source cancellation alone does not eliminate the wrong physical order under
broad nuisance priors. All unselected and unresolved regions are retained.
No global recovery or unrecoverability claim follows.
