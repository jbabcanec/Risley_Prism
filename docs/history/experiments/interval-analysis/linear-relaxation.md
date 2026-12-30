> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/linear_relaxation/README.md)

# Lifted linear controls on retained native cells

These controls use eight deterministic strata representatives from the complete
retained 0.01 Hz frequency cube. Each cell retains all eighteen unknowns, full
phase ranges, the selected wedge-sign orthant, and the previously proved global
beam-Y lower bound. Neither truth nor a candidate selected the cells.

`matched_summary.json` compares three formulations on exactly the same cells:

| Graph | Rows per cell | Total construction | Total phase-I LP | New LP exclusions |
|---|---:|---:|---:|---:|
| Original native DAG | 33,898–34,236 | 31.15 s | 36.10 s | 0 |
| Original + paired rotors | 38,359–38,714 | 37.19 s | 54.72 s | 0 |
| Normalized native DAG | 11,582–11,612 | 8.09 s | 8.98 s | 0 |

Every numerical phase-I objective was zero. This is feasibility of an outer
linear relaxation, not a physical compatibility result. No unselected cell is
removed. The normalized interval graph also contracts more native coordinates:
91.8979% of the selected eight-cell volume remains, versus 99.5020% for the
original and paired formulations. These fractions are geometric volumes of the
selected controls, not probabilities or whole-prior recovery percentages.

The positive control is `../normalized/objective480/replayed.json`. Exact
bounded-dual objective certificates tighten cell480 to
`d_W >= 85.4943209094283`, `bm_ax >= -16.626267388073334`, and
`bm_ay >= 9.063602133429159`, with outward binary conversion. The exact rational
bounds and all eighteen original/corrected coordinates are saved in that file.
The two tested wedge ranges do not improve. Ten coordinate objectives take
17.77 seconds; their combined box retains 38.5828% of that original cell.
This LP control does not itself exclude the cell. The parent experiment's
separate normalized interval tree handles complete cell exclusion.

The proof chain is:

1. `snapshot_validation.py` canonically rebuilds the graph and verifies the
   original exact native cells against their outward requests.
2. It freshly executes the pinned archived IBEX binary and compares every
   helper interval, operator and mapping. `live_snapshot_validation.json` and
   `snapshot_controls.json` are the final baseline receipts. The earlier
   `snapshot_validation.json` is historical; it compared saved runs only.
   A control changing the same helper bound in both supplied snapshots is
   rejected by the fresh execution.
3. `linear_relaxation_primitives.py` rederives each exact outer row. Coefficient
   rounding is compensated on the exact helper box before numerical use.
4. `linear_dual.py` checks exact infeasibility margins;
   `linear_objective.py` checks exact objective lower bounds with residual
   stationarity correction. Floating solver status is never a proof.
5. `verify_linear_probe.py` replays the complete native scope, helper execution,
   primitive rows and objective witnesses for the positive control.

The arithmetic trust boundary for helper contraction remains the archived
directed-interval IBEX kernel. Row and dual arithmetic uses exact rationals.
The normalized phase-I reports are historical numerical diagnostics; an unused
objective module was subsequently hardened. The positive objective control uses
the final frozen module and its complete replay. There is no global recovery
claim from these controls.
