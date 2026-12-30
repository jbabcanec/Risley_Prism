> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/temporal_lp3/README.md)

# Three native temporal-LP controls

The complete phase-quarter proof supplied three remaining ordered native cells:

| ID | Fine key | Quarter | Selection |
|---|---:|---:|---|
| 1 | 1996374615 | 32 | Remaining noncollision frequency region |
| 2 | 16844513800 | 31 | Distant speed-collision region |
| 3 | 1971505980 | 5 | Wrong physical ordering of the blind candidate's frequency component |

Every speed interval has width `1/200` Hz; every phase interval has width nine
degrees. Wedges retain their full sign orthants, and glass, geometry, beam and
source parameters retain the original prior. The separately proved global
beam-Y lower bound `-5/4` is explicitly composed with these full native boxes.
No true system parameters were read. The blind candidate was used only to rank
the wrong-order control; it supplied no initialization or hardware prior.

The new graph retains the original eighteen unknowns and adds exact temporal
rotor identities, constant projected amplitudes, shared affine geometry and
proved optical bounds. `selection.json` rederives the cells from the actual
surviving masks. Complete helper snapshots were generated and freshly replayed
with the pinned directed-interval executable. All primitive linear outer rows
and residual-corrected rational dual bounds are checked exactly.

All three numerical phase-I values and exact infeasibility margins were zero.
Thus none of the three whole cells was excluded. A feasible linear relaxation
does not establish a physically compatible system.

An additional six-objective control on cell 3 checked both sides of its first
wedge angle and both beam angles. Only beam Y improved: its lower bound rose
from `-1.25` to approximately `4.1270595967` degrees. The exact rational bound
and its outward binary endpoint passed a complete fresh replay in
`objective3/replayed.json`. Wedge and beam-X bounds did not improve.

The per-report `candidate_or_truth_used` flag describes LP construction and
search; the selection-ranking use of the blind candidate is recorded explicitly
above and in `summary.json`. These controls do not prove global recovery,
ambiguity, or impossibility. All unselected regions remain retained.

The implementation is isolated in `../snapshot_validation_temporal.py`,
`../linear_comparison_temporal.py`, `../verify_linear_probe_temporal.py`, and
`../temporal_lp_selection.py`; prior LP sources and proof artifacts are unchanged.
