> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/normalized_temporal/tree_quarter3/README.md)

# Wrong-order native quarter cell: partial nonlinear exclusion

This is the independent-axis model and the frozen 200-sample actual record,
with its original allowance and ideal `k/20` clock. It is not a coupled-vector
result, a whole-cell exclusion, or a global recovery certificate.

The selected surviving quarter label is fine key `1971505980`, phase `5`.
Its native speeds are `[-2.25,-2.245]`, `[-.23,-.225]`, `[.975,.98]` Hz;
its wedges have signs `- + -`, and its phase intervals are `[-9,0]`,
`[-9,0]`, `[-18,-9]` degrees. All original glass, geometry, beam and source
priors are present in `scope.json` and the final proof. The blind candidate
was used earlier only to rank this wrong physical permutation for testing.
It was not an initialization or a source of bounds. No generating truth was
read.

The search seed composes the independently proved global beam lower bound,
the complete interval helper snapshot, and the exact residual-corrected LP
bound `beam_y >= 4.127059596735582`. These are necessary cuts on the original
cell, not additional assumed priors. `prepare_temporal_tree.py` freshly
replays that chain before writing the seed.

The 55-second archived-DAG search visits 1,535 nodes: 23 empty leaves and
1,512 closed subdivisions, retaining all 1,490 pending branches. The retained
outer boxes occupy 12.09910136% of the LP seed volume, or 5.05087643% of the
original native cell volume. These are geometric enclosure ratios, not
probabilities. No remaining box is asserted compatible with the observations.

`certificate_v2.json` is the current strict proof receipt. Its verifier is
`cover/verify_temporal_quarter_tree_v2.py`, wrapping the preserved mandatory
live verifier. It checks the exact selected label and original native box,
replays the complete original/LP scope chain, reconstructs every closed
subdivision, and freshly executes all 1,535 contractor events with the pinned
binary. It separately reports zero target-covered leaves and the pending
frontier. The arithmetic trust boundary is the archived IBEX directed
interval kernel; LP bounds and cover reconstruction use exact rationals.
The earlier `certificate.json` is retained as the preceding receipt; v2 adds
explicit selection-label binding. Five isolated label-corruption controls
pass without mutating scientific evidence.

The main branching bottleneck is still broad optics. No phase coordinate was
split in this first run; subdivisions were on beam angles, wedges, glass
indices and screen distance. Only 18 contractor calls hit their node-visit
cap, so merely increasing that cap is not supported by this result.

The subsequent source-eliminated graph experiment is recorded in
`ibex/normalized_secant`. It adds 69 exact
sample comparisons after cancelling the common source and initial beam
offset. The matched 256-cell HC4 test found no extra empty cells, and all
three bounded coupled-LP tests had exact infeasibility margin zero. That
stronger algebra is valid but did not close the remaining nonlinear branches.

Two later bounded controls distinguish scheduling from added information.
The isolated phase-every-third-depth schedule leaves 18.3606% of the same
seed volume after 55 seconds, worse than the original 12.0991%; it is retained
as a diagnostic, with all 1,661 pending branches. The full 200-observation
temporal graph leaves the whole seed unchanged, but on the eight largest
already-branched cells it reduces retained volume to 46.19037%, while the
sparse graph leaves those same cells unchanged. This is a measured nonlinear
gain after optical narrowing, not a whole-cell exclusion. Full-record controls
and same-binary replay are in `normalized_temporal/full200_local8`.

No paper or frozen production solver/certifier file was changed.
