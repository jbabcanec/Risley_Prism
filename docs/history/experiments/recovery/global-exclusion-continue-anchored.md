> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/anchored/README.md)

# Exact anchored affine elimination

This continuation changes the actual independent-axis optical SMT equations.
It does not calibrate geometry, use a supplied local box, or modify the paper.
The original eighteen native unknowns and broad prior remain represented.
The coupled-vector full18 model is a separate research result.

The frozen input is `../../global_recovery_2026_11_01/discovery/record.json`,
SHA256 `da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5`.
Its binary64 observations, eta and tolerance denote their exact rational
values; the clock is exactly `k/20`. The candidate was obtained from observations
alone. Candidate coordinates define only the exterior to exclude.

## Exact source elimination

Each original prism position equation has the form

```
L_j p_j = M_j p_(j-1) + O_j,
L_j = Z_j D_j != 0,  M_j = r_j E_j B_j > 0.
```

Composing three stages gives `L z = M source + Q`, including the initial
`6*beam` drift. An actual anchor output `z_a` remains unknown inside its
observation band. It determines `source = (L_a z_a - Q_a)/M_a` with a strictly
positive denominator. The original source prior and source accuracy predicates
are therefore multiplied by `M_a` without changing their direction.
Every other output obeys

```
M_a L_k z_k = M_k (L_a z_a - Q_a) + M_a Q_k.
```

Both source symbols and every internal local position are removed. Original
positive-root, forward and nonzero-intersection guards are retained. Either
sign of `D_j` is allowed; no rank exception is needed for this elimination.

## Optional distance/gap elimination

The composed offset is exactly `Q = C + G*gap + W*d_W`. Two nonanchor output
rows give a two-by-two linear system for distance and gap. The nonsingular
branch uses its adjugate and clears native priors/strict accuracy predicates
with the determinant squared. It retains fourteen explicit original physical
variables and reconstructs the other four from four bounded observed outputs.

The singular branch retains distance and gap and explicitly asserts determinant
zero. `build_geometry_split_exterior_queries` returns **both** queries; only
UNSAT for both excludes the requested original-prior exterior. A single branch
UNSAT is never reported as a complete exterior exclusion.

## APIs and evidence

Implementation: `risley_lattice/anchored_exterior.py`.

- `build_anchored_exterior_query`: source-only by default; supports a selected
  coordinate side or the union of all 36 active sides.
- `build_geometry_split_exterior_queries`: returns nonsingular and singular
  queries for the same observations, anchors and exterior predicate.
- `exclude_anchored_exterior`: bounded exact backend call; never claims
  candidate existence or global recovery.

The inherited rational angular prior caps round outward, and accuracy-window
thresholds round inward. Consequently UNSAT is sufficient for original-prior
exclusion; SAT can be only a relaxation witness. All files retain input and
source hashes. Exact Z3 UNSAT would be trusted solver evidence, not an
independently checked proof.

Controls passed 240 exact generated transfer compositions, 40 source
reconstructions, 20 compiled nonsingular reconstructions with both determinant
signs, and one explicitly preserved zero-determinant case. The latter checked
458 generated assertions. At the observation-only candidate, floating parity
against the ideal-clock forward midpoint was `1.13e-13`; reconstructed distance
and gap differed by `9.67e-13` and `2.49e-13`. These floating comparisons are
diagnostics, not accuracy certificates.

Six bounded optical executions returned UNKNOWN: three source-only lifted
queries, one source-only inline query, and the two geometry branches. Each used
5 seconds, six times `[0,1,2,50,100,199]`, all strict physical guards, and
replayed observation-derived cuts. No complete coordinate side, coordinate
envelope contraction, or global 0.001 recovery was proved.

These six samples supply twelve scalar observations. They are sufficient for
sound subset exclusion if UNSAT is obtained, but generally too few to isolate
eighteen unknowns. A practical positive global test should use at least twelve
well-spaced samples, plus full-record candidate compatibility. The exact
elimination can compile those larger records without changing its proof scope.
