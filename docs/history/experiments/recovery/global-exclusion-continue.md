> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/README.md)

# Continued full-prior exclusion attempt — November 1, 2026

**The requested globally certified .001 recovery remains UNRESOLVED.**
This continuation adds exact reductions, new observation-derived exclusions,
and an executed interval backend. None excludes the complete distant solution
set. The paper was not edited.

The target is the existing working **independent-axis** model, with all eighteen
native parameters unknown over the original broad priors. The separate coupled
vector-Snell theoretical inverse is not used to justify these experiments.
The observation clock is exactly `k/20`; the requested tolerance is exactly
`1/1000` in every native coordinate. The stored measurement allowance is the
binary64 value `1e-8`.

The unchanged observation-only record is
`../global_recovery_2026_11_01/discovery/record.json`, SHA256
`da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5`.
The saved blind candidate is already interval-verified compatible with all 200
observations. Its generating parameters are not supplied to these queries.
The candidate defines the accuracy window, never a narrowed competitor prior.

## Implemented reductions and exclusions

`risley_lattice/anchored_exterior.py` eliminates the two source coordinates
using an observed anchor and a strictly positive optical transfer product.
Its further geometry reduction eliminates distance and gap on the nonzero
determinant branch and explicitly retains the zero-determinant branch. Both
branches must be excluded before claiming exclusion of their union. Exact
algebra controls and physical parity checks pass; all six bounded Z3 executions
remain UNKNOWN. See [anchored/README.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/anchored/README.md).

The new endpoint difference theorem in `rotor/` connects observed temporal
change to the three rotor lag chords. It excludes whole simultaneous
speed-resonance regions while leaving all other fifteen parameters free.
All 199 lag cuts and an improved correlated cut replay exactly against the
actual record; eleven record/source/index/region tampering controls pass.
No physical path between the two sampled times is assumed.

For example, samples 65 and 66 exclude the entire box approximately
`|N1| <= 2.26514e-7`, `|N2| <= 9.12184e-7`, `|N3| <= 1.22149e-5` Hz,
for every allowed choice of the other fifteen parameters. The exact rational
endpoints are in `rotor/correlated_pair.json`, and its contradiction gap is
greater than 4.2532 in the recorded output units. This is a genuine region
exclusion but its volume is far too small to localize the scanner globally.
`rotor/record_replay.json` binds the proofs to the frozen observations and all
transitive mathematical sources.

The prior rotor rectangles also contain a nonzero radius-1/50 circle at every
sample for every prism. Thus their marginal constraints admit every speed,
even after the collective small-wedge cut. More sweeps of those same marginal
rotor constraints cannot resolve the remaining joint optical correlations.

## Executed interval backend

Official dReal 4.21.06.2 and its dependencies were unpacked locally into
`runtime/` and run in the existing Ubuntu WSL. No system package installation
was performed. The release SHA256 was checked against the official installation
script; package/library hashes and versions are saved. `setup_dreal.py` and
`setup_dreal_dependencies.py` reproduce this isolated setup using pinned versions.

`dreal/native_smt.py` compiles the native trigonometric optics, original priors,
strict physical guards and exterior window. Pi is rigorously enclosed; exact
finite decimal serialization avoids rounded rational constants. The compiler
accounts explicitly for dReal's different function-definition semantics.
V4 bounds all intermediate nodes using exact outward interval arithmetic and
existing original-prior/output-margin theorems. Independent review found no
loss of an admissible physical branch. See [dreal/README.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/dreal/README.md).

All 400 emitted predictions at the saved candidate lie inside the existing
ideal-clock interval evaluations; maximum midpoint difference is `8.53e-14`.
Five elementary backend controls pass. One-sample optical compatibility controls
return delta-SAT in approximately 3–4 seconds. Six-sample candidate controls
still time out at 30–45 seconds. Parsing alone takes less than a second, so
the limitation is subsequent symbolic/interval processing.

Two actual full-prior queries use twelve observations spread over the whole
scan horizon and the union of all 36 exterior sides. The direct-expression
version times out at 60 seconds. The strengthened bounded-intermediate version,
with interval worklist and polytope propagation, times out at 90 seconds and
2 GiB. The full 200-sample direct-expression query is compiled, but was not
executed after these controls exposed the scaling problem.

Only UNSAT could exclude the corresponding original competitor domain.
Delta-SAT is a weakened numerical satisfiability result, not a physical witness;
timeout is UNRESOLVED. Even UNSAT would rely on the pinned dReal/IBEX arithmetic,
not an independently replayed formal proof. No actual global query returned
UNSAT.

## Adversarial checks and remaining obligation

Nineteen predeclared alternatives covered physical prism permutations, signed
rotation conjugations and wedge sign reversals. All eighteen parameters stayed
free during fitting. Thirteen endpoints were proved incompatible with the
actual record; six returned to the reference solution. No distant compatible
witness was found. This search does not prove uniqueness. See
[adversarial/README.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/adversarial/README.md).

The remaining obligation is complete exclusion of the original-prior compatible
set outside the exact .001 window. The new reductions preserve that obligation;
the small proved speed exclusions and failed backend runs do not discharge it.
The current evidence points to insufficient joint optical/data contraction,
rather than numerical fitting accuracy or rational expression growth alone.

`local_feasibility.json` also records a second-order ideal-clock check with
conditional native error bounds at most `3.586e-6`. It explicitly assumes
membership in its displayed small local box; it does not certify the whole
.001 neighborhood, every point on a branch, or the original broad prior.
The process-local clock adapter leaves the frozen production sources unchanged.
The subsequent grown-box check (`local_feasibility_grown.json`) still has
radii below .001 in ten coordinates, including all three speeds; its smallest
native radius is approximately `2.72e-7`. Thus even that larger certified box
does not establish coverage of the entire native .001 neighborhood.

`SUMMARY.json` records statuses; `MANIFEST.json` hashes the experiment evidence
and the new production reduction module. `summarize.py` verifies the frozen
observation and numerical-solver source hashes and the executed query files.
The original paper files and imported coupled-model scientific sources remain
untouched by this continuation.
