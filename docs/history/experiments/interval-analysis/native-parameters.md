> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/README.md)

# Direct native-parameter interval engine

This isolated experiment runs the independent-axis optical model directly in
IBEX 2.7.4, using eighteen native decision variables and the full original
prior. It has not proved global recovery. A surviving box is unresolved, not
a compatible physical witness. A timeout is not an impossibility result.

`export_graph.py` reads only the frozen observation record and its saved blind
candidate. The candidate defines the requested native accuracy target; it does
not narrow the search prior. The exact tolerance is 1/1000, with target endpoints
rounded inward. The record, candidate, graph, compiler sources, dependency
manifest and executable hashes are saved with results.

The native optical DAG comes from the previously checked dReal compiler. Pi,
degrees and other constants become outward binary64 intervals. This drops some
constant dependence and is a necessary outer relaxation. Each DAG node retains
its previously proved original-prior or observation-derived interval bound.
All observation times are the ideal rational k/20 clock. Selecting twelve
samples is a relaxation of the full observation problem, so an exclusion on
those samples also excludes compatibility with the full record.

## Direct engine

`direct.cpp` uses shared expression DAGs in bounded-size vector Functions. All
functions act on the same eighteen native coordinates. The chunks avoid the
quadratic allocation of one enormous vector Function; no extra optical decision
variables are introduced. Every round applies all chunk HC4 contractors.

The full 200-sample candidate control passes after 5.10 seconds of setup and
0.069 seconds of evaluation plus three HC4 rounds. The optional joint-axis
constraints also retain the candidate on all 200 samples, with a maximum
output interval radius of 5.90e-12. These are implementation/performance
controls; the independent ideal-clock point certificate is the feasibility
evidence.

Cover mode retains a closed partition of the original prior. A cell is closed
only if its contracted box is empty or is wholly inside the inward accuracy
target. Every other cell is split into overlapping closed children or remains
in the complete frontier. Root's separate `../cover/verify_cover.py` checks
partition structure, exact target direction and source/data binding. Its
structural check alone does not verify contractor arithmetic.

`replay_resume_controls.json` checks all 256 contraction events bit-for-bit.
Continuing the 31-cell frontier for another 256 events reproduces exactly the
same complete event log and frontier as an uninterrupted 512-event run. The
working direct executable is archived with its source at SHA256
`1291ee68dc25f657904d93939fc61a70eded73f1da80202d40df9b37e2efa28b`.

## Stronger contractors

`strong.cpp` adds 3BCid shaving, ACID adaptive shaving and a RELAX
X-Taylor/Hansen polytope contractor. They retain the same eighteen unknowns.
The polytope system uses both outward inequalities for each selected observation
coordinate. The upstream implementation audit in `upstream_audit/` checks that
only interval-validated LP bounds and infeasibility certificates contract the
box; raw floating LP status is insufficient. This still trusts the pinned IBEX
implementation and interval library.

On the same 31 retained boxes, plain HC4 excludes none. One 3BCid pass excludes
ten and changes twenty boxes, removing an additional 0.0002582600 of the
original-prior volume in 0.775 seconds. ACID gives nearly the same contraction
in 0.650 seconds. Polytope contraction adds only 2.28e-9 of original-prior volume;
combining it with 3BCid adds no further improvement in this control.
`strong_method_comparison.json` preserves the historical pending-LP-audit flag;
the subsequent pinned-source audit is separate evidence.

ACID has adaptive history. For replayable covering work, use
`3bcid_stateless`, which creates a fresh 3BCid contractor for each complete
contract call. The ordinary direct HC4 engine is already stateless. Neither
shaving nor linearization resolves the remaining broad regions in this pilot.

## Optional exact constraints

`--joint-cuts` exact-replays the source-bound 4096-cell original-prior
orientation theorem, then constrains the first outgoing squared norm and
second normalized exit-root squared sum. It retains the candidate but changes
no boxes in the initial 256-cell comparison.

`--normal-gap` binds the native normalization explicitly: the graph's
intersection D is scaled by norm=sqrt(1+a²), while its exit E is normalized.
Therefore w=D/norm-E satisfies w²+2Ew=ng²-1 and w>=ng-1. The graph checks the
numerator/denominator linkage and original glass caps. The incorrect inequality
B-t>=ng-1 is never used. This identity also retains the candidate, but adds no
contraction to the tested 31-cell 3BCid control.

## Running and resuming

Run `build_run.py` with WSL Python; its subprocesses have a two-GiB address-space
limit and explicit wall limits. `--source strong.cpp --strategy 3bcid_stateless`
selects the stronger engine. Every compiled binary is preserved by SHA256 under
`binaries/`; `--binary` selects an existing snapshot without rebuilding it.

A resume file starts with `RISLEY_IBEX_FRONTIER_V1 next_id count`, followed by
one line per pending cell: `id` and eighteen lower/upper hexadecimal endpoint
pairs. Preserve queue order for exact uninterrupted-run reproduction. Its
coverage must first be verified from the preceding cover log.

A replay file starts with `RISLEY_IBEX_REPLAY_V1 count`, followed by `id rounds`
and eighteen hexadecimal endpoint pairs. Mode `replay` reapplies those rounds
and emits the resulting boxes. Use a matching archived binary, graph and
strategy. All present runners keep `global_recovery_proved=false`.

## Replayed search over large regions

`../cover/spectral_seed.json` supplies an exactly replayed partition with 55
retained full18 cells. Stateless 3BCid contracts sixteen of those cells in the
beam-y angle. The first observation alone reproduces the twelve-sample and
200-sample contractions bit-for-bit in 0.153 seconds. With ten shaving slices,
the combined retained original-prior volume fraction is 0.992482539683.
With 100 slices, the first-observation pass takes 0.984 seconds and retains
0.991756822551. These fractions are geometry diagnostics, not probabilities.

The `firstpoint_then_hc4` strategy derives a first-output-pair sub-DAG from the
same input graph, applies fresh stateless 3BCid to it, then runs temporal HC4.
No second graph or unlogged preprocessing step is used. `--queue-order volume`
visits larger normalized-prior-volume boxes first; its floating priority affects
scheduling only. Every contraction and closed split remains logged.

`volume_60s_verified.json` independently checks all 11,268 events from the
first 60-second best-first pilot, including arithmetic reexecution under the
archived binary. Its complete 11,323-cell frontier retains exactly the rational
volume fraction recorded in that artifact, approximately 0.8116394725724302
of the original prior. No cell is yet certified inside the 0.001 accuracy
target, so this is still a partial cover. The binary for this pilot is
`7f3863fcf4c6444e92e7b9a826416df55ac90e587b05f35688049691f9090fa4`.

`--split-rule physics` weights beam and wedge widths when choosing a split.
The weights change scheduling only and never remove a cell or narrow a prior.
The original split rule and all old binaries remain available for replay.

`--critical-second` exact-replays the sharp second-prism exit margin on only
the certificate's qualified actual-record ports: all 200 X ports and 76 Y
ports. It adds unit exit and outgoing-vertical lower bounds of 1/6 and an
outgoing-horizontal cap of 493007/500000. It does not modify a third-prism exit
root. The source-bound graph retains the blind candidate; on the fixed 255-cell
control it returns exactly the same boxes as the previous margins.

## Monotone zero-time contraction

`--zero-time-cell` appends a source-bound `T0Y_V1` record to the graph. It carries
the actual Y observation at sample zero, its outward allowance band, the degree
conversion interval, and previously proved physical/gain caps. The original
eighteen prior rows remain unchanged. `ZeroTimeY` evaluates monotone ray corners
and signed affine interval products; a separately checked broader physical cube
covers the outward-rounded comparison corners. Endpoint index choices retain
the signs of the face and incoming ray. Missing comparison bounds do not exclude.

Strategies `zero_time` and `zero_time_beam` shave thirteen relevant coordinates
or only the beam-y angle, respectively. Their `_then_hc4` variants add the full
graph HC4 pass. Every call starts without adaptive history. `sweep` mode processes
each pending cell once, logs every contraction and retains every unresolved cell
without adding subdivisions. These modes use the archived binary
`960c2108d935395948adbcf29bcf4a1eeee9bdc3f5278db34abff11c75593bdc`.

`t0cell_controls.json` records all 255 resulting boxes equal to the exact dyadic
reference oracle, four rejected record-binding mutations, canonical graph byte
regeneration and an independent source audit. The beam-only calculation takes
0.0235 seconds on those cells. The full thirteen-coordinate version gives the
same boxes in 0.179 seconds. The candidate-retention control also passes.

`t0beam_sweep_verified.json` verifies the complete continuation from
`../cover/rotor_continue_beam.json`: 54,302 logged cells, 22,340 wholly excluded,
31,962 unresolved, zero subdivisions and zero accuracy-covered cells. Every
contraction was reexecuted under the identical archived binary. The remaining
original-prior volume fraction is exactly recorded in that artifact, approximately
0.34063915060861416. This is a 65.9361% geometric exclusion, not a probability and
not a global recovery result. The sweep took 23.44 seconds including per-event
logging; its arithmetic-only replay took 3.10 seconds. The interval implementation
and compiler remain trusted dependencies.

`--rotor-amplitude` adds all 295 certified full-record native rotor constraints,
even when fewer optical traces are selected. `--zero-time-rotor` adds the sharper
sample-zero Y coefficient bound. `--prefix-amplitude` strengthens the all-positive
bound using the maximum of four ordered signed prefix bounds. Native prism order
is preserved. All three are necessary conditions on the same eighteen variables;
none introduces fitted optical states. Their candidate controls and source audits
pass.

`survivor_probe_summary.json` compares six methods on a fixed selection of 512
survivors (256 largest-volume cells plus 256 spread through the remaining IDs).
Three additional beam rounds retain 99.2339% of that selected volume; thirteen-
coordinate shaving retains 99.2162%. The latter tightens wedge, phase, glass,
distance and source bounds in only three cells. Ordinary and signed-prefix HC4
produce identical results: four tiny cells excluded, no surviving bounds changed.
Full temporal 3BCid reaches its 30-second process cap. No completed method tightens
a speed coordinate. This comparison motivates stronger temporal localization;
repeating broad HC4 or beam-only sweeps is not evidence of global completion.

## Temporal sign signatures on the actual frontier

`temporal_signatures.py` groups the 31,962 verified survivors into 2,796 unique
ordered speed/phase/sign signatures. Geometry, glass, source and wedge-magnitude
differences share a necessary six-variable temporal query. Each query is bound to
a full-native sign-half envelope containing every associated cell; it never uses
a fitted coordinate to shrink that scope.

The bounded 64-signature QF_LRA probe takes 17.47 seconds: 59 necessary-condition
SAT results, three unresolved time limits and two replayed UNSAT results. Both
UNSAT signatures already have a constant-false interval sign clause, covering
eight cells with only about 4.34e-11 of original-prior volume. Thus this probe
shows no additional temporal-coherence exclusion beyond the cheap interval sign
oracle. SAT is not physical data compatibility: these models satisfy sign
necessities only. Among the 59 models none has a zero speed and only two have
an exact absolute-speed collision, so the weakness is not limited to those
degenerate branches. Every query and result is saved under `temporal_signatures/`;
the primary proof frontier remains unchanged by this diagnostic.

## Persistent interval-node backend

`dag.cpp` retains one interval for every expression node within a complete
contractor call. Forward and backward IBEX primitives update a deterministic
worklist containing producers and every consumer. N-ary sums/products become
binary chains; repeated-operand squares use `sqr`/`bwd_sqr`. Constants remain
shared outer intervals. Each call resets all helper intervals, and only the
eighteen native parameters can be branched. A fixed node-visit cap affects
strength only; reaching it does not exclude a cell.

Strategy `dag_hc4` uses `--slices` as the fixed visit multiplier per operation.
The source audit passed. The initial binary is
`daa4543a067518dace9d15812f0e5da180a37b96e698defd9bb3f6daac47e498`;
the statistics-only revision is
`7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f`.
Candidate setup takes 0.0177 seconds and the point control retains the candidate.
The fixed 255-cell control and subsequent 512-cell comparisons are preserved.

`--separate-prefix-templates` adds conditional four-prefix threshold tuples;
`--clip-native-prefix` replaces the upper-bound expressions recursively with
minima against the independently proved first/second direction caps 4/5 and
124/125. It never asserts those caps on an old loose upper-bound expression.
The implementations, record/source binding and min/max identities were
independently audited, and candidate controls pass.

On the same 512 survivors, base persistent HC4, template3, and clipped
templates3/6/11 all reproduce the old HC4 native boxes: four tiny exclusions
and no surviving native bound changes. The clipped run visits 42,851,113
interval operations, reaches fixed point in every cell (zero visit-cap hits),
and takes 5.55 seconds. Thus missing persistence or an early iteration limit
does not explain this fixed-control failure. No additional proof-frontier
reduction is claimed from these comparisons.

## Stronger stage thresholds and phase-band controls

`--stage-prefix` applies the new stage-gain certificate: 353 common-prefix
cuts and 1,600 terminal-pair cuts, with recursively clipped prefix bounds.
Terminal pairs use only active indices 2 and 3; the universally bounded
prefixes 0 and 1 are omitted. Independent adapter review found no loss of the
proved inequalities. Nevertheless `survivor_stage_prefix_summary.json` is
bit-identical to baseline HC4 on the fixed 512 cells: four tiny exclusions,
no surviving coordinate changes, 46,570,893 node visits, zero visit-cap hits,
5.818 seconds. No speed or phase tightening results.

`amplitude_phase.py` derives exact rational open rotor bands from native-cell
beam, wedge and glass upper bounds and the record amplitude necessities. The
64-signature probe gives 45 necessary-condition SAT results, 17 unresolved
queries and two exclusions already implied by the simpler sign oracle. No
additional temporal exclusion is claimed. `amplitude_phase_v2.py` preserves
the arithmetic while copying returned source-provenance mappings; direct-return
mutation and query-preservation controls pass. Frozen v1 evidence is retained.

## Conditional sample-order investigation

The files under `pair_order/` are explicitly gated by
`UNPROVED_FACE_MONOTONICITY`. They do not authorize removal of any cell from
the certified frontier. They assume that increasing all three projected faces
cannot decrease the scalar output, with the other native unknowns shared
between times. Under that assumption an observed increase larger than twice
the observation allowance forces at least one projected face to increase.
Exact sine/cosine difference identities reduce this condition to products of
two sine signs in rational affine speed/phase intervals.

`pair_order_grid.py` constructs whole-bin wrong-sign masks using exact int64
arithmetic, checks 4,096 mask entries against independent scalar Fraction
calculations, and preserves the full phase prior [-18,18]. `pair_cube.cpp`
unions the Cartesian cubes of wrong-sign categories using unsigned bitsets.
This logical condition is symmetric in the three categories; physical prism
order is never sorted or identified. The executable/source/build record are
archived under binary SHA
`94a725634a9887776805be514e6d87c63ae275ceed8dc66eeb78604a3317073c`.

At .05 Hz resolution, the complete grid covers all eight wedge-sign branches
and all ordered speed triples. X-only comparisons conditionally exclude
19,942,992 / 21,952,000 cells (90.85%); both coordinates conditionally exclude
21,397,714 / 21,952,000 (97.48%). Union times are 0.082 and 0.150 seconds after
approximately one second of mask preparation. The complete negative-wedge
branch matches the earlier Python implementation bit for bit.

Restricting Y comparisons to the 76 ports with a previously proved second-root
margin gives 2,850 eligible Y pairs. Together with all 19,900 X pairs they
conditionally exclude 21,376,024 / 21,952,000 cells (97.38%), nearly the full
both-axis result. The root-margin certificate is regenerated and replayed
before selecting those pairs. This does not itself establish monotonicity.

The finer .01 Hz X-only control runs for 30 seconds and processes 9,161 of the
19,900 possible rows. It conditionally excludes 2,684,546,464 / 2,744,000,000
grid/sign cells (97.83%); every unexcluded cell is retained, and unused rows
make the condition weaker. The blind candidate is retained as a post-hoc
control. The 345 MB bitset, exact input masks, source/binary hashes and results
are saved in `pair_order/cube_1_100_x/`. These are geometric grid fractions,
not probabilities, recovered speed intervals or a global recovery result.

The complete .01 Hz X-plus-qualified-Y calculation finishes all 22,750 rows
in 73.25 seconds. It conditionally excludes 2,727,186,104 of 2,744,000,000
grid/sign cells (99.38725%), retaining the blind candidate and the entire
complement. `pair_order/cube_1_100_qualified/survivor_diagnostic.json` scans
the 16,813,896 remaining cells with exact integer interval comparisons:
16,731,450 touch some signed pair collision within .01 Hz; 16,813,518 touch
one within .05 Hz. A zero-speed interval occurs in 335,904 cells. Only 12,222
survivors avoid both zero and a .01 Hz collision. Every marginal still covers
all 700 speed bins, and each mixed-wedge-sign branch retains every two-speed
projection. These counts diagnose unresolved families; they do not remove
them or establish individual speed bounds.

## First-face derivative proof acceleration

`first_face_ibex.cpp` evaluates the audited seven-coordinate outgoing-ray
chart using directed IBEX arithmetic. All nonbinary rational constants are
interval divisions of integers. The input encloses the exact 96-bit auxiliary
domain and face sine/cosine caps and is bound to the actual-record comparison
foundations. Only necessary optical equalities, margins and gain/direction
caps are intersected. The native inverse is not initialized in this chart.

The weighted complete cover in `first_face/weighted_60s.json` closes in 6.10
seconds: 329,541 tree nodes, 77,551 strictly positive leaves, 87,220 nonphysical
leaves, 164,770 closed splits, zero pending cells. The archived binary is
`4de5a4ff28b2a1ffbd270e5d106e8ca06f6bbd0455d911aad2163fabd0cc3023`.
Independent source review found no formula or rounding defect. The complete
structural audit checks every split and all input/source/record bindings.
`first_face/trusted_replay.json` reexecutes every one of the 164,771 terminal
leaves with identical classification and binary lower bound. A uniformly
selected control of 256 positive and 256 nonphysical leaves also agrees with
the independent exact dyadic Python kernel.

This covers only the first scalar face partial under the stated comparison
bounds. The independent exact Python replay has now passed all 164,771 leaves
at 96 bits, with the same classification counts, no precision fallback and
no exceptions. Its separate source-bound certificate is
`../spectral/first_face_exact_certificate.json`; runtime was 176.21 seconds.
`first_face_certificate.py` strictly requires that complete exact replay;
`record_order_gate.py` additionally requires all
three completed face proofs, zero pending cells, an order-box proof and exact
qualified observation ports. Missing or incomplete proofs return REFUSED.
The historical pair-grid files remain conditional until a separate complete
aggregate theorem and integer-grid replay are verified.
