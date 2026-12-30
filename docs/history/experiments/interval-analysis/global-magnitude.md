> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/global_magnitude/README.md)

# Actual-record directed-magnitude exclusions

These experiments concern the independent-axis model, the frozen 200-sample
record in `experiments/global_recovery_2026_11_01/discovery/record.json`, ideal
times `k/20`, the original eighteen-parameter prior, and the recorded allowance
`eta`. They do not establish global recovery to `1/1000`.

The certified necessary inequality bounds a signed measured output difference
by the sum of the positive projected-face differences, multiplied by proved
partial-derivative caps. Every numerical scan is initially a proposal. The
separate checkers recompute every integer witness and the complete predecessor
partition before issuing a partial-exclusion receipt.

| Artifact | Scope and independently checked result |
|---|---|
| `scan60.independent.json` | All 22,750 qualified observation pairs. Of the original order-grid's 16,813,896 remaining cells, 15,880,443 are excluded and 933,453 retained. |
| `phase_full.independent.json` | Eight closed phase halves per predecessor cell. Of 7,467,624 labels, 5,390,251 are excluded and 2,077,373 retained across 529,293 native frequency/wedge cells. |
| `phase30.independent.json` | Earlier preserved bounded prefix; superseded in strength by the complete phase pass. |
| `resume_controls/controls.json` | New continuation-scanner controls: full zero-row byte identity, independent scalar integer parity on 128 cells and 24 rows, and seven rejected invalid inputs. No optical exclusion is promoted by these controls. |

The combined order, magnitude and phase cover excludes approximately
99.99053674836% of the original rectangular prior volume. This is a geometric
cover measurement, not a probability or a recovery certificate. All surviving
labels remain unresolved; the other hardware parameters retain their original
prior scope in these integer cuts.

## Immutable representations

The original cube has 1,400 categories per physical prism: 700 closed 0.01 Hz
bins and two closed wedge-sign orthants. A packed key is
`(i*1400+j)*1400+k`, stored as unsigned 32-bit. Physical prism order is
preserved; no permutation mirroring is used.

`scan60.remaining.bin` contains sorted `<u4` keys. Its removed records are
unsigned 32-bit pairs **(key, witness_row)**.

The phase scan uses phase label bits for `(ay1, ay2, ay3)`, with bit zero
meaning `[-18,0]` and bit one meaning `[0,18]`. Its removed records are
unsigned 32-bit triples **(key, phase_label, witness_row)**. Its survivors
are unsigned 32-bit pairs **(key, retained_8_bit_mask)**. Combined phase
identities require unsigned 64-bit arithmetic. Closed boundary overlaps retain
all possibilities and have zero volume.

All trigonometric and observation-row tests use exact signed integer arithmetic
with `Q=2^30`, a rigorously enclosed 4,000-point sine table, inclusive extrema,
and directed floor/ceiling divisions. The original tables, cube, optical proofs
and scan outputs are unchanged. Source and executable snapshots are archived by
SHA256 in `../binaries/`.

## Proposal and diagnostic separation

`hypo_1024_512_512.json` and `hypo_512_512_512.json` use hypothetical smaller
optical caps. Their remaining native-cell counts are 108,984 and 51,828,
respectively. They make no actual exclusions and are never inputs to a proved
cover. They were used to decide whether stronger optical bounds would be useful.

`../directed_magnitude_phase_resume.cpp` accepts an existing retained phase
mask per native key. Its runner reads the integer caps from the supplied
optical certificate, binds the predecessor proof receipt and every direct input,
and marks the output as a proposal. A separate checker must validate the new
optical proof, all transitive source bindings, every removed witness and the
complete surviving-label complement before promotion.

The separate `../normalized/noncollision_sweep/` experiment tested all 1,160
phase boxes away from the specified zero/collision tubes. A complete HC4 sweep
took 24.14 seconds and excluded no whole cell. It contracted beam-Y in 652
cells, beam-X in 23 and screen distance in 17; no speed or phase interval
contracted. These results are diagnostic and have not been added to the proved
integer cover.
