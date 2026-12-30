# December 2026 study index

Choose the observation model first. The three questions below lead to different conclusions.

| Question | What the result establishes | Where to start |
|---|---|---|
| Can exact positions identify the original instrument? | Seventeen uniform exposures generically determine all 18 parameters under Table 2. Ten is the minimum with designable times. At a fixed positive rate cap only finitely many tenth times in each bounded interval can fail after any nine distinct times. | [Current Lean results](finite_2026_12_24/README.md) · [Written argument](passive_uniqueness_2026_12_13/README.md) |
| Can some scanner fit these observations? | Accept a replayable witness or an exclusion. A budget-limited search can also leave the question open. | [Feasibility engine](realizability_2026_12_22/engine/README.md) |
| How few active wedges can reproduce the drawing? | On the twelve decoded panels, two suffice at 4.5%. The exclusion of zero or one extends through 5% in the stated comparison class. | [Proof assumptions and verification](end_to_end_2026_12_23/README.md) |

The [October report](REPORT.md) describes the coupled vector-Snell inverse for
all 18 parameters in principle. Efficient full-prior recovery remains open.
The older independent-axis batteries have different forward equations.

## Prisms with two tilted faces

The studies above keep the first face of every prism square to the axis, which leaves 18 unknowns. These allow any two faces, which makes 24.

| December | Study | Purpose |
|---|---|---|
| 29 | [General wedges](audit_2026_12_29/general_wedge_proof.md) | Written proof that 23 consecutive exposures determine almost every setup, with certificates and checks |
| 29 | [Blind search](recover24_2026_12_29/README.md) | Search for all 24 unknowns, run once on 200 random scans |
| 30 | [Direct solver](direct24_2026_12_30/README.md) | Which combinations of the 24 numbers a scan shows, and a solver built on them |
| 30 | [Solver package](solver24_2026_12_30/README.md) | The direct solver with examples, ranges, an exact check and tests |
| 30 | [Pure numbers](units_2026_12_30/README.md) | Results and certificates in prism thicknesses and exposures |
| 30 | [Identification without exposure times](unknown_times_2026_12_30/README.md) | Written proof that 23 spots at unknown times and in unknown order determine almost every setup, up to an affine change of time |

The [variable-geometry study](geometry_2026_12_25/README.md) of December 25 fits unknown thicknesses with square first faces.

## Evidence inventory

Counts describe the December 24 working copy before cleanup. Each row links
to its study report. The local column counts files listed separately in
[LOCAL_OUTPUTS.tsv](LOCAL_OUTPUTS.tsv). The solver entry point is one additional
file outside these folders.

| December | Study | Files | Local | Purpose |
|---|---|---:|---:|---|
| 13 | [Passive uniqueness](passive_uniqueness_2026_12_13/README.md) | 66 | 0 | Generic identification from exact timed positions |
| 13 | [Clock invariance](clock_invariance_2026_12_13/README.md) | 6 | 0 | What survives when timing or order is lost |
| 13 | [Positive majorant](positive_majorant_2026_12_13/README.md) | 2 | 0 | Spectral bounds and cancellation |
| 22 | [Realizability](realizability_2026_12_22/README.md) | 83 | 0 | Feasibility with timed, grid or free exposures |
| 22 | [Geometric](geometric_2026_12_22/README.md) | 30 | 0 | Continuous traces without timestamps |
| 22 | [Geometric inverse](geometric_inverse_2026_12_22/README.md) | 53 | 1 | Geometric inversion and panel data |
| 22 | [Blind shape](blind_shape_2026_12_22/README.md) | 137 | 0 | Reconstruction from a drawing |
| 22 | [Realistic shape](realistic_shape_2026_12_22/README.md) | 279 | 0 | Archived figures and stress tests |
| 22 | [Window inverse](window_inverse_2026_12_22/README.md) | 46 | 1 | Unordered points over a finite window |
| 22 | [Direct inverse](direct_inverse_2026_12_22/README.md) | 156 | 6 | Image input, physical witnesses and exclusions |
| 23 | [Robust replication](robust_replication_2026_12_23/README.md) | 51 | 1 | Wedge-count bounds and robust reproduction |
| 23 | [Count frontier](count_frontier_2026_12_23/README.md) | 57 | 1 | Bounds for twelve masks and contact cases |
| 23 | [Next](next_2026_12_23/README.md) | 82 | 1 | Physical exclusions and numerical replay |
| 23 | [End to end](end_to_end_2026_12_23/README.md) | 96 | 1 | Lean replay on decoded panels and synthetic examples |

Together with [solve_scan.py](solve_scan.py) the inventory contains 1,145
files. The 1,133 research paths include all 131 Lean files, the CLI and its
supporting code. The 12 local outputs account for 42,052,025 of 65,201,718 bytes.
Keep the full paths of the two different WedgeProofs.zip archives.

The [first December 24 verification](global_verification_2026_12_24/README.md)
added 32 Lean modules after this inventory. The [rigidity and sampling study](rigidity_2026_12_24/README.md)
added 68, the [ordered comparison and fold](alignment_2026_12_24/README.md)
added 180, and the [finite-exception proof](finite_2026_12_24/README.md)
added 35. Including the 51 earlier inputs, the timed proofs comprise
366 inputs and 1,243 dependency reports. The command below checks the
recorded hashes and logs for all five groups and regenerates the fold
certificate. The latest proof guide includes the fresh build command.

```sh
python -B research/full18/finite_2026_12_24/verify_finite.py
```

## Reproduce the checks

Run these commands from the repository root. The audit and first two checks
leave the research data unchanged. The solver needs the dependencies in the
[engine guide](realizability_2026_12_22/engine/README.md).

```sh
python -B tools/audit_repository.py
python -B -S tools/prepare_scan_bundle.py --check
python -B research/full18/solve_scan.py --help
```

For the review archive chain, use a fresh checkout with Python 3.11, NumPy
and SciPy. The first command verifies 178 source hashes and creates only
the research payload needed by the next step. It refuses to overwrite an
existing archive. The five unused entries of the original transfer package
are absent, so that intermediate ZIP has a different digest. Run subsequent
packagers only in the fresh checkout because they write their named outputs.

```sh
python -B -S tools/prepare_scan_bundle.py
python -B research/full18/robust_replication_2026_12_23/bundle.py
python -B research/full18/count_frontier_2026_12_23/bundle.py --build
python -B research/full18/next_2026_12_23/bundle.py --build-only
python -B research/full18/end_to_end_2026_12_23/package.py --build-only
python -B research/full18/end_to_end_2026_12_23/package.py --check-only
```

The four downstream outputs are WedgeVerification.zip, WedgeCount.zip,
WedgeReplay.zip and the December 23 WedgeProofs.zip. Compare them to the
[recorded hashes](LOCAL_OUTPUTS.tsv). The last command checks the extracted
files and replays Python tests. Rebuilding Lean requires the separate
[Lean instructions](end_to_end_2026_12_23/README.md). The twelve numerical
decisions rely on the compiler. The corresponding proofs start at the decoded
panel data and do not certify the image extraction process.

### Local graphics

The four large graphics can be regenerated with the modules below, in a
separate checkout with the plotting dependencies installed. Some modules
also write result files. Keep the archived working copy unchanged.

| Output | Module for `python -B -m` |
|---|---|
| Camera.html | `research.full18.direct_inverse_2026_12_22.camera_view` |
| Example.png | `research.full18.direct_inverse_2026_12_22.figure` |
| Thorlabs.html | `research.full18.geometric_inverse_2026_12_22.field_view` |
| Camera_Audit.png | `research.full18.window_inverse_2026_12_22.gallery` |
