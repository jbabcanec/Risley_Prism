# One scanner on an assigned clock

[Regular_Clocks.pdf](Regular_Clocks.pdf) · [Mathematical source](Regular_Clocks.tex) · [Engine reference](../engine/README.md) · [Paired measurements](paired_results.json)

The default December search uses the coupled three-prism model with all eighteen parameters unknown. It applies to supplied rational times and ordered integer ticks. With an ordered grid, the unknown common step is normalized once for the entire record. The October prior, shuffled observations and free exposure times have separate search paths.

The goal is one scanner satisfying the original closed coordinate bands and strict physical signs at every exposure. The solver can prove existence without identifying the original hardware. Input tolerances are in millimetres per coordinate. No additional tolerance is used unless explicitly specified.

## Reproduce the zero-tolerance decision

Use Python 3.10 or later from the Wedge root. For numerical discovery, install NumPy and SciPy. The verification commands below use only the standard library and the code in this repository.

~~~powershell
$d = "research/full18/realizability_2026_12_22/regular"
$solver = "research/full18/solve_scan.py"
python -B $solver "$d/nine_exact.json"
python -B -S $solver "$d/nine_exact.json" --verify "$d/nine_exact_receipt.json"
python -B -S $solver "$d/step.json" --verify "$d/step_receipt.json"
~~~

With a separate input file, use `python -B research/full18/solve_scan.py input.json -o decision.json`. The output path must be new. Use the same input and `--verify decision.json` to check the receipt. `--classic` uses the earlier bounded search. The default five-second and 2,048-box limits are cooperative. A budget stop yields UNKNOWN.

**For an exact decision with no resource cap**, add `--uncapped` to the default assigned-clock solver with no extra margin. After finite attempts it enters polynomial proof enumeration if necessary. There is no practical runtime or memory bound on this final search. An explicit positive margin requests a different, two-tolerance procedure. The bounded path can already give exact YES or NO proofs.

## Examples with receipts

| Input | Proof | Result |
|---|---|---|
| [nine_exact.json](nine_exact.json) | [nine_exact_receipt.json](nine_exact_receipt.json) | YES at zero tolerance on nine 20 Hz positions. A box and equations identify an exact solution. The decimal center is only an approximation. |
| [noisy.json](noisy.json) | [noisy_receipt.json](noisy_receipt.json) | YES for 200 synthetic noisy positions at 10 µm. Each coordinate is checked separately. |
| [step.json](step.json) | [step_receipt.json](step_receipt.json) | NO for two readings a twentieth of a second apart. Even the closest points of their error boxes require too much motion. |
| [limacon_1_2.json](limacon_1_2.json) | [limacon_1_2_receipt.json](limacon_1_2_receipt.json) | YES at 100 µm for 128 archived measured positions with assumed timing and the broad December prior. |

## What is checked

1. [Variable projection](../engine/projected.md) refits the two offsets, common gap and screen distance at each change of the fourteen directional variables. A linear program can reduce the largest coordinate errors. Numerical search supplies proposals only.
2. [Directed arithmetic](../engine/proof.py) replays rational candidates against the original rays. The [contact proof](../engine/contact.md) can certify a real root of up to eighteen narrow or collapsed constraints. Every other constraint must hold across the box.
3. [Linear exclusion](../engine/fiber_cover.md) bounds the common four-variable geometry over directional boxes. A NO proof excludes the full prior. A feasible linear relaxation has no positive force.
4. [Algebraic decision](../engine/algebraic.md) handles centered rotation directly when possible. The complete fallback compiles rational polynomial constraints and interleaves algebraic-witness and contradiction searches. It preserves the strict travel signs. This differs from the theoretical polynomial bound in the numerical tick range for fixed-dimensional elimination in [Clock_Complexity.pdf](../complexity/Clock_Complexity.pdf).

## Comparison and limits

The [comparison script](compare.py) runs both engines on identical inputs, in alternating order, with a one-second search budget and no extra tolerance. Timings start at the parsed problem and end after a JSON round trip and verification. Only a replayable YES or NO counts. The first eight records use three repetitions. The remaining records use one each. There was one warmup of each solver on the clean input. The code pins numerical threads to one. Wall-clock cutoffs and timings can vary with machine load.

| Subset | Previous decisions | 14 + 4 decisions |
|---|---:|---:|
| Controlled synthetic records, including contact and rejection | 4 / 10 | 10 / 10 |
| Synthetic records with varied settings, including equal and close speeds | 8 / 12 | 12 / 12 |
| Four measured records at two tolerances | 2 / 8 | 2 / 8 |
| **All trials** | **14 / 30** | **24 / 30** |

Median verified run time on the perturbed 200-reading case fell from 163.00 ms to 62.31 ms. The dense 1,001-reading example took 260.81 ms and 262.43 ms respectively. On the trifolium at 100 µm the new path took longer in the single measured run. The short-record initializer and collision initializer were developed using some of these examples. These are regression tests with no population or independent holdout claim.

The [measured data protocol](../../guarantee_2026_11_30/real_scans/README.md) supplies the first copy of each trace and drops 16 startup rows. The assumed 0.4 s spacing is unrecorded. The positive-ratio rose has known missing samples. The broader December hardware class is used here. Neither success at 100 µm nor an inconclusive search at 10 µm establishes a hardware specification or an optimal tolerance. All six unresolved inputs also returned UNKNOWN on a [five-second retry](extended_results.json).

[paired_results.json](paired_results.json) is the final run, including code digests. [comparison.json](comparison.json) is the earlier development run before the extra starts for close speeds. The saved example receipts were issued during development and were replayed with the final checker. To repeat the experiment, run the following commands with a new output filename.

~~~powershell
python -B -m research.full18.realizability_2026_12_22.regular.compare --results rerun.json
python -B -m research.full18.realizability_2026_12_22.regular.extended
python -B -m unittest discover -s research/full18/realizability_2026_12_22 -q
~~~

The extended check selects the unresolved inputs from the saved final comparison and requires exact agreement with the input identifiers.
