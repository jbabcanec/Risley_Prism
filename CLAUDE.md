# Wedge independent review

Read [AGENTS.md](AGENTS.md) for the model, research log and preservation rules. The current question is whether the manuscript's claims follow from the physics, formal statements and experimental records. Start from the statements themselves and use the prior audit as a cross-check.

## Find the edition

In the private Wedge checkout, open `review/README.md`, then `manuscript/edition/main.tex`. Compare its tables and figures with `Risley_Working.docx` and `Risley_Paper.pdf` in that folder. The [archive](archive/README.md) separates the frozen edition from historical projects. A checkout without the private files supports only the public part of this review.

## Reproduce before interpreting

Run from the root with Python 3.11 and Git. Use the applicable command. Each longer command includes the earlier checks.

```sh
python -B tools/review.py
python -B tools/review.py --local
python -B tools/review.py --local --numerics
```

The local checks compare both manuscript inventories and source archives. The five numerical checks use NumPy, SciPy and mpmath. The timed proof check validates saved evidence and regenerates the fold certificate. For a new compilation follow the [pinned Lean build](research/full18/finite_2026_12_24/README.md). Record which checks actually ran.

## Questions to try to falsify

1. **Optical model.** Trace phase signs, slot order, positive travel, transmission, screen projection and calibration from the written equations into [TableTwo](research/full18/alignment_2026_12_24/TableTwo.lean) and the [rigidity proof](research/full18/rigidity_2026_12_24/FlowRigidity.lean). Check flat wedges and index-one competitors.
2. **Uniform sampling.** Inspect `carrier` and `theorem_one` in [TheoremOne](research/full18/alignment_2026_12_24/TheoremOne.lean). Distinguish the Table 2 rate cap from the open half-rate range. Check both exceptional dimensions, the relative closedness assertion and the treatment of singular rivals.
3. **Designable times.** Read `Wedge.Publication.theorem_two` in [VerifiedTiming](research/full18/finite_2026_12_24/VerifiedTiming.lean). Track which quantities the finite exceptional set can depend on. Check the nine-time fold, the quantifier order for the tenth time and the difference between the written proof and Lean. Ten uniform ticks remain open.
4. **Numerical evidence.** Compare tables with actual replay outputs, units and tolerances. Count failures and rescalings separately. Distinguish a verified candidate from parameter recovery and from a repeated blind search.
5. **Drawing results.** Check the [comparison class and compiler assumptions](research/full18/end_to_end_2026_12_23/README.md). Twelve numerical decisions rely on the compiler. Pixel extraction and source hardware identification lie outside the decoded-mask proof.

For each finding give severity, exact path and line or declaration, the claim at risk, reproducible evidence and the smallest defensible correction. Separate confirmed errors, unresolved questions and checks that passed. Preserve the original evidence during review.
