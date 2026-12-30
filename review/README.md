# Checking the paper

The newest edition is that of [December 30](../manuscript/edition_2026_12_30/README.md). Its page lists the changes, the status of each statement, the program and log behind every number, and the limits. The proofs are in its [supplement](../manuscript/edition_2026_12_30/supplement.pdf), and the [guide to the proofs](../docs/proofs.md) shows how to repeat the certificates. The [audit of December 29](../research/full24/audit_2026_12_29/README.md) explains why the model changed to prisms with two tilted faces.

The rest of this page is about the [December 25 edition](../manuscript/README.md#edition-of-december-25-2026), *Identifying three rotating Risley prisms from one screen*. Theorem and table numbers here are those of that edition. The [revision notes](Manuscript-review.md) explain what changed in it on December 25 and what its proofs cover.

## Independent review

Start at [CLAUDE.md](../CLAUDE.md), which lists the questions to try to falsify. In a terminal at the root of the repository, run

```sh
python -B tools/review.py --numerics
```

It checks the preserved sources, the files of the December 25 edition, the recorded Lean evidence and one solver receipt, and reruns five numerical checks on the saved data. It leaves the original blind timeout in the denominator. For a fresh Lean compilation use the [separate build instructions](../archive/full18/research/full18/finite_2026_12_24/README.md).

| Check | Start from the source | Compare against |
|---|---|---|
| Physics and the 18 parameters | [Table 2](../archive/full18/research/full18/alignment_2026_12_24/TableTwo.lean) · [Optical rigidity](../archive/full18/research/full18/rigidity_2026_12_24/FlowRigidity.lean) | [Independent ray trace](../manuscript/edition/checks/independent_snell.py) |
| 17 consecutive positions | [Theorem 1](../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean) | [Half-rate bound](../archive/full18/research/full18/rigidity_2026_12_24/WideClock.lean) · [Aliasing example](../manuscript/edition/checks/alias_retest.py) |
| Ten designable positions | [Theorem 2](../archive/full18/research/full18/finite_2026_12_24/VerifiedTiming.lean) | [Quantifiers and proof routes](../manuscript/edition/Verification.md) |
| Numerical claims | [Input tables](../manuscript/edition/data/) · [Scripts and logs](../manuscript/edition/checks/) | [Prior audit](../manuscript/edition/Audit.md) · [Changes through December 24](../manuscript/edition/checks/manuscript.diff) |
| Existence and reproduction | [Solver](../archive/full18/research/full18/solve_scan.py) · [Example receipt](../archive/full18/research/full18/realizability_2026_12_22/engine/example_receipt.json) | [Twelve decoded drawings](../archive/full18/research/full18/end_to_end_2026_12_23/README.md) |

## Editing

The [Word file](../manuscript/edition/Risley_Working.docx) and the [XeLaTeX source](../manuscript/edition/main.tex) of the December 25 edition are separate. Reconcile edits before [rebuilding](../manuscript/edition/BUILD.txt). The [editor workspace](Wedge.code-workspace) shows the working set with the historical trees hidden.

[Research timeline](../docs/timeline.md) · [Diary](../DIARY.md) · [What is not on GitHub](../LOCAL_ONLY.md)
