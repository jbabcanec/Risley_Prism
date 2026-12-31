# Unique identification of three-element Risley prism scanners from a single timed scan

J. Babcanec (Benedict College), B. Campbell (Robert Morris University) and E. Latash (Georgia State University)

**Draft of December 30, 2026.** Not yet submitted and not peer reviewed.

**[Read the paper (PDF, 11 pages)](edition_2026_12_30/main.pdf)** · [Supplement with the proofs (PDF, 33 pages)](edition_2026_12_30/supplement.pdf) · [LaTeX source](edition_2026_12_30/main.tex) · [About this edition](edition_2026_12_30/README.md)

## Abstract

Scanners with rotating wedge prisms are calibrated by fitting a model to measured spot positions, usually without testing whether a different scanner would produce the same data. We study this question with exact refraction for two and three prisms whose two faces are tilted by unknown amounts in unknown directions, which gives 18 and 24 unknowns. We prove that for three prisms 13 exact positions at suitable known times determine almost every scanner, whatever its rates, tilts, indices, and distances, and that 12 do not. At consecutive exposures 23 positions suffice if every prism turns by less than half a turn per exposure. A third-order expansion shows which spectral lines of a scan contain which unknowns. With measurement errors the deviation of each prism remains accurate, but wedge and index are poorly separated unless the beam enters tilted and displaced. A search reproduced 193 of 200 simulated scans within the tolerance. One model with six fitted numbers describes four published two-prism scans with an RMS distance of 0.9% of the scan radius.

## How to cite

J. Babcanec, B. Campbell and E. Latash, *Unique identification of three-element Risley prism scanners from a single timed scan*, draft of December 30, 2026, https://github.com/jbabcanec/Risley_Prism.

© 2026 J. Babcanec, B. Campbell and E. Latash.

## Edition of December 29, 2026

*Unique identification of three-element Risley prism scanners from a single untimed scan* is the long version that the paper replaces. It also contains the theorems for prisms whose first faces are square to the axis, which are checked by Lean, and the reproductions of twelve published drawings.

[PDF, 59 pages](edition_2026_12_29/main.pdf) · [Proofs, 30 pages](edition_2026_12_29/supplement.pdf) · [LaTeX source](edition_2026_12_29/main.tex) · [About this edition](edition_2026_12_29/README.md)

## Edition of December 25, 2026

*Identifying three rotating Risley prisms from one screen* treats prisms whose first faces are square to the axis, which leaves 18 unknowns. Its two theorems are Theorems 3 and 4 of the edition of December 29. The [audit of December 29](../research/full24/audit_2026_12_29/README.md) lists what was wrong with it.

[PDF, 45 pages](edition/Risley_Paper.pdf) · [Word](edition/Risley_Working.docx) · [XeLaTeX source](edition/main.tex) · [Typesetting ZIP](edition/Risley_LaTeX.zip) · [Data](edition/data/) · [Checks](edition/checks/) · [Audit of December 24](edition/Audit.md) · [Proof notes](edition/Verification.md) · [Revision notes](../review/Manuscript-review.md)

The files in `edition/` are kept unchanged and [SHA256SUMS.txt](edition/SHA256SUMS.txt) lists their hashes. Some of them still call themselves private. In the audit and the proof notes, links to `../../research/full18/` mean files that are now in [archive/full18/research/full18](../archive/full18/research/full18/), and links to `../current/` mean the draft of December 24, which is not on GitHub. Word and XeLaTeX are separate. Reconcile edits before [building a PDF](edition/BUILD.txt).

[Figure 1 of that edition](artwork/fig01_geometry.pdf) can be rebuilt from [its source](artwork/fig01_geometry.tex) with XeLaTeX, TikZ, the standalone class, fontspec and Times New Roman.
