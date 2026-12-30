# Unique identification of three-element Risley prism scanners from a single untimed scan

J. Babcanec (Benedict College), B. Campbell (Robert Morris University) and E. Latash (Georgia State University)

**Draft of December 30, 2026.** Not yet submitted and not peer reviewed.

**[Read the paper (PDF, 59 pages)](edition_2026_12_29/main.pdf)** · [Proofs of Theorems 1 and 2 (PDF, 30 pages)](edition_2026_12_29/supplement.pdf) · [LaTeX source](edition_2026_12_29/main.tex) · [About this edition](edition_2026_12_29/README.md)

## Abstract

We determine when the spot positions of a single scan on a calibrated screen identify a three-element Risley prism scanner, with and without recorded exposure times. Both faces of every prism may be tilted by unknown amounts in unknown directions, and rays are traced by vector Snell refraction. Lengths are measured in prism thicknesses and time in exposures, so all conditions are dimensionless. For equal thicknesses and equal air gaps there are 24 unknowns: three signed rotation rates, twelve face slopes, three refractive indices, the gap, the screen distance and the incident ray. We prove that 23 exact positions at unknown times and in unknown order determine almost every setup, for almost every choice of the times, up to an affine change of time. No untimed record can resolve this remaining freedom. For almost every setup an arbitrarily short arc of the scan curve also suffices. Twenty-one positions are not sufficient, and the case of 22 is open. At consecutive exposures with rates below half a turn per exposure, 23 positions determine all 24 unknowns of almost every setup. If every entrance face is perpendicular to the axis there are 18 unknowns, 17 consecutive positions suffice, and the sharp generic minimum is ten when the exposure times can be chosen in advance. The results for this subfamily are machine checked. The general results have written proofs, which use analytic continuation in the rotor angles and whose computed steps are certified by interval arithmetic. In simulations with refractive indices between 1.45 and 1.55 and a tolerance of 1/300 of the prism thickness per coordinate, a blind search for all 24 unknowns returned verified fits for 193 of 200 records of 200 consecutive positions. At this error level the refractive indices are poorly determined: fitted values deviated by up to 0.099, and at a reference setup a tolerance of 1/2500 of the thickness leaves the first index undetermined over at least the interval from 1.275 to 1.675. A single programmable prism pair reproduces twelve published two-prism scan patterns within 5% of the scan radius, and separate constant-speed fits reproduce nine of them. A shared optical fit to four Thorlabs scans has a root-mean-square distance of 0.78% of the scan radius, with wedge angles about half the catalogue value.

## How to cite

J. Babcanec, B. Campbell and E. Latash, *Unique identification of three-element Risley prism scanners from a single untimed scan*, draft of December 30, 2026, https://github.com/jbabcanec/Risley_Prism.

© 2026 J. Babcanec, B. Campbell and E. Latash.

## Edition of December 25, 2026

*Identifying three rotating Risley prisms from one screen* treats prisms whose first faces are square to the axis, which leaves 18 unknowns. Its two theorems are Theorems 3 and 4 of the new paper. The [audit of December 29](../research/full24/audit_2026_12_29/README.md) lists what was wrong with it.

[PDF, 45 pages](edition/Risley_Paper.pdf) · [Word](edition/Risley_Working.docx) · [XeLaTeX source](edition/main.tex) · [Typesetting ZIP](edition/Risley_LaTeX.zip) · [Data](edition/data/) · [Checks](edition/checks/) · [Audit of December 24](edition/Audit.md) · [Proof notes](edition/Verification.md) · [Revision notes](../review/Manuscript-review.md)

The files in `edition/` are kept unchanged and [SHA256SUMS.txt](edition/SHA256SUMS.txt) lists their hashes. Some of them still call themselves private. In the audit and the proof notes, links to `../../research/full18/` mean files that are now in [archive/full18/research/full18](../archive/full18/research/full18/), and links to `../current/` mean the draft of December 24, which is not on GitHub. Word and XeLaTeX are separate. Reconcile edits before [building a PDF](edition/BUILD.txt).

[Figure 1 of that edition](artwork/fig01_geometry.pdf) can be rebuilt from [its source](artwork/fig01_geometry.tex) with XeLaTeX, TikZ, the standalone class, fontspec and Times New Roman.
