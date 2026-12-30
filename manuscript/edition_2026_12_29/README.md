# Unique identification of three-element Risley prism scanners from a single untimed scan

J. Babcanec, B. Campbell and E. Latash. Draft of December 29, 2026. On December 30 it was rewritten in pure numbers. Later that day the theorem without times and the present title were added, and headings, wording and figure labels were revised.

**Replaced on December 30, 2026** by a [shorter paper about timed scans](../edition_2026_12_30/README.md). The files here are kept as they were. The two notes from which `supplement.tex` was generated have been edited since: in Note 1 Lemma 6.4 is now Lemma 6.3 and Proposition 6.3 is now Proposition 6.4, and Lemma 7.3 and the definition of a setup are written out more fully. The supplement in this folder is the record of the earlier wording.

This folder is a revision of the December 25 edition. The December 25 files in `manuscript/edition/` are unchanged, keep their own title and still pass their hash check. The paper has not been submitted and has not been peer reviewed. It has been on GitHub since December 30, 2026.

## Files

| File | What it is |
|---|---|
| `main.tex`, `main.pdf` | The manuscript, 59 pages |
| `supplement.tex`, `supplement.pdf` | Full proofs of Theorems 1 and 2, 30 pages. Generated from two notes under `research/full24`, which are the master copies: Note 1 is `audit_2026_12_29/general_wedge_proof.md` and Note 2 is `unknown_times_2026_12_30/unknown_times.md` |
| `figures/` | Nine figures and ten plates. Only Figure 3 is as it was on December 25. The curves of Plates 1 to 6 are too, with new labels |
| `make_fig01.py` | Draws Figure 1 from a traced ray. It imports `wedge.py` from the audit folder |
| `make_figures.py` | Draws Figures 2 and 4 to 9 and Plates 7 to 10 from stored results |
| `relabel_plates.py` | Writes the errors under Plates 1 to 6 as shares of the scan radius. Input: the December 25 plates |
| `make_supplement.py` | Converts the two proof notes to `supplement.tex` |

The folders `checks/` and `data/` of the December 25 edition were not copied. They are not needed to typeset.

## Build

```
python -B make_fig01.py
python -B make_figures.py
python -B relabel_plates.py
python -B make_supplement.py
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error supplement.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error supplement.tex
```

The last build had no overfull boxes and no undefined references. Every page of both PDFs was looked at. The pages that the last corrections changed were looked at again.

There are 48 numbered equations as before, eight more with letter tags (W1, W2, C1, B1 to B5), 7 tables, 9 figures and 10 plates.

## What changed from December 25

The reasons and the evidence are in `research/full24/audit_2026_12_29/README.md`.

1. **A prism is a wedge with two tilted faces.** Section 3.1, Figure 1 and Table 2 are rewritten. Each prism has an entrance slope and an exit slope, two numbers each, so three prisms have 24 unknowns. A square face, a reversed prism, an isosceles prism and a prism tilted in its mount are special cases.
2. **New Theorem 1.** Twenty-three consecutive exact positions determine three general wedges, generically, at any screen distance. Section 4.2 states it, Appendix B gives the steps and Note 1 of the supplement gives the proof. Until December 30 the theorem covered only the setups that can be deformed into the reference setup without losing the ray. Proposition D in Note 2 of the supplement removes that condition.
3. **The old Theorems 1 and 2 are now Theorems 3 and 4**, the case of square entrance faces (Sections 4.4 and 4.5). From December 29 until the theorem without times came in they were numbered 2 and 3. Their statements contain no length ranges. The machine-checked versions of Theorem 4 (b) and (d) are stated for bounded lengths, and the text says so. The written argument for (d) in Appendix A.6 bounds only the rates and the times.
4. **Pure numbers throughout (December 30).** Section 3.1 shows that the model has no built-in length or time and then measures lengths in prism thicknesses and time in exposures. Theorems, tables, figures, the error analysis, both appendices and the supplement follow that. Errors on published scans are shares of the scan radius, so the plates carry no pixels or millimeters. Physical units remain in two places: one sentence in Section 5.1 that describes an example bench, and the printed radius of the Thorlabs scans in Section 6.1. In these units the 200 rescaled high-speed records of Section 7.5 repeat the original data, so that paragraph and Figure 10 were removed. The blind test with a rotor at 0.15 turns per exposure stays. Calculations: `research/full24/units_2026_12_30/`.
5. **Error analysis, Section 7.2 and 7.3.** What inequality (18) can and cannot deliver, a table of index shifts that leave the record almost unchanged, the full list of singular values, the eleven combinations the first-order trace carries, the dependence on the number of exposures and on the screen distance, the three operating conditions that lose a combination, and rates in a fixed ratio. Section 7.2 is computed for all 24 unknowns at the reference setup of Theorem 1: eleven strong and thirteen weak combinations, and a first index that an RMS misfit eps leaves free by about 1600 eps. Section 7.3 gives the ranks for general wedges beside those for square entrance faces.
6. **Thorlabs, Section 6.1.** The catalogue wedge and index are printed beside the fitted ones, and the text says the fitted settings are not the bench.
7. **Introduction.** Four goals stated one by one. Abstract and final remarks follow the new content.
8. **Search for all 24 unknowns, and the experiment redone with it.** Section 3.4 describes the search. Sections 5.1 to 5.3, Table 3 and Figures 4 and 5 now report one blind test on 200 random records of three general wedges with errors of up to 0.00183 thicknesses: certified fits for 193, seven misses at the time limit of 300 s, rates right to 5e-6 turns per exposure, indices off by up to 0.099, and a pair of certified setups for record 65 whose screen distances differ by 0.645 thicknesses. The search is told the positions, the times, the tolerance, the thickness and its search limits, and none of the 24 numbers. Section 5.4 reports the search on two chosen setups (Table 4): from exact positions it returned all 24 numbers to 12 digits. Section 5.5 keeps the December 25 experiment with square entrance faces as a summary (199 of 200). Code, logs and results are in `research/full24/recover24_2026_12_29/`. The later tables moved up by one: Thorlabs distances are Table 5, the drawings Table 6, the index shifts Table 7.
9. **Theorem 2, positions without times (December 30).** Twenty-three exact positions at unknown times and in unknown order determine almost every setup, for almost every choice of the times. They determine it up to an affine change of time. Any arc of the path determines as much. Twenty-one positions are not enough, and the case of 22 is open. Section 4.3 states it, Appendix B.6 gives the steps and Note 2 of the supplement gives the proof. The title, the abstract, Goal 1, Tables 1 and 2, Section 7.4 and the final remarks follow it. Section 7.4 used to say that no uniqueness theorem covers unknown times. Appendix B.5 now explains why computations at one setup are enough. Section 4.2 explains what "almost every" means.
10. **Wording (December 30).** Headings and phrasing of the manuscript and the supplement were revised throughout, and the labels of Figures 1 and 7 and of Plates 7 to 10 now use the terms of the text. Every figure and table is now cited in the text. Numbers and formulas did not change.

## Status of the statements

| Statement | Status |
|---|---|
| Theorems 3 and 4 (square entrance faces) | Machine checked in Lean, with Theorem 4 (b) and (d) for bounded lengths. Theorem 4 (d) without that bound rests on the written argument of Appendix A.6. Rebuilt from source on December 29: 366 modules, 1,243 dependency reports, standard axioms only. The printed wording was compared with the declarations `Wedge.Publication.carrier`, `Wedge.Verified.dimension_gap`, `Wedge.Publication.theorem_two` and `Wedge.Fold.Physical.resolved_ten` |
| Theorem 1 (general wedges) | Written proof. Everything it computes is certified by interval arithmetic at one reference setup: the rank and the generic conditions (`units_2026_12_30/certificates.py`, which runs the two certificates of the audit folder on the setup in natural units), each run twice with identical output. Not formalized in a proof assistant |
| Theorem 2 (general wedges, no times) | Written proof. It uses the certificates of Theorem 1, one more of the same kind (`unknown_times_2026_12_30/check_times.py spot`) and a published theorem of Ax. Two separate AI reviews found no gap in the proof, and their corrections are in the text. The second also compared the paper with both proof notes and found two sentences of the paper that claimed too much, in Sections 4.3 and 7.4. Both are corrected. Nobody outside the project has checked it. Not formalized in a proof assistant |
| Numbers of Sections 5.1 to 5.4 | From `research/full24/recover24_2026_12_29/`: `summary24_20261230.log` for the 200-record test, the `one_scan_*` logs for the two chosen setups. The test was run once. The search files were hashed before it and the hashes match after it. Converted by `units_2026_12_30/convert_results.py` |
| Numbers of Sections 5.5 and 6 | The December 25 results, recomputed from the archive during the audit, converted to shares of the scan radius and to thicknesses |
| Numbers of Section 7 | From `sensitivity24.log`, `sensitivity18.log` and `small_checks.log` in the units folder. The rank ratios of Section 7.3 do not depend on units and are from the December 29 logs |

## Not done

- The Word edition was not regenerated.
- The Thorlabs scans were not refitted in the arrangement of the bench (flat faces toward each other) with the catalogue wedge.
- The seven records the search missed were not examined and the search was not adjusted to them. The test used one seed.
- Random records with exact positions were not run. The return of all 24 numbers from exact positions is shown for the two chosen setups of Section 5.4.
- Still with square entrance faces: Figure 2, the sweep of Figure 8, Figure 9, the blind test of Section 7.5, the reproductions of published scans and drawings in Section 6, and the designed-times count of Theorem 4.
- The search described here is the one of December 29. A faster solver from December 30 (`research/full24/direct24_2026_12_30/`) is not in the manuscript.
- Theorems 1 and 2 are stated for a common thickness. Unequal thicknesses are covered outside a set of thickness triples of dimension at most two.
- Theorems 1 and 2 have no Lean proof. Their certificates are the output of Python scripts.
- There is no search for positions without times. Whether 22 positions are enough without times is open. Equally spaced positions whose order is lost are not covered by a theorem here.
- The count for designed exposure times with general wedges is not treated.
- No hash list was written for this folder.
