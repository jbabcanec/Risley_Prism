# Unique identification of three-element Risley prism scanners from a single timed scan

J. Babcanec, B. Campbell and E. Latash. Draft of December 30, 2026. The paper has not been submitted and has not been peer reviewed.

This edition replaces the one of [December 29](../edition_2026_12_29/README.md). It was written again from the start as an optics paper of journal length.

## Files

| File | What it is |
|---|---|
| [main.pdf](main.pdf), [main.tex](main.tex) | The paper, 11 pages with 7 figures, 7 tables and 34 references |
| [supplement.pdf](supplement.pdf), `supplement.tex` | Supplement 1, 33 pages: proofs, derivation of the third-order formula, computational details |
| `figures/` | The seven figures |
| [make_figures.py](make_figures.py) | Draws the figures from the stored results |
| [make_supplement.py](make_supplement.py) | Generates `supplement.tex` from five notes in `research/full24/`. The notes are the master copies |

| Note of the supplement | Master copy |
|---|---|
| 1. Consecutive exposures | [general_wedge_proof.md](../../research/full24/audit_2026_12_29/general_wedge_proof.md) |
| 2. Positions without exposure times | [unknown_times.md](../../research/full24/unknown_times_2026_12_30/unknown_times.md) |
| 3. Chosen exposure times | [timed_positions.md](../../research/full24/timed_positions_2026_12_30/timed_positions.md) |
| 4. Third-order expansion | [third_order.md](../../research/full24/optics_paper_2026_12_30/third_order.md) |
| 5. Computational details | [computations.md](../../research/full24/optics_paper_2026_12_30/computations.md) |

## Build

```sh
python -B make_figures.py
python -B make_supplement.py
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
```

Built with pdfLaTeX of MiKTeX. The last build had no overfull lines and no undefined references. Every page of both PDFs was looked at.

## What changed from December 29

1. **Timed scans are the subject.** Title, abstract, theorems, simulations and error analysis are about positions with known exposure times. Positions without times are Section 8, half a page, with the proof in Note 2.
2. **Both faces of every prism are tilted in every theorem.** No theorem of the paper assumes an entrance face perpendicular to the axis. The theorems for that case, with their Lean proofs, are not in the paper. They stay in [archive/full18](../../archive/full18/README.md) and in the edition of December 29.
3. **New theorem on chosen times.** For three prisms 13 exact positions determine almost every setup and 12 do not. For two prisms the numbers are 10 and 9.
4. **Two prisms are covered as well as three.** The measured scans come from a bench with two prisms.
5. **Third-order optics.** Section 3B states which line of a scan contains which unknown, why wedge and index cannot be separated, and how the order of the prisms shows. Section 7C derives from it how the beam has to enter to improve the index.
6. **Measured scans fitted with the catalogue prisms** as they were mounted on the bench: six numbers for four scans, and a fit to three scans that predicts the fourth.
7. **Error analysis for each quantity**, with a comparison of exactly traced setups, conditions to avoid, pointing at rotor angles that did not occur in the scan, timing, blur, start-up and motor control.
8. **Previous work.** 34 references. The paper states what earlier calibrations did and what is new here.
9. **Left out:** the twelve published drawings, the programmable pair, the ten plates, the dimension statements, the Lean declarations and the experiments with 18 unknowns for three prisms.

| December 29 | December 30 |
|---|---|
| not there | Theorem 1, chosen times |
| Theorem 1, 23 consecutive exposures | Theorem 2, three prisms. The part for two prisms with 17 exposures is new |
| Theorem 2, positions without times | Section 8 and Note 2 |
| Theorems 3 and 4, entrance faces perpendicular to the axis | not there |

The numbers of lemmas in Note 1 follow the order of the text since December 30. Lemma 6.3 and Proposition 6.4 are Lemma 6.4 and Proposition 6.3 in the supplement of December 29.

## Status of the statements

| Statement | Status |
|---|---|
| Theorem 1 | Written proof in Note 3. It uses the rigidity theorem of Note 1 and certificates in interval arithmetic |
| Theorem 2 | Written proof in Note 1 with Proposition D of Note 2 for three prisms, and in Note 3 for two. The rank and the generic conditions are certified in interval arithmetic at one setup, listed in Section 9 of Note 1 |
| Statements of Section 8 | Written proof in Note 2. It uses a published theorem of Ax |
| Equations (6) to (8) and (12) | Derived in Note 4 and compared with the exact ray trace for the example scan of Fig. 2. The remainder of the expansion is measured there and not bounded |
| Blind test, Section 5C | Run once with one seed. The search was not changed afterwards. The seven scans without an accepted fit were not examined |
| Accepted setups | Proved for each scan in interval arithmetic |
| Amplification, Sections 7B and 7C | First-order values from linear programs. For the indices they agree within 6 percent with exactly traced setups |
| Ranks in Section 7E | Computed with at least 50 digits, without error bounds |
| Half a turn, Section 7F | Read from 193 fits, not proved |

The proofs were checked by separate AI reviews, whose corrections are in the text. They have not been formalized in a proof assistant and nobody outside the project has checked them.

## Source of the numbers

| Section | Program | Record |
|---|---|---|
| 3A, Table 1 | Middle column: conditions of the theorems in Notes 1 to 3. Last column: [realistic24.py](../../research/full24/recover24_2026_12_29/realistic24.py) | Section 3 of Note 5 |
| 3B, Fig. 2, 5A | [lines.py](../../research/full24/optics_paper_2026_12_30/lines.py), [index_lines.py](../../research/full24/optics_paper_2026_12_30/index_lines.py), [third_order.py](../../research/full24/optics_paper_2026_12_30/third_order.py) | [lines.log](../../research/full24/optics_paper_2026_12_30/lines.log), [index_lines.log](../../research/full24/optics_paper_2026_12_30/index_lines.log), [third_order.log](../../research/full24/optics_paper_2026_12_30/third_order.log) |
| 4 | [certify.py](../../research/full24/timed_positions_2026_12_30/certify.py), [certificates.py](../../research/full24/units_2026_12_30/certificates.py), [shared_positions.py](../../research/full24/optics_paper_2026_12_30/shared_positions.py) | `certify_*.log`, `certificate_*.log`, [shared_positions.log](../../research/full24/optics_paper_2026_12_30/shared_positions.log) |
| 5B | [run_exact.py](../../research/full24/direct24_2026_12_30/run_exact.py), [run_speed.py](../../research/full24/direct24_2026_12_30/run_speed.py), [one_scan.py](../../research/full24/recover24_2026_12_29/one_scan.py) | [run_exact.log](../../research/full24/direct24_2026_12_30/run_exact.log), [run_speed.log](../../research/full24/direct24_2026_12_30/run_speed.log), [one_scan_exact.log](../../research/full24/recover24_2026_12_29/one_scan_exact.log), [one_scan_crooked_exact.log](../../research/full24/recover24_2026_12_29/one_scan_crooked_exact.log) |
| 5C, Table 4, Fig. 4 | [realistic24.py](../../research/full24/recover24_2026_12_29/realistic24.py), [summary24.py](../../research/full24/recover24_2026_12_29/summary24.py), [blind_errors.py](../../research/full24/optics_paper_2026_12_30/blind_errors.py) | [summary24_20261230.log](../../research/full24/recover24_2026_12_29/summary24_20261230.log), [blind_errors.log](../../research/full24/optics_paper_2026_12_30/blind_errors.log) |
| 6, Table 5, Fig. 5 | [thorlabs.py](../../research/full24/optics_paper_2026_12_30/thorlabs.py) | `thorlabs_*.log` in the same folder |
| 7A, 7D, 7G | [operation.py](../../research/full24/optics_paper_2026_12_30/operation.py), [special_setups.py](../../research/full24/timed_positions_2026_12_30/special_setups.py) | [operation.log](../../research/full24/optics_paper_2026_12_30/operation.log), [special_alias.log](../../research/full24/timed_positions_2026_12_30/special_alias.log) |
| 7B, Table 6 | [sensitivity.py](../../research/full24/units_2026_12_30/sensitivity.py), [amplification.py](../../research/full24/optics_paper_2026_12_30/amplification.py) | [sensitivity24.log](../../research/full24/units_2026_12_30/sensitivity24.log), [amplification_table.log](../../research/full24/optics_paper_2026_12_30/amplification_table.log), [amplification_exact.log](../../research/full24/optics_paper_2026_12_30/amplification_exact.log) |
| 7C, Table 7, Fig. 6 | [amplification.py](../../research/full24/optics_paper_2026_12_30/amplification.py), [run_noisy.py](../../research/full24/direct24_2026_12_30/run_noisy.py), [run_beam.py](../../research/full24/direct24_2026_12_30/run_beam.py) | [amplification_tilt.log](../../research/full24/optics_paper_2026_12_30/amplification_tilt.log), [amplification_known.log](../../research/full24/optics_paper_2026_12_30/amplification_known.log), [run_noisy_reference.log](../../research/full24/direct24_2026_12_30/run_noisy_reference.log), [run_beam_10_8.log](../../research/full24/direct24_2026_12_30/run_beam_10_8.log) |
| 7E | [special_setups.py](../../research/full24/timed_positions_2026_12_30/special_setups.py), [exceptions.py](../../research/full24/direct24_2026_12_30/exceptions.py) | [special_rank3.log](../../research/full24/timed_positions_2026_12_30/special_rank3.log), [special_rank2.log](../../research/full24/timed_positions_2026_12_30/special_rank2.log), `exceptions_part*.log` |
| 7F, Fig. 7 | [prediction.py](../../research/full24/optics_paper_2026_12_30/prediction.py) | [prediction.log](../../research/full24/optics_paper_2026_12_30/prediction.log) |

The earlier trial with 18 unknowns in Section 4A is described in [monotone-search-verdict.md](../../docs/history/inversion/finite-horizon/monotone-search-verdict.md). Every number of the paper was compared with these records.

## Limits

- The theorems are about exact positions and known, equal thicknesses. Unequal thicknesses are covered for almost all values by Theorem 1(a) and Theorem 2.
- The theorems set no upper limit on any of the unknowns. The programs have been run only for the narrower values in the last column of Table 1, and the layered solution also for rates up to 0.455 turns per exposure and for a beam tilted by 10 degrees.
- The theorems hold for almost every setup. A beam exactly on the axis and a first prism at rest are exceptions.
- For a scan with errors there is no proof that no other setup fits. Usually others do, and Section 7 says in which quantities they differ.
- We found no published scan of a three-prism scanner with measured positions. All results for three prisms with errors are simulations.
- The measured scans have no recorded times. Their markers were compared with curves.
- The layered solution was tried on three setups.
- Refs. 25 and 26 could not be opened in full. The paper says about them only what other papers report.

## Needed from the authors before submission

- A funding statement and a statement on conflicts of interest. Neither is in the PDF.
- Confirmation of the sentence on AI tools in the acknowledgment, of the author list and of the affiliations.
- The choice of the journal. The layout is a plain two-column one and not a journal template.
- Fig. 5 shows marker positions read from the drawings of the Thorlabs application note. Whether the journal wants permission for them has not been asked.
