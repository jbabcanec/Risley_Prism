# Manuscript review, December 25, 2026

[Editable Word](../manuscript/edition/Risley_Working.docx) · [XeLaTeX PDF](../manuscript/edition/Risley_Paper.pdf) · [Source](../manuscript/edition/main.tex)

## General geometry

The [model and inverse](../archive/full18/research/full18/geometry_2026_12_25/README.md) take no fixed launch distance or thickness as a hardware requirement. The launch plane is a choice of coordinates. The [October report](../archive/full18/research/full18/REPORT.md) used 6 and 3 in native units. The [December benchmark](../archive/full18/research/full18/blind_full_prior_2026_12_01/README.md) assigned them millimeters. These choices remain in the historical examples and formal reference model.

| Manuscript | Scope |
|---|---|
| Section 3.1 and Figure 1 | Start at the entrance or report the offset at any upstream plane. Each axial vertex thickness $h_j$ can differ. |
| Sections 3.2 and 3.3 | The single-stage formula uses the local thickness of the prism being crossed. For prescribed thicknesses the model retains 18 unknowns. With a shared unknown thickness the count is 19. With three independently unknown thicknesses the count is 21 before eliminating the ambiguity. |
| Equation (6) | A change $\Delta$ in the first thickness can be absorbed by a shift $-\Delta r_1$ of the incident ray. The observations depend on $p_0+h_1r_1$. Thus even ideal timing cannot distinguish those settings whenever both are admissible. This does not establish a corresponding ambiguity for one shared unknown thickness. |
| Equation (7) | At fixed directions, seven geometric coordinates enter affinely. The new numerical code checks all six strict axial travel distances for each exposure. |
| Section 4.2 | For known common thickness $h$, scale the screen coordinates, gap and distance by $c=(3\,\mathrm{mm})/h$. Apply the Table 2 offset box to $c[b+(L_0-2h)s_0]$. Both timing theorems transfer to exactly those transformed bounds by a smooth change of coordinates. The same millimeter box at an arbitrary new scale need not be that transformed set. |
| Appendix A | $\chi$ denotes the twelve static quantities. The witness and fold calculations retain their reference coordinates. |

The formal results remain those of [Theorem 1](../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean) and [Theorem 2](../archive/full18/research/full18/finite_2026_12_24/VerifiedTiming.lean). Reference constants appear in [PhysicalReadout](../archive/full18/research/full18/passive_uniqueness_2026_12_13/lean/PhysicalReadout.lean), [AnalyticStage](../archive/full18/research/full18/passive_uniqueness_2026_12_13/lean/AnalyticStage.lean) and [SpatialRecovery](../archive/full18/research/full18/passive_uniqueness_2026_12_13/lean/SpatialRecovery.lean). The coordinate transfer and first-thickness ambiguity are written deductions. Neither the new software nor a uniqueness theorem for unequal thicknesses has been checked in Lean.

## Numerical descriptions

- **Sections 4 and 5.** The abstract distinguishes the 200-position noisy simulations from the 17-position exact result. Record numbers start at zero. The [100 constrained fits](../archive/full18/research/full18/blind_full_prior_2026_12_01/realistic_known_glass_results_20261211.json) used a nominal index window of $\pm10^{-7}$. The median largest index discrepancy rounds to $1.00\times10^{-7}$.
- **Section 6.1.** In all [four fitted models](../archive/full18/research/full18/geometric_inverse_2026_12_22/common.json) the third slot has zero wedge and unit index. Its 3 mm thickness contributes air propagation. From the second active exit vertex to the screen the axial distance is $g+h+d=86.929$ mm after rounding. The archived $d=74.934$ mm starts at the third vertex. These are effective model distances. The [1,721 marker distances](../manuscript/edition/data/Thorlabs.csv) give a pooled RMS of 24.399539 micrometers.
- **Sections 6.3 and 6.4.** The chosen 6 mm drawing radius for the D and S panels is independent of the launch reference. The [interval bounds](../manuscript/edition/data/constant_fit_intervals.json) exclude the twelve specified constant-speed paths at three pixels. The 5% limits span 7.72 to 15.51 pixels, to two decimals. Nine of the twelve pass at 5%. These exclusions leave other settings open. All twelve programmed bounds are at most 4.3884%.
- **Section 7.5 and the plates.** Figure 9 now specifies both first-rotor rates in the comparison. Plate 3 reports Table 5's precision. Plate 4 distinguishes the designed turn counts from the separate constant-rate fits.

## Checks on the working files

All 48 display equations in each format recover the December 24 equations under substitution of the stated constants and reversal of the notation change. The edited paragraphs match across Word and LaTeX. The unprotected Word file has 438 inline equations, 48 display equations, five data tables and 20 illustrations. The Artifact Tool preview used a separate approximation for inline math. Desktop Word pagination was unavailable. The prior [audit](../manuscript/edition/Audit.md) and its saved logs describe the December 24 edition.

The [current manifest](../manuscript/edition/SHA256SUMS.txt) records the revised files. The original audit, proofs, experimental data, comparison and replay scripts retain their previous bytes. The [new numerical tests](../archive/full18/research/full18/geometry_2026_12_25/tests.log) include a synthetic local inverse search. There was no rerun of the full blind search, laboratory test or Lean build.
