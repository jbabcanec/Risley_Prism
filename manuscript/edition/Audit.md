# Audit of Identifying three rotating Risley prisms from one screen

**Private coauthor review • December 24, 2026**

The audited manuscript is in [Word](Risley_Working.docx) and [XeLaTeX PDF](Risley_Paper.pdf). The [source package](Risley_LaTeX.zip) contains the matching [main.tex](main.tex), artwork, numerical data and the Figure 9 plotting script. The [frozen draft](../current/README.md) remains available for comparison. The marked-up differences are in [manuscript.diff](checks/manuscript.diff).

## What survived review

Both global identification statements hold for the calibrated, ordered 18-parameter snapshot model. Three separate reviews covered the optical equations, the formal proof statements and the numerical evidence. This was a computational and mathematical audit within the project. It supplies no independent laboratory measurement or external peer review.

| Question | Audited conclusion | Evidence |
|---|---|---|
| Seventeen consecutive ticks | At any known sampling frequency the stated Table 2 prior gives generic global uniqueness, including against singular competitors. The exceptional record set can be chosen relatively closed. Its dimension and that of its full preimage are at most 17. | [TheoremOne.lean](../../research/full18/alignment_2026_12_24/TheoremOne.lean), [TableTwo.lean](../../research/full18/alignment_2026_12_24/TableTwo.lean) |
| How fast can the rotors turn? | The reference limit is 7s/40 in magnitude. The wider uniform-grid result uses the strict interval from −s/2 to s/2, excluding both endpoints. At 2,000 samples/s these give ±350 Hz and magnitudes below 1,000 Hz respectively. Good conditioning and motion-free exposures remain separate requirements. | The declaration carrier in TheoremOne.lean and [WideClock.lean](../../research/full18/rigidity_2026_12_24/WideClock.lean) |
| Nine arbitrary distinct times | A dense open set gives local identification. A nonempty open set of records admits at least two distinct regular solutions. The fold also rules out shorter schedules, including repeats. | [NineResult](../../research/full18/alignment_2026_12_24/TheoremTwo.lean), [fold replay](checks/check_optical_limits.log) |
| Ten designable times | Fix a positive rate cap, nine distinct times and a bounded interval. A single finite exceptional time set suffices before selecting the scanner. The bad scanners can depend on the chosen time. No explicit list or count follows. Ten consecutive uniform ticks remain undecided here. | [VerifiedTiming.lean](../../research/full18/finite_2026_12_24/VerifiedTiming.lean), [proof guide](../../research/full18/finite_2026_12_24/README.md) |
| Twelve published masks | Within the specified class, two active wedges suffice and fewer fail throughout 4.5%–5% of radius. The programs vary per panel. The input is the extracted drawing. | [Complete.lean](../../research/full18/end_to_end_2026_12_23/Complete.lean), [Results.lean](../../research/full18/end_to_end_2026_12_23/Results.lean), [scoring data](data/constant_and_programmed.csv) |

## Changes to the reasoning

1. **Physics and definitions.** The text now gives the phase representative and sign, common axial gap, frozen faces and travel conditions. It states how the positive normal component selects the transmitted Snell root. It distinguishes an index-one slot, a flat glass plate and an active wedge. A rate alias constrains a nonflat face only after matching the initial orientation. A flat face has no optical rotation signal.
2. **Global proof.** Removed the obsolete partial-verification notice. Clarified the connected analytic graph, the fixed finite exponent support in the phase transformation, the transfer from a transmitted germ to conjugate sheets and the elimination of the alternate second exit radical before sign conjugation. The spatial step now states the determinant needed for inversion. The readout excludes denominator zeros, flat faces and index-one boundaries on the generating side while allowing every admissible rival.
3. **Timing.** Replaced the unnecessary arbitrary-17-time extension with the nine-time determinant actually needed. The new scale κ disambiguates the frequency limit from the sampling frequency. The appendix explains why the Vandermonde normalization extends analytically and why the modular calculation proves transversality. The printed tenth-time proof uses a dimension argument with restricted analytic functions. A full-dimensional coincidence family would supply an open interval containing an auxiliary uniform grid and contradict Theorem 1. Lean proves the same finiteness result directly by local analytic isolation and compactness. The two proof routes are distinguished in [Verification.md](Verification.md).
4. **Limits of inference.** Removed the claims of sufficiency for unordered and independently untimed observations from the main text. Retained time rescaling, reversal, the dimension count and the limitation on absolute rates. Clarified the scalar minimax result, a zero minimum gain for a deficient derivative, the local scope of conditioning, uniform centroid weighting, and the difference between compatible fits and recovered parameters.
5. **Experimental comparisons.** Specified the historical search window, circular error convention, signed fast-to-slow ratio, plot registration, per-panel programs and two-way distance. The Thorlabs plot fit uses effective dimensions. Its face convention differs from that of the assembly. D3 combines an optical refit with a timing correction. T1 uses a translation without claiming it is necessary. The motor bound controls every secant and imposes no acceleration limit.
6. **Editorial review.** Rewrote the opening and conclusion, removed drafting instructions, added the dimension reference and checked the source figures and bylines. The printed 2013 paper names Schitea, Tuef and Duma. Aurel Vlaicu is part of the affiliation. The previous coauthor handoff on experimental motivation and design remains a matter for author review.

## Independent results

| Replay | Result |
|---|---|
| [Laboratory-frame 3D trace](checks/independent_snell.log) | Reconstructed 300 simulated records with the archived seeds. One additional blind draw failed traversal. For all 299 accepted fits, the greatest absolute difference from an archived maximum residual was below 1.15 × 10⁻⁹ µm. |
| [96-bit interval replay](checks/interval_replay.log) | 199 of 200 blind records and all 100 index-constrained records passed. Record 144 still has a search timeout. This replay checks stored candidates without repeating the optimization or its timings. |
| Record 191 | Maximum discrepancies were 5.47978 µm for the re-encoded generator and 6.68921 µm for the fitted scanner. Their distance settings differ by 32.48388 mm, forcing worst-case error greater than 16.2419 mm for any scalar estimator given that record and the allowed tolerance. |
| High-rate records | All 40,000 generating and 39,800 fitted spots at 800 samples/s were re-enclosed. The separately generated −120 Hz case gave a maximum fit discrepancy below 5.342 µm. The 40-fold rescaling preserves orientations and contributes no independent trials. |
| [Vector replay](checks/replay_vector.log) | All 1,721 Thorlabs marker distances were compared with the archived data. Independent pooled RMS was 24.399539 µm. T4 forward maximum was 116.865047 µm. Table 4 and Plate 10 now round it to 116.87 µm. The table contains point estimates. Section 6.2 gives enclosures. All 282 conditioning matrices agreed to relative Frobenius error below 10⁻¹³. |
| [Rank and fold](checks/check_optical_limits.log) | Independent high-precision differentiation gave a maximum normalized-column discrepancy below 3 × 10⁻¹⁷ at wedge scale 10⁻¹⁶. The two limiting first indices were 1.30986865 and 1.35937702. These are numerical checks alongside the formal proofs. |
| Illustrations | The original Figure 1 lacked launch data. A compatible documented example uses −2 mm and +0.030 rad, giving 2.495573 mm. The original Figure 9 settings could not be recovered. A new example uses Figure 8 optics. Two independent traces agree on a horizontal separation of 21.997006 mm at 52.5 ms and coincident uniform ticks. See [alias replay](checks/alias_retest.log). |

## Trust and reproducibility

The [timed source audit](checks/timed.log) checked the archived source digests and logs and regenerated the fold evidence. A separate Lean 4.33.0 run imported 366 compiled project modules together and reproduced all 1,243 distinct dependency reports. Both final theorem reports list only propext, Classical.choice and Quot.sound. Lean’s kernel checker independently replayed [FlowRigidity](checks/FlowRigidity.check), [TheoremOne](checks/TheoremOne.check) and [VerifiedTiming](checks/VerifiedTiming.check) against their imports. The [combined query](checks/JointFiniteChecks.lean) and [dependency output](checks/JointFiniteChecks.out) are preserved. This review reused compiled imports. The [full rebuild instructions](../../research/full18/finite_2026_12_24/README.md) document the pinned environment. No edits to Lean or the experimental inputs were needed.

The drawing proof has a separate trust boundary. Its twelve large numerical decisions rely on the Lean compiler and runtime. The continuous 4.5% result concerns the encoded masks. The tighter 4.3884% value comes from the interval calculation. The published plots lack the synchronized observations needed to validate physical recovery of all 18 parameters.

To replay the new checks, run the following from the Wedge repository root in the project Python environment. The scripts use the local archives. The source zip can typeset the paper independently.

```powershell
python -B research/full18/finite_2026_12_24/verify_finite.py
python -B paper_optics/working/checks/independent_snell.py
python -B paper_optics/working/checks/check_optical_limits.py
python -B paper_optics/working/checks/interval_replay.py
python -B paper_optics/working/checks/replay_vector.py
python -B paper_optics/working/checks/alias_retest.py
```

## File checks

The PDF has 44 pages, 48 numbered equations, five data tables, ten figures and ten plates. The Word document contains 48 native display equations, 389 inline math objects, five editable data tables and 20 embedded illustrations. It has no editing restriction. Desktop Word automation was unavailable. We inspected the native XML, compared prose with the TeX source and reviewed a full rendered preview with approximated inline math. Pagination can differ in desktop Word. XeLaTeX finished successfully on both passes. MiKTeX emitted system access and update-check messages outside the typesetting log. The final log has no warnings, missing characters or unresolved references. The [file inventory](SHA256SUMS.txt) records this edition. No submission, external distribution or coauthor approval is implied.
