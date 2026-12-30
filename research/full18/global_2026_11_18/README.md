# Global certificates from one timed workpiece

November 18, 2026. Three ordered prisms, coupled vector Snell refraction, all eighteen native coordinates initially unknown, one screen, 200 positions at exact times `k/20`, and a hard componentwise error allowance. The complete algebraic inverse in [revision 13](../REPORT.md) remains the general construction. This continuation gives executable certificates for specific conclusions over the original prior.

**There is a blind global negative decision.** From a nonconstant noisy record with no hardware fields, the checker finds a physical family with gaps spanning 3 to 13 and workpiece distances differing by more than 8 native units. It verifies all 400 readings. At hard error 0.00001 the same witnesses still pass if every reading independently moves by up to 0.000006946. No estimator can recover these records' hardware to .001 throughout the prior. A full-prior positive .001 certificate for an identifiable record remains open. [Observed bounds and replay](corotation_decide.md)

## What can be certified

| Question | Certificate | Result |
| --- | --- | --- |
| Can distinct hardware give exactly the same moving trace? | Rotation equivariance and affine source transport give an exact three-term trace. On aligned synchronous wedges the two distances enter through a single scalar. | An entire strictly transmitted family with nonzero wedges and a displaced axial beam agrees at every real time. A search within that witness family proves ambiguity from noisy samples by exact interval checks. [Derivation](corotation.md) · [Record verifier](corotation_decide.py) |
| Can readings exclude hardware before fitting? | Positive flight lengths constrain the sign of the common incident direction. Two readings that force opposite signs exclude a whole speed region, including all admissible initial phases. | The archived six-decimal scan excludes at least 14.804% of the volume of folded speed triples, where each speed is multiplied by its wedge sign, for all other coordinates. Counting beam-sign restrictions gives 54.736% of the volume of the native rectangular box, which includes inadmissible points. [Proof and exact counts](bridge_cone.md) |
| Can the data rule out critical refraction? | A workpiece point whose entire error square lies within 9 native units of the screen origin forces a positive outgoing normal margin at each of the three prisms. | All 200 points of the archived small-radius record pass at error `1e-5`. The first two normal margins exceed 0.09 and the last exceeds 7/32. Surface contact remains a separate condition. [Proof and replay](positive_radius.md) |
| Must the global search branch over the launch angles? | At fixed mechanics and source a convex optical-length minimum gives one exact launch direction per exact spot. Its dual bounds all launch directions for a noisy spot. Two incompatible requirements on the one shared beam exclude a mechanical class. | Two readings of the six-decimal scan exclude a positive-width class of twelve optical coordinates across **all** original sources, launch angles, gaps and workpiece distances. A 392-box exact cover discharges the four geometry coordinates, with zero unresolved leaves for this optical class. [Derivation](fermat.md) · [Full geometry replay](fermat_geometry.py) |

The three records have different roles. The six-decimal scan and small-radius record are earlier coupled-vector fixtures. The new ambiguity record was generated independently of its witness search by a three-dimensional vector trace and a bounded rounding/noise rule. The percentages and transmission bounds above concern different records. The Fermat and speed exclusions can overlap.

## Run it on a record

Run these commands from the repository root.

~~~powershell
python -B research/full18/global_2026_11_18/screen_record.py research/full18/global_2026_11_18/corotation_scan.json
python -B research/full18/global_2026_11_18/screen_record.py research/full18/continuation_2026_10_13/roundtrip_demo/scan_input.json
python -B research/full18/global_2026_11_18/screen_record.py research/full18/certificate_engine/spotcheck/synthetic_fullvector_record.json --epsilon 1/100000
python -B research/full18/global_2026_11_18/fermat_geometry.py
~~~

The first command below replays the saved ambiguity proof. The second checks two distant systems using the archived three-dimensional ray/plane implementation. Both replays use the standard library.

~~~powershell
python -S -B research/full18/global_2026_11_18/corotation_decide.py research/full18/global_2026_11_18/corotation_scan.json --witness research/full18/global_2026_11_18/corotation_witness.json
python -S -B research/full18/global_2026_11_18/positive_witness_audit.py
~~~

For a new record use the same `timestamps` and `observations` arrays as [the ambiguity input](corotation_scan.json), or the existing `samples` format with `sample`, `time_exact`, `x` and `y`. Decimal or rational strings preserve the declared exact inputs. Supply `--epsilon` when the record has no declared hard coordinate error. The program returns the global accuracy decision, witness if found, whole-cell speed counts, per-sample guard summary and excluding resonance minors. A `global_no_0.001` result proves the requested accuracy impossible for that input, with physical existence verified. An `undecided` result can still contain verified exclusions. Passing a necessary test provides no feasibility witness.

NumPy and SciPy propose ambiguity witnesses. The physical proof, the sign and resonance tests, and the replay of saved Fermat certificates use rational arithmetic. A saved successful output can be passed with `--witness` for direct replay. The Fermat geometry replay is bound to its two archived readings and specified optical class; applying the theorem to other readings requires generating new witnesses.

## Remaining global step

For a feasible workpiece record, a positive .001 answer requires that **every** coordinate projection of the complete compatible set have diameter at most .002 for an unrestricted midpoint estimate. A compatible physical point estimate also needs its own radius check. The speed test removes broad regions, and the Fermat test removes an optical class while integrating over all six source, beam and distance coordinates. Neither calculation covers the entire remaining twelve-dimensional optical region. A complete positive proof needs a cover of that exterior, an existence witness, and verified bounds inside the retained region. Critical-free refraction at all samples makes sharper bounds possible on the small-radius data regime. It does not supply optical uniqueness.
