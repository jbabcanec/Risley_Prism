> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_constraint_compression_2026_09_17/interface_review_finding.md)

# Preserved checker interface finding

The first exact synthetic run passed all 459 controls and wrote controls.json.
Independent parent review then found that verify_compression(record) did not
validate record['nonlinear_box']; it checked signs on the unit box regardless
of the caller's declared box. A forged nonunit declaration could therefore
be accepted. The synthetic replay itself used the unit box and its identities
remain valid; the reusable interface's declared-domain guarantee was wrong.

Before changes, initial_source.py and initial_proof.md preserved the exact
versions bound by controls.json. The original report is unchanged.

The correction rejects nonunit or dimensionally inconsistent boxes, duplicate
or mismatched symbols, and unordered geometry bounds. New negative controls
exercise those rejections. General boxes require the exact affine coordinate
normalization stated in the proof before calling this unit-box verifier.
The corrected report is controls_corrected.json. No optical evaluation,
inverse decision, observation input or archive activity is involved.
