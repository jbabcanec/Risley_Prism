> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_COVER_AUDIT_2026_09_22.md)

# Independent final five-degree cover audit

**Final status: PASS, complete cover.** This supersedes the earlier partial
audit status. The independent auditor called `audit(path)` and then
`finite_tolerances(report)` on
`experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_affine_cover4.json`.
It did not modify the root audit report or recompute any physical bounds.
No optical observations, sampled forward records, or inverse fits were run.

The saved final cover has **637 accepted leaves, zero pending boxes, and
exact covered volume fraction 1**. The maximum certified contraction is
less than `0.994877951294463`. Its SHA-256 is
`5e190a04e2623105af5517b61d5e0550415cb04ef40a644b99f13f91ebca8264`.

The independent checks reconstruct the exact binary partition from its
root, verify every child box and split, reject duplicate or unreachable
nodes, and verify the exact volume sum. The three saved ancestors
(`affine_cover3`, `affine_cover2`, and `affine_cover`) preserve their
accepted leaves and recorded splits verbatim. Their file digests and all
recorded source hashes pass. Leaf contraction formulas, normalized
source margins, Gram floor `18/25`, rotor RMS-square bound `211/400`, and
the source-eliminated data gain are recomputed or bounded independently.

Every leaf uses the same physical scale convention

`c_i(h)=(n_i^2-1)*[1+(3-i)*g/d]*mid(normalized_gain_i)`.

The old convention without lever and the newer initial-beam K convention
are not mixed into this final cover. At the same actual hardware, both
the glass factor and the lever cancel in the Y/X center ratio, even when
the axes fall in different beam/geometry proof leaves. A global positive
normalized X-center floor bounds the denominator. The separate maxima
of Y's wedge and record sensitivity coefficients are conservative and
do not presume an artificial joint Y slope window.

The hardware domain includes the full declared glass, distance, and gap
ranges, both beams through +/-25 degrees, source positions through +/-5,
and all signed or zero wedge sines through `7/80`. This wedge-sine bound
strictly contains +/-5 degrees. Negative beam directions follow by the
joint reflection of source and effective wedge states; independent X/Y
beams enter the tolerance aggregation. The native sampling frequency and
separation requirements remain those of the existing Gram certificate.

For per-axis native RMS input error `1e-5`, 8192 feasible wedge updates
with error at most `1e-12` per update, and final normalized scalar-source
readout error at most `1e-12`, the recomputed finite bounds satisfy:

- native wedge-sine vector error `<0.000204975`;
- native wedge-angle vector error `<0.000205764` radians;
- native X source error `<0.015706241`;
- native Y source error `<0.029136407`;
- finite iteration contribution in X-scaled wedge coordinates `<1.953e-10`.

These are worst-case, deterministic localization bounds for all compatible
inner members at one fixed candidate outer hardware and rotor tuple.
The feasible numerical inverse execution remains an explicit gate; this
audit does not claim it was run. It also does not select the seven outer
hardware variables or the rotors, certify a full-record residual for an
arbitrary projected-feature solution, or claim global uniqueness. The
complete cover establishes the larger-angle inner contraction uniformly
over the stated domain.
