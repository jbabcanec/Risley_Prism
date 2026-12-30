> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CORNER_PROFILE_PERSPECTIVE_INDEPENDENT_AUDIT_V14_2026_09_27.md)

# Independent audit of the common-corner-slope selector

September 27, 2026. Source and mathematical review of
`corner_profile_perspective_v14_2026_09_27.py` and its author note, with
distinct generic controls. No optical evaluation, observation, state,
derivative box or record was created. Frozen v1–v13 are unchanged.

**Verdict:** no correctness defect found. The implementation returns a
conditional lower bound from declared corner enclosures and anchor
hypotheses. It does not verify their optical provenance or prove optimizer
completeness.

The four endpoint products are the exact minimum of each bilinear
gradient-error term on its rectangle. Taking the minimum of the sixteen
corner intercepts is valid because every corner uses the same five slopes.
Joint affinity in distance, gap and the two sources then interpolates the
inequality throughout the original four-coordinate box. The single
directional half-second remainder is charged once. Neither the common
wedge anchor nor the sources are assumed to be zero.

The dual norm is `max(max |a_Ai|/w, |a_px|+|a_py|)`: the source sum is
essential because the primal source displacement uses its infinity norm.
The six wedge and four source inequalities represent this dual constraint
exactly. The 192 endpoint inequalities and sixteen corner inequalities give
218 rows in 55 variables. The objective includes `rho+E` once and remains
a raw-residual bound; no measurement allowance is subtracted again.

For positive scale `t`, exact reconstruction sets `a=v/t` and `c=z/t`.
The constraint implies `1/t-1 >= (8/3) D(a)`. Since the residual and
`rho+E` are nonnegative, the perspective consequence is valid. Saturating
the constraint loses no **positive** lower bound for the recovered slopes.
This is the appropriate limited optimization claim. At `t=0`, zero belongs
to every anchor-centered displacement interval, and affine interpolation
of the source corners gives `z+v.x0<=0`. Thus the closed LP has no spurious
positive certificate at zero scale. The public certificate rejects that
division.

The new controls use a different polynomial family with a nonzero anchor,
unequal wedge/source/geometry intervals, a singleton third wedge,
source-dependent wedge gradients, and signed quadratic remainders. All
eleven remaining outer coordinates enter the polynomial. Independent
endpoint calculations and 2,187 exact whole-product comparisons verify the
minorant. A separate exact midpoint calculation verifies joint sixteen-
corner interpolation. This tests nonlinear remainder and corner algebra,
not an optical response or a new physical inverse premise.

The exact reconstructed LP point, unsaturated scales, and a feasible
zero-scale closure point are checked directly. A mocked numerical proposal
with an enormous false intercept cannot affect the certificate: only its
slopes are retained and the intercept is reconstructed. A solver exception
falls back to freshly verified zero slopes. Corrupted intercepts, source
contexts, corner data, Boolean aliases and missing gradient coordinates
are rejected.

The source context deliberately permits an anchor outside the outer cell,
as in the frozen v12 transport theorem; the actual anchor/sign/transport
conditions remain separate obligations. The selector does not certify
native hardware membership, affine source provenance or actual corner jets.
Its exact algebra can be sound while an externally supplied physical
premise is unproved. The relevant flags remain false throughout.

Evidence: `experiments/corner_profile_perspective_independent_audit_v14_2026_09_27.py`
and `experiments/results/universal_attack_2026_09_27/corner_profile_perspective_independent_audit_v14.json`.
The report binds the current author source, note, control and report, this
audit, and the frozen feedback/context dependencies.
