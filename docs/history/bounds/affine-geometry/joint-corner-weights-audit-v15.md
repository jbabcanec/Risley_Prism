> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/JOINT_CORNER_WEIGHTS_INDEPENDENT_AUDIT_V15_2026_09_27.md)

# Independent audit of joint row weights and corner slopes

September 27, 2026. Mathematical/source review of the v15 joint selector,
with independent exact generic controls. No optical state, observation,
matrix, forward map, expression or derivative box was evaluated. Frozen
v1–v14 are unchanged.

**Verdict:** the signed interval algebra, exact proposal reconstruction and
conditional full-record bound are sound. One zero-scale proof sentence was
corrected by the author before this report: the norm constraints do not
force the scaled slopes to vanish at `t=0`. No code change was necessary.

For nonnegative split weights `u+`, `u-`, the lower scaled gradient is
`sum(u+ Glo-u- Ghi)` and its upper endpoint reverses those endpoints.
The four signed-displacement products yield the exact rectangular support
minimum. Moving terms left gives the implemented error row
`e+v_i delta-delta sum(u+ G_endpoint-u- G_other)<=0`. The corner base and
half-second lower bound similarly uses `u+ (Vlo+Qlo)-u- (Vhi+Qhi)`.
Negative row weights therefore cannot reuse positive-weight endpoints.

The common slope and source terms retain the v14 signs. The `L1` weight
constraint is `sum(u+ +u-)<=t`, hence the recovered signed row combination
has norm at most one and is bounded above by the full residual sup norm.
The six wedge-norm, four source-norm, one weight, 192 endpoint and sixteen
corner inequalities total 219. Two residual rows give 59 variables. The
objective contains `rho+E` once; the row jets remain raw residual jets.

At `t=0`, the nonnegative weights must vanish, but the scaled slopes can
be nonzero because `(8/3)D(v)<=1`. Each displacement interval contains
zero, so the error bounds imply `e<=0`. Interpolating the affine source
corners at the inner anchor yields `z+v.anchor_inner<=0`, and the LP
objective is at most `-(rho+E)`. An explicit nonzero-slope feasible
zero-scale point is checked independently. Thus the corrected argument
excludes positive certificates on that face without an invalid inference.

The distinct generic fixture has two polynomial rows, a nonzero anchor,
unequal intervals, a singleton wedge, uncertain gradients, signed
quadratic remainders and all thirteen outer coordinates active. It is
completed by 32 generic sign rows realizing the declared inverse modulus.
The anchor residual and outer variation have independent exact bounds.
For three different positive/negative row combinations, 240 independently
enumerated interval endpoint extrema agree with the reconstruction. At
2,187 full-domain points, the plane lies below the combined residual, the
combination lies below the 34-row sup norm, and the returned global lower
bound also lies below that norm.

Every reconstructed point satisfies all exact LP inequalities and variable
bounds. Another feasible point deliberately overlaps positive and negative
split weights on each row. Its more conservative interval LP bound is
dominated by fresh net-weight reconstruction, as expected. The algorithm
does not need to trust an optimizer's split representation.

Mock numerical proposals test a fabricated huge intercept/objective,
excessive weight norm, a failure status with usable entries, wrong vector
length, NaNs and absent values. Only normalized rational weights and
slopes enter the certificate. All intercepts and feedback consequences are
reconstructed. Unusable proposals return a verified zero combination.
Corrupted row order, actual corner enclosures and Boolean aliases are
rejected by replay. No exact optimizer optimality or completeness claim is
made or inferred from these controls.

Rowwise interval addition can lose cancellation across residual rows.
An actual source compiler may verify the combined original expression more
tightly, but this selector does not itself prove such optical bounds.
Enclosure provenance, anchor/sign/transport hypotheses, physical existence
and unconditional optical exclusion remain explicitly unverified.

Evidence: `experiments/joint_corner_weights_independent_audit_v15_2026_09_27.py`
and `experiments/results/universal_attack_2026_09_27/joint_corner_weights_independent_audit_v15.json`.
The report binds the corrected author note, current author module/control/
report, this independent audit and the frozen perspective/feedback modules.
