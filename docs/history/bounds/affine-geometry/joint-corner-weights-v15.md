> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/JOINT_CORNER_WEIGHTS_V15_2026_09_27.md)

# Joint row weights and common slopes from sixteen affine corners

This is generic certificate algebra, with no optical evaluations or instantiated
observations. It extends the frozen v14 common-slope perspective by selecting
signed residual rows at the same time. All original18 coordinates remain;
the anchor inverse and transport hypotheses are conditional. Numerical LP
success is never accepted as evidence.

## Bound and exact formulation

Let raw scalar residual rows be r_j=F_j-y_j. A fixed rational vector lambda
with sum|lambda_j|<=1 satisfies sum lambda_j r_j<=||F-y||_infinity.
The selected rows can be a subset of the full record. All row jets refer to
the same original box, common wedge anchor, and16 canonical corners in
(distance,gap,source_x,source_y). For each corner the caller supplies a
base interval V, three wedge-gradient intervals G and half-second remainder
interval Q. Signed interval sums give sound enclosures for the combined row.
They generally lose shared dependencies; their provenance remains a premise.

Write a for five common wedge/source slopes, c for the minimum of the16
verified intercepts, B=rho+E, alpha=8/3, and w=d0*sign_margin/50. The v12
dual norm is D(a)=max(max_i|a_Ai|/w,|a_px|+|a_py|). The v14 perspective
uses t>0, v=t*a, z=t*c, t+alpha D(v)<=1 and objective
z+v.anchor_inner-(1-t)B. It is a lower bound on the full residual norm.

For joint row selection introduce u+ and u- with u>=0 and
sum(u+ +u-)<=t. Then lambda=(u+-u-)/t. For each corner and wedge
coordinate, an error variable e is bounded above by all four products
delta*(G_scaled_endpoint-v_i), where delta ranges over the displacement
endpoints. The scaled gradient lower endpoint is
sum(u+*G_lower-u-*G_upper); the upper endpoint reverses endpoints.
The corner inequality is

    z+v_A.anchor_A+v_p.corner_p <=
       sum(u+*(V_lower+Q_lower)-u-*(V_upper+Q_upper))+sum(e).

Everything is linear. For m selected rows there are55+2m variables and219
inequalities, together with nonnegative-weight and0<=t<=1 variable bounds.
At t=0 the weight constraint forces u=0, but the norm inequalities still
allow nonzero v. Each displacement interval contains0, so the error
inequalities imply e<=min_delta(-v_i*delta)<=0. Convex interpolation of
the source corners at the source anchor then gives z+v.anchor_inner<=0.
The objective is at most-B<=0. A positive certificate must have t>0.

The optimizer supplies only lambda and a. They are rationalized; if the
rounded L1 norm exceeds1, all weights are rescaled by that norm. All16
enclosures, intercepts, scale and feedback bounds are then freshly
reconstructed in exact rational arithmetic. Solver objective, intercept,
status and claimed optimality play no role. Failure returns a verified
zero proposal. Typed digests bind the original domain, ordered row IDs and
every enclosure. The certificate does not assert optical source binding,
enclosure provenance, anchor premises, physical existence or optimality.

This is the classical perspective transform with signed-variable splitting,
not a new general optimization theorem. It follows the repository's earlier
Sept17 regional signed-row certificates and Sept27 cofactor proposal/replay
pipeline. The addition is the joint selection of row weights and the same
five slopes across all16 affine corners, followed by an independently
reconstructible payload for the original combined expression.

## Generic controls and final source gate

The first fixture has all13 outer coordinates active in two opposite affine
rows. A34-row abstract record is completed by32 sign rows realizing exactly
the weighted inverse norm. One selected unit row gives499/65536; joint
weights(1/2,1/2) give1013/65536. The actual combined row is1/64; the remaining
11/65536 loss is explicitly retained rowwise interval dependency.

The second fixture uses h²+p+1 and h²+p-1, h in[-1,1],p in[-5,5]. The same
32-row generic stable block supplies the inverse premise, with anchor
residual1 and outer variation1. Weights(1/2,-1/2) give a rowwise lower1/2;
the actual combined expression is identically1. The LP discovers those
weights. An independent source-bound checker may recover the full1 by exact
collection, while preserving a complete factored variant as a fallback.

The payload has only ordered row_ids, rational row_weights and five rational
common_slopes. Actual optical application must bind those IDs to original
residual outputs and uninstantiated formal targets, compile the proposed
combined original expression, and verify all16 corners on the original
domain. Point surrogates, arbitrary matrices, guessed jets or these generic
fixtures cannot establish an optical exclusion. Such numerical optical
execution has not occurred here. Noise must be applied once by the final
record-compatible gate, not subtracted separately from every row jet.
