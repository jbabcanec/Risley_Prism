> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESIDUAL_MINORANT_SOURCE_AUDIT_V13_2026_09_27.md)

# Source audit of the physical residual-minorant adapter

September 27, 2026. Independent read-only review of
`seven_degree_residual_minorant_v13_2026_09_27.py` and its proof note,
against the frozen v9 coefficient compiler and v12 profile-feedback kernel.
No optical compiler, numerical wrapper, state, target, expression or
derivative evaluation was run during this review. Generic partial-Taylor
arithmetic is audited separately by the parent task.

**No substantive source-binding or mathematical defect was found.**

The frozen coefficient compiler reconstructs the recognized original
canonical constraints, source priors, sample grid and output indices.
The new adapter invokes that compiler afresh and translates every node,
including inactive original square roots and reciprocals. It replaces only
the three tangent wedge inputs by A/sqrt(1-A^2). The source-to-new-node map
is recorded; all other nonlinear inputs survive, and all four affine
coordinates are explicitly reintroduced in their original d/gap/source-X/
source-Y order. There are five physical inner inputs and thirteen outer
chart inputs; no prism permutation or hidden hardware calibration occurs.

The sine chart checks are correct. Its cap31/250 contains sin7degrees and
has radicand lower61539/62500. The inequality65*(31/250)^2<1 puts its image
strictly inside the old tangent cap1/8. The signed-squaring predicate handles
the positive, negative and opposite-sign cases without reversing an
inequality incorrectly. Empty chart intersection is checked at compilation;
the numerical input gate checks the ENTIRE sine interval against the
original narrowed tangent interval. Native degree membership and portions
outside the declared source intersection remain unproved, as advertised.

Each selected residual row is associated with the actual sample/axis and
source output index. Distinct row keys, rational weights with l1 sum<=1,
and exact target/allowance maps are bound by fresh replay. The compiler
accepts no numerical data and creates formal target symbols only. Tuple-key
type checks prevent Boolean/integer aliases in row mappings. All four
affine terms are reconstructed before the combined signed residual is
formed, so shared source/hardware algebra remains in the same expression.

For rowwise compatible data, the correct signed bound is
sum(lambda_r*(F_r-Y_r))<=sum(abs(lambda_r)*eta_r). Independently, the raw
full-record sup residual dominates that signed combination because the
weight l1 sum is at most one. The adapter uses the weighted allowance only
for its selected-row incompatibility test. It passes the RAW affine minorant
to v12 feedback with no second noise subtraction or invented model error.
The uniform feedback allowance must dominate each selected row allowance.
RMS bounds are not silently interpreted as per-row sup bounds.

The partial theorem's base fixes only the five inner coordinates; all outer
intervals remain. Its final minorant applies on the entire supplied input
product. The adapter checks exact equality of that inner box, all thirteen
ordered outer intervals and the inner anchor with the feedback context.
Anchor distance is checked against the distance component of the supplied
outer anchor. Thus a certificate for a smaller inner box cannot replay as
one for an unchanged larger context. As with any cell certificate, changing
both input and context defines a different domain; no full-prior coverage
or permission to discard omitted cells follows.

The v12 combination is sound only with its remaining external premises:
the anchor's seven-degree/sign-design condition, the full-record anchor
residual for the same data, and uniform outer transport in the correct
transformed coordinates. Those premises are not proved by matching a
source tag or by this minorant. The returned fields
`full_feedback_premises_verified=False` and
`unconditional_optical_exclusion_proved=False` preserve this distinction.
Original added source restrictions remain restrictions on the physical
subset; the formula's larger-domain lower bound is safe but does not
establish existence or satisfaction of those restrictions.

Numerical optical certification and composed feedback are implemented
interfaces reviewed here, not executed successes. The author note correctly
leaves useful remainder size, actual cell exclusion, practical global
coverage and blind full18 recovery open.
