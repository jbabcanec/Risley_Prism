> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COUPLED_ROTOR_PROFILE_INDEPENDENT_AUDIT_V20_2026_09_27.md)

# Independent audit of the coupled fixed-feature RMS profile

The source, proof and generic control in `coupled_rotor_profile_v20` were
reviewed independently. No correctness defect was found. No optical
observations, rotor values, numerical source expressions or physical states
were evaluated.

The construction represents each fixed signed-feature gain box by its exact
row interval because the retained products are nonnegative. All rows share
the same four-dimensional common-distance product polytope and two baseline
variables. Declared row bands act on the same fitted vector; they do not
introduce separate error copies.

The dual sign is correct: summing `C*x+G*B+A*F<=b` with nonnegative alpha and
exact `G^T alpha=0` yields row weights `lambda=A^T alpha` and support
`alpha*b+support_K(-C^T alpha)`. The sixteen-vertex residual support requires
no bounded-product coefficient cancellation. Baseline bounds are represented
as actual rows, so even bounded baselines are eliminated through the same
exact balance equation. The two original axis RMS supports are charged only
after forming this single lambda.

The completeness theorem is appropriately limited. The projection of a
finite polyhedron is a closed polyhedron. Adding the compact product of
the two noise balls preserves closedness. Strict separation and an
attaining ordinary LP dual then produce the stated family of certificates;
an empty linear polyhedron is handled by Farkas. Rational points in the
rational balance cone approximate a strict real witness. This proves
existence of an exact rational certificate for strict incompatibility of
the declared fixed rational relaxation. It proves neither optical
realizability of retained points nor completeness of the implemented
infinity-norm proposal LP. Boundary equality may remain undecided.

Distinct controls use four rows on two axes, nonzero baselines, signed
features, nontrivial gain intervals and original sample count eight.
Two duplicate-pair constraints give an exact excess profile `3/2` under
RMS allowances `(1/4,1/2)`. A rational primal witness attains that boundary;
dual witnesses exclude every tested strict lower threshold and preserve
the equality boundary. Separate-axis support is checked against an explicit
aligned-error vector attaining both noise supports simultaneously.

A separate vertex oracle enumerates gain corners and product/row endpoints
without using the module's dual formula. It checks the signed row range and
the residual product support for several nontrivial row-weight directions.
An exact feasible vector checks all proposal LP signs, epigraphs, baseline
equalities, normalization and bounds. Adversarial controls cover rounded
baseline repair on both axes, absent-axis baseline repair, fake optimizer
objectives/status, caps, bad declarations, primal/dual corruption and
original row/data/noise/product rebinding.

Source and coupling validity remain external hypotheses, expressly false
in the metadata. The rational primal checker proves only an upper bound for
this relaxation. Noise uses `eta+threshold` once; no additional noise charge
is added by the audit. All frozen earlier files and author files remain
unchanged.
