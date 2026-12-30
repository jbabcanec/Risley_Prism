> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_COVARIANCE_CERTIFICATE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the generic covariance certificate

No correctness defect was found in the module, proof or caller binding.
All new numerical controls use explicitly generic expression DAGs; no
optical source, state, record, coefficient or derivative box is evaluated.
The author report currently contains 57 checks. This audit adds a distinct
nonpolynomial fixture and adversarial normalization/congruence cases.

The weighted definitions consistently use the same positive rational weights
summing to one. Clearing the source denominator gives
B_lambda=mu*M-lambda*a*b^T=mu*A_lambda. The shifted symmetric matrix is
sym(B_lambda)-m*mu*I, so division by the separately positive mu proves the
claimed original Euclidean margin. The subtraction occurs BEFORE applying
the fixed nonsingular rational congruence P. The module checks det(P)!=0;
there is no hidden state-dependent metric or coordinate scaling of m.

Three strictly positive leading principal minors certify positive
definiteness by Sylvester's criterion. Both lambda endpoints are required.
At fixed inputs the original matrices are affine in lambda, so their
symmetric lower bounds extend by convexity to all clipping transitions.
The optional norm polynomial is L^2*mu^2-sum B_ij^2, using the entire
nonsymmetric B. Its nonnegative lower endpoint and positive mu imply a
Frobenius, hence operator, upper bound. Convexity of the norm extends this
bound between endpoints. Equality is appropriate for this upper test and
is deliberately inappropriate for the strict minor tests.

The independent fixture has six shifted paired design rows, unequal sample
weights, a nonsymmetric response matrix, and a common nonpolynomial source
gain sqrt(4+x^2)+y^2. A direct weighted-matrix derivation independently
reconstructs all six collected minors and both norm-surplus polynomials,
including the shared radical atom. Exact rational matrix comparisons prove
the intended m=1,L=4 bounds throughout the larger gain range [2,17/8].
The actual generic certificate passes on x in[-1/8,1/8], y in[-1/16,1/16].
Both inputs appear in the Taylor remainder, and an unused absolute-value
seam remains value-defined without being differentiated.

On the broader x in[-1/2,1/2], y in[-1/4,1/4] box, the same implementation
returns unresolved because its determinant interval is too wide, despite
the direct matrix proof of positivity. This is a useful scope check: the
kernel is sound but is not a complete test for smooth positive matrices.
It makes no practical optical enclosure-width claim.

An adversarial constant example uses A=diag(1/100,1,2), requested m=1/10,
and P=diag(10,1,1). Incorrectly subtracting m after congruence would hide the
weak direction. The implementation instead returns a negative first minor
and refuses the lower claim. Another example has nonunit mu=3 and exact
zero norm surplus for A=diag(1,2,2), L=3; the valid upper bound and rational
contraction constants are handled correctly.

The unchanged source DAG prefix and every original output are retained.
Full value-domain validation precedes selected smooth differentiation; an
unused reciprocal crossing zero makes the whole matrix certificate
unresolved. Source polynomial fallback is inherited from the previously
audited exact collector and preserves its original subtree, without
reciprocal cancellation or radical branch assumptions. No analytical
optical guard metadata is used to override numerical arithmetic.

Replay rebuilds the actual source and ordered sample association, weights,
margin, upper bound, congruence, cell and center. It recomputes the generic
Taylor proof. Changed samples, weights, matrix scaling, inputs, precision,
minor intervals, contraction factors and semantic flags are rejected;
Boolean/integer aliases are rejected by canonical hashes. Resource failures
yield no lower certificate or contraction. The accepted-structure/per-pass
limits retain the frozen backend's scope and are not universal run-time
or temporary-integer-size limits.

The resulting flags certify generic matrix bounds only. The actual
source-eliminated Jacobian identity, positive source readout, fixed hardware
and design, and complete convex-domain coverage remain explicit adapter
obligations. A conditional projected-step factor is not proof of an optical
inverse, physical existence or full-record agreement. No such assertion is
introduced by the implementation.

Evidence is in
`experiments/source_covariance_certificate_independent_audit_2026_09_27.py`
and the corresponding source-hashed report under
`experiments/results/universal_attack_2026_09_27/`.
