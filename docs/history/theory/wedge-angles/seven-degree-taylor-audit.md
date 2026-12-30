> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_TAYLOR_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the original-coefficient Taylor gate

September 27, 2026. Scope: `seven_degree_coefficients_2026_09_27.py`,
`cofactor_taylor_2026_09_27.py` and `seven_degree_cofactor_taylor_2026_09_27.py`,
with read-through of their generic smooth-DAG dependency. No optical point,
record, coefficient enclosure, derivative enclosure, contractor or inverse
was evaluated. Generic arithmetic tests and symbolic actual-source tests
are separate; numerical optical entrypoints are patched to raise.

The audit found one exact replay-contract issue, now corrected. The original
coefficient verifier and optical Taylor adapter compared Python object values
without a canonical comparison. Changing a declaration flag from `True` to
integer `1`, leaving the stored fingerprint untouched, could pass that test.
This was not a demonstrated conversion of nonexclusion into exclusion, but
it contradicted the stated exact metadata binding. The authors added a
canonical comparison, including DAG-aware handling. Independent regression
checks now reject these aliases in both source declarations. The numerical
optical enclosure replay also has the same canonical comparison, reviewed
from source only.

## Generic Taylor exclusion

The selected outputs are the collected scalar cofactor combination C and
its five signed cofactors. Their absolute-value error expression is not
differentiated. Once every selected output has a sound whole-box interval,

    Eupper=sum_i e_i max(|v_i.lower|,|v_i.upper|)

is a valid error upper bound. Either strict `C.lower-Eupper>0` or
`-C.upper-Eupper>0` is the appropriate necessary-condition exclusion.
Optical radii include the caller's deterministic allowance and threshold;
native-prior radii are unchanged halfwidths. Rank degeneracy and equality
need no division or exceptional acceptance rule.

The generic source is freshly reconstructed against the actual rows, data,
affine intervals and ordered support. Every varying original input is in
the Taylor coordinate list. Formal targets and allowances must be exact
singletons, with nonnegative allowances; an interval allowance cannot be
quietly omitted from the remainder. The complete source prefix still gets
value/domain validation, including unused or algebraically canceled nodes.
Derivative work visits only ancestors of C and the cofactors. Thus an unused
sqrt(y^2) can remain in the value domain while an active zero square-root
argument refuses a smooth derivative certificate. An unused reciprocal
whose denominator contains zero still refuses the whole source.

The independent generic fixture is

    f(x)=41/20-sqrt(1+x)-sqrt(1-x), x in[-1/4,1/4].

Its exact minimum is1/20, while ordinary separate radical intervals cross
zero. With four identity affine rows and this residual as the fifth row,
allowance1/100, the natural collected cofactor enclosure is unresolved and
the actual Taylor gate excludes. Allowance1/20 retains the exact center
boundary. Additional checks reject changes to caller precision, center,
affine box, row order, ordered support and a forged reported Taylor range.
No optical model is attached to this fixture.

## Original coefficient and source binding

The compiler first requires the full canonical reduced equations and guards,
physical variable order, native binary glass/prior descriptors, exact k/20
clock and actual output associations. It reconstructs operations from a
fresh canonical graph, so mutable diagnostic operations are not authority.
The fourteen nonlinear input bounds are the actual source box intersected
with the proved rational seven-degree box. Nothing outside that intersection
is excluded. All four native affine intervals stay free, even when the
source narrows or fixes one of them; this is a sound outer fiber for exclusion.
Added source restrictions remain obligations and enter the source fingerprint.

The raw exit reconstruction uses

    R2=Q^2+V^2, L=Q*x+V*B, E=sqrt(R2-L^2),
    u=(Q*L-V*E)/R2, t=(V*L+Q*E)/R2.

The seven-degree source proof supplies strict original roots and denominators.
Its unscaled radicand lower bound follows from R2>=1; the transfer denominator
bound is `(1/20)*(25/32)=5/128`. Every actual sqrt and reciprocal argument has
a node binding. These are theorem metadata, not silently substituted values
in the generic arithmetic. No min/max floor occurs in the coefficient DAG.

For every row of a two-sample source, the independent polynomial check obtains

    Y=(6*b_axis*K+3*H)+d_W*T3+gap*J+source_axis*K,

with the other source coefficient zero. This checks the affine split against
the original output polynomial rather than substituting any geometry/source
value. The source tests also cover a singleton distance restriction, an
additional affine restriction, malformed input containment, self-hashed guard
corruption, sparse reordered rows, unchanged native-prior bands, and source
mutation after coefficient construction but before the cofactor gate returns.

## Numerical optical call chain and limits

Source inspection confirms the intended future numerical sequence: replay
the actual compiled source and caller context; validate all fourteen actual
input intervals; bind caller targets and nonnegative allowances; validate
any exact center inside the same input cell; run the generic gate; then
check the original source fingerprint again. Actual derivative-domain floors
are not passed as overrides to the generic evaluator. Sparse selected rows
retain their source output indices and appended prior indices. A changed
profile threshold or all-row request cannot reuse a sparse certificate.

These numerical optical wrappers were not executed. Consequently this audit
does not claim useful optical interval widths, an observed optical exclusion,
physical existence, a feasible upper witness, native-angle membership,
whole-prior coverage or inverse recovery. The author reports separately
exercise full200 symbolic compilation; this independent control uses the
smaller actual source to test binding and adversarial replay without repeating
that large compilation.

The reproducible control is
`experiments/seven_degree_taylor_independent_audit_2026_09_27.py`, with report
`experiments/results/universal_attack_2026_09_27/seven_degree_taylor_independent_audit.json`.
It binds the final audited sources and notes by SHA256. No frozen v1-v8 file
or living research log was edited.
