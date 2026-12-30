> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_SOURCE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent source audit for correlated cofactor gates

September 27, 2026. This note specifies the mathematical and source-binding
obligations for compiling selected cofactor certificates from the frozen
clipped optical extension. No optical record, parameter state, expression
value or contracted optical cell is used. The circuit theorem and native
identity-row augmentation are prior work in
`REGULAR_COUPLED_EXCLUSION_2026_09_17.md`; the new work concerns a source-bound
implementation that preserves cancellations before interval enclosure.

## Actual rows and exact exclusion implication

The source compiler retains the fourteen transformed nonlinear coordinates
`(h1,h2,h3,a1,a2,a3,p1,p2,p3,n1,n2,n3,b_x,b_y)` and the full native affine
box `Z=[50,200] x [2,15] x [-5,5] x [-5,5]` in order
`z=(d_W,gap,source_x,source_y)`. It supplies exact extension rows
`F_i(q,z)=beta_i(q)+A_i(q)z`, with the same unknown q for every row.

For caller-owned observed centers y_i, deterministic coordinate allowances
eta_i>=0 and a nonnegative profile-excess threshold t, define optical bands

```
B_i=A_i, b_i=y_i-beta_i, e_i=eta_i+t,
|B_i*z-b_i|<=e_i.
```

Append four native-prior rows, in coordinate order:

```
B_(m+j)=unit_j,
b_(m+j)=(125,17/2,0,0)_j,
e_(m+j)=(75,13/2,5,5)_j.
```

The profile threshold is added only to optical radii. Adding it to prior
radii changes the native hardware domain. The full native Z remains an
outer fiber if the attached source has additional affine restrictions;
those restrictions cannot invalidate an exclusion of the larger fiber.
Conversely, satisfying these bands does not establish those extra source
conditions, original transmission or native angular membership.

For an ordered support of exactly five distinct augmented row indices,
with local index r=0,...,4, set

```
v_r=(-1)^r det(B with local row r removed),
C=sum_r v_r*b_r=det[B,b],
E=sum_r e_r*abs(v_r),
G_plus=C-E, G_minus=-C-E.
```

The b column is last in the determinant convention. Laplace expansion gives
`v^T*B=0` identically. Every compatible z therefore obeys `|C|<=E`.
A sound strictly positive lower bound for either G_plus or G_minus on an
entire nonlinear input box excludes all compatible native affine points in
that box. Equality at zero is not exclusion. No determinant, cofactor norm
or source gain is divided out; zero and rank-deficient cases remain literal.
Odd permutation of the five rows changes C's sign and exchanges the two
gate orientations, while leaving E unchanged.

The support indices refer to the caller's ordered optical row list followed
by exactly these four priors. They must be rebound with row identities,
targets, allowances and threshold. A small selected support gives a sound
necessary inequality; failure to exclude gives no feasibility or completeness
claim. The September 17 all-support theorem uses identity augmentation to
represent smaller circuits and observational rank loss. A support selector
does not establish that all necessary supports were tested.

Universal-extension agreement includes the source's closed transmitted
branch. Data-dependent agreement additionally requires its declared root
floors. At evaluation time, the same targets and effective optical allowances
must prove `max_i(|y_i|+eta_i+t)<=R<165063/3125` for the required rows.
Prior rows do not enter that data cap. A changed threshold requires rebinding
the premise. The clipped chi diagnostic cannot prove physical agreement.
If a scalar gate is enclosed directly on the entire q box, its arithmetic
already covers that box; no extra coefficient or spatial allowance is added.

## Safe polynomial normalization of a correlated expression

The desired simplification collects the entire C expression before bounding
its terms. It may expand rational constants, addition, negation, multiplication
and integer squares as a polynomial in exact atoms. Source input nodes and
each opaque sqrt, min, max or reciprocal subtree can serve as distinct atoms.
Repeated identical source nodes must retain one atom so their cancellations
survive. Distinct atoms need not be independent in the actual map; treating
them formally simply limits which identities are discovered.

No domain-sensitive rewrite is needed or authorized by this normalization.
In particular, do not replace sqrt(x^2) by x, cancel x*reciprocal(x), select
a min/max branch from an unproved sign, or change a reciprocal denominator.
Atomizing an exact original subtree after an expansion cap is sound if the
fallback still references that original subtree. Dropping monomials after
a resource limit is unsound. Final determinant/collection cap exhaustion
must leave the result unresolved unless an exact conservative expression
fallback is retained. Resource handling is not an infeasibility proof.

Normalization must preserve the exact scalar function at every declared
input, not just at generic points or points away from a zero determinant.
The source DAG and each preserved opaque atom must remain bound to the
actual source program and its input domains. Shared formal target/allowance
inputs permit actual optical construction without instantiating a record;
numeric binding belongs to the separate, presently unexecuted optical API.

## A source-specific cancellation and its prior-row qualification

For each optical row,
`beta_i=6*b_axis*K_i+3*H_i`, with columns
`(T_i,J_i,K_i,0)` or `(T_i,J_i,0,K_i)`. If all five rows are optical,
cofactor annihilation of the source columns gives

```
C=sum_i v_i*y_i-3*sum_i v_i*H_i.
```

Both explicit beam-offset terms cancel. The remaining coefficients still
depend on the beam through the optics; this is not beam elimination.
If a source-prior identity row is present, the correct identity is instead

```
sum_optical v_i*K_x,i=-v_prior_source_x,
sum_optical v_i*K_y,i=-v_prior_source_y.
```

Consequently the explicit beam contribution to C is
`+6*b_x*v_prior_source_x+6*b_y*v_prior_source_y`, not zero. A control with
one optical row plus all four identity rows makes this distinction visible:
its cofactors are `(1,-T,-J,-K,0)` for an x row, so its surviving term is
`-6*b_x*K`. This is a useful exact regression against an overaggressive
source simplification.

## Completed independent implementation review

The actual source adapter `optical_cofactor_2026_09_27.py` and generic compiler
`cofactor_expression_2026_09_27.py` satisfy these obligations. Source replay
reconstructs the whole declaration and program from caller-owned graph,
row order, support, extension mode and threshold. The adapter checks the
source fingerprint again after compilation and after numerical enclosure.
Its numerical path validates the actual fourteen-coordinate input box and
the same targets, base allowances and threshold before evaluating the gate.
In data mode the compatible-output cap is checked before arithmetic. These
numerical optical paths were reviewed as source only; none was executed.

The generic normalizer expands only the permitted polynomial operations,
collects the complete C expression, and retains every original DAG node and
named output. Source cap fallback refers to the exact original node. Final
collection or operation exhaustion returns unresolved. In particular,
an unused original reciprocal at a zero denominator remains an unresolved
domain even when the final cofactor expression does not depend on it.

`experiments/cofactor_source_independent_audit_2026_09_27.py` passes 48
independent checks. Generic numerical controls cover the earlier abstract
family with input, square-root, clipping and reciprocal atoms; odd-row
orientation; an uncancelled target perturbation; domain retention; rank-zero
optical supports; recovery of a smaller inconsistent circuit by native
identity augmentation; threshold/prior separation; resource exhaustion;
and corrupted polynomial rejection. A free two-axis affine-row fixture
checks the beam-offset identities without any optical state.

Actual optical controls construct only uninstantiated symbolic source
programs. Both targets and allowances remain formal input names. Every
optical numerical entry point used by this path is patched to raise. The
controls verify the pure-optical beam cancellation and prior-row surviving
term, caller row/support/threshold and mode binding, all native affine
ranges, source-output/equation/prior mutation rejection, and unchanged source
fingerprint. The all-optical cancellation control additionally requires
nonzero cofactor polynomials and surviving formal target dependence, so
an identically rank-deficient expression cannot pass that test vacuously.

The report
`experiments/results/universal_attack_2026_09_27/cofactor_source_independent_audit.json`
binds both source modules, both new proof notes, the frozen arithmetic and
extension compiler, the September 17 theorem, and this audit/control. No
soundness issue remains from this review. Useful optical cell widths,
support coverage, execution cost and complete physical recovery remain
unproved; no new angle guarantee follows from this source audit.
