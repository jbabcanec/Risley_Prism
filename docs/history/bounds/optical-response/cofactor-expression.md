> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_EXPRESSION_2026_09_27.md)

# Correlated cofactor expressions collected before interval evaluation

Date: 2026-09-27. Implementation:
`risley_lattice/cofactor_expression_2026_09_27.py`. Controls are generic
algebraic expressions and abstract affine rows only. No optical record,
state, forward value, optical expression program or contractor was evaluated.

## Prior result and the implemented gap

`REGULAR_COUPLED_EXCLUSION_2026_09_17.md` already proves the complete
identity-augmented cofactor family, its deterministic band error and selected
whole-region exclusions. It already supplies the five-row example with exact
global residual 1/6 and surplus at least 1/4 at allowance 1/8. Those theorems
and that example are not new here. The new component compiles selected
cofactors from an actual generic arithmetic DAG while collecting exact
polynomial cancellations before interval enclosure. It connects the earlier
certificate mechanism to the frozen arbitrary-precision DAG evaluator.

The component preserves common nonlinear variables and all four affine
coordinates. It does not enumerate all circuits, provide an optical inverse,
prove useful optical interval widths or establish a new angle guarantee.
An independent-coefficient affine LP remains useful but can lose the shared
nonlinear identities that this compiled expression retains.

## Context and division-free inequality

The caller supplies an immutable source DAG with ordered named coefficient
rows `(beta_i,(A_i0,A_i1,A_i2,A_i3))`, targets y_i, nonnegative deterministic
allowances eta_i, a four-coordinate affine box Z, a nonnegative profile
threshold t, and five distinct ordered augmented row indices. An observation
row is the band

```
|A_i z - (y_i-beta_i)| <= eta_i+t.
```

Append four identity rows with centers `(lo_j+hi_j)/2` and radii
`(hi_j-lo_j)/2`. No threshold is added to these prior radii. This retains the
exact affine box, including singleton coordinates. The familiar native box
has centers `(125,17/2,0,0)` and radii `(75,13/2,5,5)`, but the generic API
accepts any four finite rational closed intervals.

For the ordered selected 5-by-4 matrix B, write

```
v_r = (-1)^r det(B with row r removed),   r=0,...,4,
C = sum_r v_r b_r,
E = sum_r e_r |v_r|.
```

Laplace expansion gives `v^T B=0` and `C=det[B,b]`, where b is the LAST
column. If z satisfies all five bands, then
`C=v^T(b-Bz)` and the triangle inequality yields `|C|<=E`. Therefore a
strictly positive lower bound for either `C-E` or `-C-E` excludes all
compatible z throughout the supplied nonlinear input box. There is no
division by a determinant or cofactor. Rank loss is retained: a selected
matrix of rank below four has v=0 and contributes only the vacuous zero
surpluses. Failure of this selected test is unresolved, never feasibility.

The full identity-augmented family is complete by the earlier theorem;
testing one chosen support is not a complete algorithm. A separator support
proposed at a point must be compiled and bounded on the whole source cell
before it can exclude that cell.

## Exact collection over DAG atoms

Each sparse polynomial maps a sorted tuple of source node indices, with
repetitions for powers, to an exact rational coefficient. Constant,
addition, negation, multiplication and square nodes are expanded using
ordinary polynomial identities. Input, square-root, reciprocal, minimum
and maximum nodes are opaque exact atoms identified by their actual node
indices. The source builder's existing structural sharing is retained;
distinct source nodes are not identified by an assumed physical relation.

All five 4-by-4 determinants are expanded and collected. The ENTIRE sum
`sum(v_r*b_r)` is then expanded and collected into one C polynomial before
any interval evaluation. This is essential: enclosing the five products
separately can discard the same cancellation the certificate is intended
to retain. Identically zero coefficients are removed exactly; constant and
identity factors remain exact. The error expression uses the collected
cofactor polynomials inside `max(v_r,-v_r)` and the exact band radii.

The emitter uses square nodes for repeated powers and balanced sums for
the collected terms. It introduces no new reciprocal or square root. It
does not simplify `x*reciprocal(x)` to one, replace `sqrt(x^2)` by x, select
a clipping branch, assume a cofactor sign, or remove a zero-rank stratum.
No rational-function cancellation or algebraic extension ideal is used.

The complete normalized original source DAG is an unchanged prefix of the
compiled DAG, and every original named output remains. Thus even source
nodes eliminated from the final C polynomial still execute. In particular,
`reciprocal(x)-reciprocal(x)` can cancel algebraically in C, but evaluation
at x=0 remains unresolved because the original reciprocal node is retained.
No canceled domain restriction is silently erased. On every point of the
original mathematical domain, exact polynomial induction proves that the
emitted expressions equal the intended cofactors and surpluses.

Source expansion is bounded separately from determinant collection. When
a source subexpression exceeds the source term, degree or coefficient-size
cap, its ORIGINAL exact node may be retained as an opaque atom. The ledger
identifies each fallback and reason. This reduces cancellation power but
does not approximate or truncate the expression. Exhaustion of the global
polynomial-operation budget, a determinant/final collection cap, or the
emitted-node cap returns unresolved with no partial DAG or polynomial
certificate. Logical caps do not claim a parsing-memory or wall-clock bound.

## Public API and formal data

```
compile_cofactor_program(dag,row_outputs,targets,allowances,affine_box,support,
    profile_threshold=0, formal_data=False,
    max_nodes=250000, max_terms=4096, max_source_terms=256,
    max_polynomial_operations=200000, max_rational_bits=16384,
    max_degree=64)
```

The arguments after support are keyword-only. The ready result contains
`dag`, the normalized `context`, settings, complete source/output bindings,
canonical cofactor/C/radius polynomials, fallback ledger and fingerprint.
The generated output names are `cofactor:v:0` through `cofactor:v:4`,
`cofactor:C`, `cofactor:E`, `cofactor:positive_surplus` and
`cofactor:negative_surplus`. Reserved-name collisions are rejected.

`formal_data=True` requires targets and allowances both be `None`. It
appends distinct symbolic inputs `cofactor:target:i` and
`cofactor:allowance:i` for every caller observation row. No numerical target
or allowance, including a zero placeholder, is instantiated. Their names
are returned in `context['formal_target_inputs']` and
`context['formal_allowance_inputs']`; the original source input names remain
first. The symbolic error radius is base allowance plus the exact caller
threshold. The declaration records the nonnegative allowance premise.

Formal compilation is therefore available for actual optical source-only
work without forming an optical record. Numerical use must bind its data
inputs and prove the relevant optical source/agreement conditions separately.
The generic evaluator checks every formal allowance input interval has a
nonnegative lower endpoint. If any crosses below zero, it retains the box
as unresolved before arithmetic evaluation. Generic interval data are
permitted: a positive gate then applies uniformly on the entire supplied
combined input/data box. This is not an interpretation of the data as an
actual optical observation.

`verify_cofactor_program` accepts the same caller context plus the returned
program. It reconstructs the compiler against the actual DAG, row order,
targets, allowances, affine box, support, mode and threshold, and compares
the entire canonical result. A self-consistent hash alone is insufficient.
The source DAG is itself structurally validated by the frozen arithmetic
module. Exact rationals, decimal strings and stored-binary float semantics
are inherited unchanged from that module; no enclosing decimal semantics
are invented.

`evaluate_cofactor_program` takes actual inputs and the same source/context,
optionally a compiled program, and replays the compiler before using the
frozen outward evaluator. It returns an excluded verdict only when at least
one signed-surplus lower endpoint is strictly positive. A ready enclosure
with no positive gate, an arithmetic domain failure, any resource failure,
or a failed formal allowance premise remains unresolved. The result never
claims feasible hardware or physical existence. Its verifier reconstructs
the complete evaluation against the actual caller inputs/context and can
enforce an expected precision. Every original source node still consumes
the evaluator's ordinary resource budget.

## Generic controls and what improved

The earlier five-row family on q in [-1,1] is

```
F=(d-125+sx, q*(d-125)+(g-17/2)+sx, sx, g-17/2+sy, sy),
y=(0,1,0,0,0),  eta_i=1/8.
```

The compiler obtains exactly `v=(-q,1,q-1,-1,1)` and `C=1`.
Outward interval evaluation gives a positive surplus enclosure `[1/4,3/4]`
over the whole q interval. The opposite orientation is retained as well.
Independent scalar determinants and left-kernel equations are checked at
five rational q values. Odd support permutation swaps the two orientations;
an uncanceled quadratic perturbation producing a zero lower boundary is
correctly retained.

For comparison, directly enclosing each source coefficient on [-1,1] and
feeding the resulting independent interval family to the exact affine LP
gives lower bound zero. There is an explicit zero-residual relaxed witness:
take z=(125,17/2,0,0), replace the second-row q coefficient by zero and its
intercept by -15/2. Both lie in their independent intervals, although they
do not arise together from the same q. The correlated cofactor exclusion
removes this false explanation. This is an exact abstract comparison, not
an optical performance result or a new theorem about the old family.

Additional controls use a shared nonlinear square-root/clipping atom,
direct shared source-column shifts, one observation plus all four prior
rows, selected rank deficiency, retained reciprocal domains, formal data
binding and nonnegative allowance gates, source atom fallback, every resource
cap, actual context changes and self-hashed certificate corruption. Direct
beam-column shifts cancel for five observation rows. They correctly survive
when a prior source row participates, so the all-observation cancellation
is not imposed on augmented supports.

The control `experiments/cofactor_expression_control_2026_09_27.py` passes
64 checks. Its report is
`experiments/results/universal_attack_2026_09_27/cofactor_expression_control.json`.
The report hashes this module, frozen arithmetic/LP dependencies, the earlier
cofactor theorem note, this proof note and the control. Optical construction,
evaluation and contractor entry points are patched to raise. Actual optical
support selection, useful whole-cell cancellation, subdivision coverage and
physical reconstruction remain separate obligations.
