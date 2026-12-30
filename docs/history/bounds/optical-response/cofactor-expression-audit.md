> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_EXPRESSION_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of correlated cofactor expression compilation

Date: 2026-09-27. Reviewed source:
`risley_lattice/cofactor_expression_2026_09_27.py`; author proof:
`COFACTOR_EXPRESSION_2026_09_27.md`.

The compiler's exact collection, source-domain preservation and strict
exclusion semantics are sound on the inspected scope. The independent
control passes 38 checks using generic arithmetic expressions and abstract
affine bands. No optical DAG, point, record or contractor is evaluated.

## Algebra and resource fallback

The selected ordered five-row matrix uses the correct cofactors
`v_r=(-1)^r det(B without row r)`. Expansion in the final column gives
`C=det[B,b]=sum v_r b_r`; any compatible bands imply `|C|<=sum e_r|v_r|`.
The two orientations are both retained, so changing support order does not
silently lose a valid exclusion. Strict positivity is required. Rank below
four gives the valid vacuous zero cofactor vector, not feasibility.

Sparse polynomial collection expands only addition, negation, products,
squares and rational constants. Other exact DAG nodes remain atoms, indexed
by their actual source node identity. Multiplication sorts repeated atom
indices; equal monomials collect with exact rational coefficients. The whole
sum defining C is collected before it is emitted. These are polynomial-ring
identities and therefore hold for every joint assignment of the atoms in
the original domain, including dependent square-root or reciprocal atoms.
No identity between distinct opaque atoms is assumed.

When source expansion reaches its local term, degree or coefficient cap,
the original exact source node becomes an atom. This loses potential
cancellation but does not truncate or approximate the expression. Global
operation exhaustion, determinant/final-polynomial limits and emitted-node
limits return no usable program. The fallback's source node is retained
with its original exact semantics. The emitter's balanced sums and repeated
squares preserve the collected polynomial without new divisions or roots.

The original DAG is an unchanged prefix and all original outputs remain.
Therefore even a source reciprocal or root canceled from C is evaluated
before the cofactor outputs. Independent regressions show that both a
canceled `1/x` at x=0 and a canceled `sqrt(-1)` remain unresolved, although
the collected formal C is exactly one. This prevents algebraic collection
from extending the original domain silently.

## Data, priors, and scope

Identity-prior rows use precisely the supplied box midpoints and radii.
The threshold is added only to optical band radii. Singleton prior widths
remain zero without division. Selected all-optical zero-rank rows yield
zero surpluses; augmenting a contradictory zero optical row with all four
identity rows yields its genuine one-row contradiction.

Formal-data compilation appends symbolic target and allowance inputs without
instantiating their numerical values. Concrete negative allowances are
rejected. Numerical formal-data use refuses any allowance interval whose
lower endpoint is negative before evaluating arithmetic. The resulting
positive gate is uniform over the supplied combined source/data box, and
does not imply that those generic data are an optical observation.

Replay reconstructs against actual source, ordered coefficient-row mapping,
targets, allowances, native box, ordered support, threshold and mode. Full
canonical comparison rejects re-hashed modified polynomials and false
source/feasibility claims. Evaluation additionally rebinds the actual input
box and expected precision. Unresolved compilation, domain failure or a
nonpositive surplus is never a feasible-point verdict.

## A separate shared-root correlation fixture

The independent audit introduces a reusable nonlinear fixture, distinct
from the September 17 polynomial example. Let

```
u=sqrt(1+x^2),             x in [-1,1],
mu=(125,17/2,0,0),         Z=the complete native affine box.
```

Take four affine rows `A_i=unit_i`, centers `b_i=mu_i+u`, and a fifth row
`A_5=(u,u,u,u)` with center `b_5=u*sum(mu)+4u^2+1`. All five allowances
are zero. Targets are generic zeros and source intercepts are -b_i.
The compiler keeps the square root as one shared opaque atom. Independently,

```
v=(-u,-u,-u,-u,1),
C=b_5-u*sum_(i=1..4)b_i=1.
```

Thus its entire-box surplus is exactly one. The same full-box inequality
also excludes at a positive common allowance 1/10; no root sign or inverse
is used in cancellation. Odd support permutation exchanges the two surplus
orientations.

Independent coefficient intervals admit a zero-residual explanation:
choose `z=mu+(1,1,1,1)`, all four identity rows unchanged, the first centers
at mu_i+1, fifth center 277/2, and all four fifth-row coefficients equal
277/275. This coefficient lies between 1 and sqrt(2), and
`(277/275)*sum(z)=277/2`. Every chosen coefficient belongs to its separate
interval, but they do not correspond to one shared u. The exact independent
coefficient LP indeed returns lower zero, while the correlated cofactor
returns positive surplus one. This demonstrates the retained correlation
on an abstract family; it is not an optical performance claim.

The source-atom fallback is separately checked at an exact rational point,
and term/work/node failures expose no partial DAG. The report also binds
rejected target, support-order, threshold, input-box and self-hashed metadata
corruptions.

Control: `experiments/cofactor_expression_independent_audit_2026_09_27.py`.
Source-hashed report:
`experiments/results/universal_attack_2026_09_27/cofactor_expression_independent_audit.json`.
Selected support completeness, actual optical source agreement, useful
regional margins and physical reconstruction remain separate obligations.
