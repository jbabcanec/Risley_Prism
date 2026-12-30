> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_CELL_PIPELINE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the bounded generic cofactor composition

September 27, 2026. The subject is
`risley_lattice/cofactor_cell_pipeline_2026_09_27.py`. This audit uses only
abstract generic DAGs and exact algebra. It constructs no actual optical
source and evaluates no optical state, observation, expression or contractor.
The prior source/compiler audits and frozen files are unchanged.

## Soundness boundary

The rational proposal is untrusted for whole-cell exclusion. The midpoint
coefficient enclosure need not be exact, and the proposal point need not
represent other points of the source box. The implementation uses only the
proposed five augmented row indices in its final stage. It recompiles the
actual immutable source DAG with the caller's actual ordered rows, targets,
allowances, affine box and threshold, and runs the generic whole-box verifier
and outward arithmetic. Only a strictly positive final signed-surplus lower
bound authorizes exclusion. Proposal margin, LP optimality and other proposal
metadata do not appear in that decision.

The supplied proposal must be an exact point inside the actual input box;
missing/extra coordinates, interval-valued proposal coordinates and points
outside that box are rejected. Complete replay binds the original source,
input box, observation-to-row association, target and allowance vectors,
affine box, profile threshold, proposal point and arithmetic/resource settings.
The original source domain nodes remain present through the underlying
cofactor compiler. Resource failure in the final stage cannot inherit a
positive pointwise proposal verdict.

The numerical point proposal and final whole-box stage are generic only.
The API explicitly claims neither optical-source binding nor physical
existence. An inconclusive result is not feasibility. Its single selected
support and one bounded attempt do not supply exhaustive support coverage,
fair subdivision or a global convergence theorem.

## Targeted adversarial controls

One abstract row is F(q,z)=q with target 1 and zero allowance on q in [0,1].
The proposal at q=0 has a strict exact separator. The full interval contains
the exact fit q=1, and the final signed lower bound is zero, so the pipeline
correctly retains it.

A stronger rounding control uses

    F(z)=sqrt(2)+(sqrt(18)/3)*z0,  z0=-1,

with other affine coordinates fixed at zero, target zero and no allowance.
The exact fiber is feasible because sqrt(18)/3=sqrt(2). At 32 fractional bits,
independently outward-enclosed coefficient expressions have unequal rational
midpoints. The surrogate therefore has a strictly positive exact LP lower
bound of 1/4294967296. Fresh enclosure of the actual cofactor expression spans zero and
correctly refuses exclusion. This demonstrates why even a rigorously solved
proposal LP is insufficient to certify the original source cell.

An injected proposal carrying a fabricated positive margin and an explicit
claimed cell exclusion is tested on F(q,z)=q*z0, q in [-2,2], with z0=0
available throughout the affine box and target zero. The implementation
consumes only its support indices. The actual expression remains unresolved,
so this deliberately untrusted proposal cannot authorize false exclusion.

The September 17 abstract five-row family also verifies the padding change.
Its natural proposal q=0 has a four-row circuit. Padding with the unused
observational row recovers the full five-row identity C=1 and a whole-interval
surplus lower bound 1/4. Prior-only padding remains a valid pointwise proposal but
does not exclude the whole interval. This is a useful choice for this family,
not a dominance theorem for observational padding.

Additional controls reject foreign target, allowance, nonlinear box, affine
box, row association, threshold, proposal point and required precision;
reject a fabricated final certificate with no whole-cell evaluation; and
retain the box when final polynomial compilation exhausts its budget.

The companion control and source-hashed report are
`experiments/cofactor_cell_pipeline_independent_audit_2026_09_27.py` and
`experiments/results/universal_attack_2026_09_27/cofactor_cell_pipeline_independent_audit.json`.
All 27 independent checks pass. No whole-cell soundness issue was found.
These controls establish no optical
performance, angle range, physical reconstruction or all-case runtime.
