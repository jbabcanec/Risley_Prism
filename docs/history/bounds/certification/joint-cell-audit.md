> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/JOINT_CELL_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit: joint cells, rotor support, and verified LP

The joint implementation preserves the compatible points of each supplied
cell under its stated proof-extension and input-bound obligations. The
independent control passes 67 checks, using exact toy equations and a symbolic
rotor-only projection. It does not contract the optical equations, construct
an optical observation or sampled rotor trajectory, or evaluate a forward or
inverse model.

The checked files are `joint_cell_2026_09_27.py`,
`verified_lp_contractor_2026_09_27.py`, and
`rotor_bernstein_2026_09_27.py`, together with their existing shared
contractor, rotor-port, LP and exact dual dependencies. Their exact hashes are
recorded by `experiments/joint_cell_independent_audit_2026_09_27.py` in
`experiments/results/constructive_turbo_2026_09_27/joint_cell_independent_audit.json`.

## The integration invariant

Write S(B) for the points of a supplied cell B satisfying all the supplied
graph constraints. Every pruning operation must either prove S(B) empty or
return B' contained in B with S(B) contained in B'. In particular, every
attached local constraint must be necessary for every compatible point in
the entire current cell. A sound certificate on one child does not authorize
using that constraint on its sibling or their hull.

This invariant is maintained as follows.

1. The polynomial network retains one coordinate for each shared variable
   across every constraint. It does not give hardware separate values at
   different samples. Finite interval contraction and skipped zero-containing
   divisions preserve compatible points.
2. Rotor sign children use closed weak signs. Their union covers the parent;
   they both include zero amplitude. The graph-to-rotor adapter checks the
   required exact rotor identities, scale, time grid and sign branch. Its
   phase and radius caps come from the current complete cell.
3. Each child network includes every base constraint and only its own proved
   local cuts. The optional LP is rebuilt from that exact child network and
   its current box. Cuts are discarded before taking a sibling hull; the LP
   normalization is also discarded and rebuilt for the next call.
4. Closed CID slices cover their parent, including common endpoints. Their
   survivor hull contains the union of all compatible survivors. A resource
   limit retains each unprocessed or unresolved branch. Exclusion of the
   parent requires exclusion of every covering branch.
5. A source graph fingerprint prevents the compiled network and old cuts
   being silently reused after changing the supplied graph.

Review also found a scheduling limitation: restarting every capped polynomial
pass at the first constraint could leave a decisive late constraint unvisited,
then stop merely because the box had not changed. The corrected driver rotates
base-constraint priority and continues an unchanged round if a pass was
step-limited and global visits remain. A regression with 130 inert equalities
followed by the shared bound n1>=3/2 reaches that bound in two passes capped
at 128 visits each. This is a scheduling improvement, not a completeness
theorem. Local cuts take priority and resource limits can still leave work
unresolved. The round cap applies separately to each CID child; visits and
LP/rotor/cut-call budgets are shared across the full call.

The control makes the sign-budget requirement explicit. A contradictory
zero-radius synthetic rotor cell is excluded after two independently verified
sign exclusions. With a budget allowing only the first exclusion, the other
sign child remains and the parent result is unresolved. Likewise, one LP
proposal shared across three CID children leaves all three children covered.

The custom cut-maker/checker API is explicitly a trusted proof-extension
boundary: soundness requires the checker to establish a necessary cut for the
exact supplied rows, radius, interval and weights. The audited Bernstein
checker does so by recomputation. Supplying an arbitrary always-true checker
would not be a proof. Narrowed input bounds and external extra constraints
also require independent justification from their caller.

## Singleton coordinates and exact duals

For a singleton x=c, global substitution turns every occurrence of x into c,
including xy into cy and x squared into c squared. This is an exact reduction
of the cell, not a hidden assumption fixing an unknown hardware parameter.
The free-coordinate map retains the original indices for reconstructing all
output coordinates. A subsequent round eliminates newly obtained singletons.
Constant eq/ge/gt/ne constraints are checked with their exact original
relations before any convex relaxation is built.

The underlying LP relaxes nonconstant strict and nonzero guards only outward.
Its exact coefficients and lifted finite bounds contain the original graph's
compatible lifts. A proposed multiplier vector supplies a bound only after
the dual residual is supported over that entire finite box. The adapter
recomputes this proof using the current authoritative LP, objective and box;
it requires the canonical witness and claimed exact bound to match. Merely
replaying a self-contained certificate for some other LP is insufficient.

The independent control substitutes singleton shared hardware c=3 into
cu=3h, combines it with u+h=1, and obtains h=u=1/2. The free coordinates are
original indices 0 and 18, separated by singleton physical coordinates, so
this also tests the reconstruction map. Twenty original coordinates and all
eighteen declared shared indices survive. Exact toy duals are used; no
numerical LP call is needed for these audit tests.

Foreign LP rows, changed right-hand sides, Boolean column indices, malformed
certificates and forged exact bounds are rejected. A numerical failure flag
does not overrule an independently valid exact certificate. Bad dual
proposals remain safe through residual correction; exceptions and exhausted
budgets retain the current box. A passing all-singleton outer cell is still
unresolved and is never labeled a physical existence proof.

## The squared rotor norm and its orientation

Let v_i=(x_i,y_i) be the weighted direction at sample index k_i. For k_i<k_j,
with m=k_j-k_i,

    (R(-k_i omega)v_i) dot (R(-k_j omega)v_j)
      = (x_i x_j+y_i y_j) cos(m omega)
        + (x_i y_j-y_i x_j) sin(m omega).

Thus the determinant has the positive sine sign used by the implementation.
The Cayley identity exp(i omega)=(1+i h)^2/(1+h^2) supplies exact rational
numerator and denominator polynomials. A common sample-index shift leaves
the norm unchanged, and equal-index vectors are combined before selecting
the degree. The denominator is (1+h^2)^span.

After conversion to Bernstein form at a common degree, positive denominator
coefficients make the quotient a convex combination of numerator/denominator
coefficient ratios. The maximum ratio is therefore a valid upper bound.
Every closed subdivision leaf is retained. A nonpositive denominator
coefficient, degree cap or rational-size cap invokes a valid Lipschitz
fallback rather than discarding the leaf. The final upper bound is no worse
than the original whole-cell bound.

For the abstract three-row second difference (1,-2,1), the exact identity is

    norm_squared = 16 h^4 / (1+h^2)^2.

On [-1/100,1/100], the new bound is 16/100020001, while the old bound is 2/625.
The audit checks both determinant orientations, this identity, index-shift
invariance, endpoint coverage, every fallback route, and rejection of a
forged sharper cut or a cut reused with a larger radius or interval. A
malformed-witness exception found during review was fixed with an explicit
mapping check; None and string witnesses now return rejection.

## Two distinct losses of correlation

The support norm and the shared polynomial equations lose different
correlations under separate interval treatment. A sharp rotor bound alone
does not preserve cancellations among unknown right-hand sides.

For example, on [0,1]^2 the interval term-isolation network for x+y=1 and
x-y=0 leaves the box unchanged. Its unique solution is x=y=1/2. Two closed
CID slices recover the point, including it in both boundary-sharing children;
the verified LP recovers it without slicing.

The separately rerun three-way control
`experiments/shared_rotor_lp_integration_2026_09_27.py` passes all 14 checks.
It uses abstract unknown shared coefficients p,t and affine right-hand sides

    b0=p+t-2,  b1=p-2,  b2=p-t-2.

Their supported sum is exactly b0+2b1+b2=4p-8. A rotor certificate with RHS
lower bound -Gamma therefore implies p >= 2-Gamma/4. Separate interval
propagation, even with the new cut, leaves p in [1,3]. The uncut LP also does
not improve it. The old support bound plus LP gives lower bound
1.985857864376269; the new support bound plus LP gives 1.999900009999 and
excludes the whole synthetic cell p<=1.999. This demonstrates a real joint
algebraic improvement, with the zero rotor at p=2,t=0 retained. It does not
demonstrate contraction on an optical record or on unknown native hardware.

## Remaining proof obligations

These modules supply sound bounded pruning and finite disjunction. The box
hull still discards correlations between surviving children. Nothing here
proves that repeated pruning resolves every incompatible native cell, that
a finite exclusion cover exists at the implemented relaxation strength, or
that a nonempty closed outer graph cell contains a strictly transmitted
physical solution. Observation-derived constraints and a compatible output
or complete exclusion cover remain necessary for full18 reconstruction.
