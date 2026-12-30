> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_FIBER_PROFILE_2026_09_27.md)

# Source-bound, exact interval minimax fibers

Date: 2026-09-27. Implementation: `risley_lattice/affine_fiber_profile_2026_09_27.py`.
Control: `experiments/affine_fiber_profile_control_2026_09_27.py`.
No optical record, optical state, forward evaluation, inverse trial or actual
optical-graph contractor visit is used in this work.

## 1. Contribution and existing results

The four-dimensional affine fiber, bounded source elimination and deterministic
minimax formulation already appear in `OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md`.
`affine_exclusion.py` already proves regional exclusions from interval affine
coefficients. `affine_compatibility_lp.py` already verifies fixed rational
minimax primal and dual witnesses. `poly_dual.py` already supplies exact
finite-box correction for an imperfect dual proposal. These are prerequisites,
not new claims.

The new component joins three obligations that were not jointly discharged by
those APIs: actual symbolic optical row binding, a complete finite rational
minimax solver for interval coefficient families, and replay of every primal
and dual witness against newly reconstructed rows. It returns both a lower
bound and one common affine witness giving a uniform upper bound. It preserves
all four affine unknowns, including all source-sign branches. The implementation
does not require source gain K to be nonzero or any matrix to have full rank.

This is an oracle for a future fourteen-dimensional cell search. It does not
perform that search, certify global uniqueness, or complete full-18 recovery.

## 2. Interval family theorem

Write z=(d,g,s_x,s_y) in an arbitrary finite rational box Z. The native box is

```
Z = [50,200] x [2,15] x [-5,5] x [-5,5].
```

For every row i, suppose beta_i belongs to [beta_i^-,beta_i^+] and each of the
four A_ij belongs to [A_ij^-,A_ij^+]. All intervals are closed and sound. For a
fixed coefficient choice C=(beta,A), target y and deterministic nonnegative
allowances eta_i, define

```
V_eta(C) = min_(z in Z) max_i (|beta_i + A_i z - y_i| - eta_i)_+.
```

The minimum exists by continuity and compactness. With a common eta,
V_eta(C)=max(0,V_0(C)-eta). Row-specific allowances encode a simultaneous
deterministic tolerance box; they are not standard deviations or probabilities.
The module's exclusion test is `lower_bound > 0` because its profile has
already subtracted the allowances. To use the raw-residual profile gates in
`PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md`, call with zero allowances
(the default), then compare the raw lower bound with eta. Do not subtract
the same measurement allowance inside the oracle and again at that gate.

Split every zero-crossing coordinate interval into closed negative and positive
halves. A branch has fixed sigma_j in {-1,+1} and sigma_j z_j >= 0. Children
overlap at zero and cover the entire parent. The native Z has exactly four
branches; a generic four-dimensional box has at most sixteen. Singleton zero
is represented once and is never removed.

Let m_i(z)=beta_mid_i+A_mid_i z-y_i and

```
e_i(z) = beta_rad_i + sum_j A_rad_ij sigma_j z_j.
```

On the branch, e_i is exactly the interval radius of the row residual. Define
two ordinary five-variable LPs, each with the same four-variable branch box,
rho>=0, and two inequalities per row:

```
optimistic:  +m_i(z) - e_i(z) - eta_i <= rho,
             -m_i(z) - e_i(z) - eta_i <= rho;
robust:      +m_i(z) + e_i(z) - eta_i <= rho,
             -m_i(z) + e_i(z) - eta_i <= rho.
```

For every fixed C in the interval family,

```
min_branches optimistic_optimum <= V_eta(C)
                              <= min_branches robust_optimum.
```

The lower inequality follows pointwise from
|m_i+delta_i| >= |m_i|-e_i for |delta_i|<=e_i. The upper follows from
|m_i+delta_i| <= |m_i|+e_i. No independence of physically realizable
coefficients is required: an outer Cartesian box may contain many unrealizable
coefficient combinations and these inequalities remain necessary.

For the abstract Cartesian family, the optimistic minimum is exactly
min_C V_eta(C): for each fixed z, every residual interval is attained and the
independent rows can independently attain their closest value to zero. The
robust minimum is min_z max_C max_i(|residual_i|-eta_i)_+. In general this is
larger than max_C V_eta(C); the returned interval need not be tight.

The implementation requires less than both exact optima. For each optimistic
branch it accepts any verified dual lower bound L_sigma, retaining L_sigma=0
when no branch proof is available. For any z_star in the full original Z it
computes, with exact interval arithmetic,

```
U(z_star) = max_i max(|residual_interval_i.lower|,
                     |residual_interval_i.upper|) - eta_i,
```

clipped below at zero. Therefore L=min_sigma L_sigma and this U satisfy
L<=V_eta(C)<=U for EVERY C. A single returned `upper_affine_witness` attains
that uniform upper bound, rather than allowing a different z for each row.
The baseline midpoint and every available exact feasible branch primal are
eligible upper witnesses, even an optimistic primal whose rho is not itself
a robust upper bound. Its upper value is always recomputed independently.

L>0 excludes simultaneous deterministic compatibility throughout the family.
L=0, even with U=0, is not a physical-existence verdict.

## 3. Finite exact solver without a floating phase I

Each branch LP has rows a_i z-rho<=b_i. At the lower box corner l, set

```
cap = max(0,max_i(a_i l-b_i)).
```

Then (l,cap) is feasible. Restricting 0<=rho<=cap preserves the minimization
value because this feasible point already has objective cap; compactness
then gives a minimum in the capped box. The cap does not claim to contain
the complete unbounded epigraph, nor every possible residual value.

Set z=l+delta and rho=cap-v. The constraints become

```
a_i delta + v <= b_i+cap-a_i l,
0<=delta_j<=u_j-l_j,  0<=v<=cap,
maximize v.
```

All initial right-hand sides are nonnegative. Slack variables give an explicit
primal-feasible dictionary with five nonbasic variables, independently of
rank, duplicated rows, zero coefficients or singleton hardware ranges. Each
accepted pivot is rational. Entering variable selection takes the smallest
variable ID with positive reduced cost. Leaving selection takes the minimum
ratio and breaks ties by smallest basic variable ID. These are Bland's two
rules, so in exact arithmetic without resource caps the simplex sequence
terminates despite degeneracy. The feasible region is bounded by the five
explicit upper bounds. This finite-termination statement supplies no useful
polynomial or practical worst-case pivot bound.

Only five nonbasic columns are stored in every dictionary. With m residual
rows there are 2m+5 inequality rows. For 400 coordinate rows, each LP therefore
has 805 dictionary rows; the native affine box needs eight LPs, two variants
on four closed sign branches. This is an arithmetic-size description, not
a measured all-400-row optical solve or a complexity claim for the outer
fourteen-dimensional search.

The objective is rho. For arbitrary nonnegative multipliers mu on the actual
raw inequalities A x<=b and c=(0,0,0,0,1), the existing exact verifier proves

```
rho >= -mu*b + min_(x in finite box) (c+A^T mu)*x.
```

At a dictionary stop, raw-row multipliers are obtained from the negatives of
the original slack reduced costs, clipped below at zero. Clipping cannot
invalidate the displayed inequality because ANY nonnegative mu works after
box residual correction. At an exact optimum, the verified lower bound must
equal the exact feasible primal objective before the algorithm calls the
branch optimal. If the dictionary and independent bound disagree, the result
is retained as an unresolved gap instead of trusted as optimal.

## 4. Caps, replay, and scope

`max_total_pivots` is global across all sign/variant LPs. After exhaustion,
later branches still have the explicit zero-pivot feasible dictionary and
valid residual-corrected bounds. The rational-bit cap checks the initial
dictionary and transactionally rejects a proposed oversized pivot, retaining
the preceding feasible dictionary. It limits accepted dictionary entries;
it is not a hard bound on parsing memory or on temporary exact arithmetic.
Row/sign construction caps preserve every sign/variant record as unfinished,
with lower zero and the full-box midpoint upper witness. Thus no capped
branch is silently excluded. There is no timing, numerical-solver status or
approximate feasibility premise in certificate validity.

`verify_interval_fiber_profile` receives the ACTUAL declared problem, hashes
its normalized coefficient intervals, target values, allowances, affine box
and row identifiers, reconstructs all closed branches and all LP rows, checks
each exact primal, and recomputes every dual and uniform upper value. A
certificate's own saved row system is never trusted as the actual problem.
Serialized rational witnesses can be replayed. The checker also rejects a
physical-existence claim and altered affine-box/branch-coverage declarations.

`exact_rational` semantics are inherited from `poly_dual`: a finite floating
value means its exact stored binary rational. It is not an outward enclosure
of an intended decimal or an uncertain measurement. Interval endpoints and
noise allowances must already express the intended deterministic guarantees.

## 5. Actual optical source binding

The source adapter performs graph construction and algebra only. It calls no
optical evaluator and takes no observed record. It checks the native eighteen
transformed coordinate names/order, exact sample time, native physical priors,
canonical variable prefix, and EVERY canonical reduced-graph equation and
closed guard against a newly built symbolic reference. It then checks the
actual output map and polynomial

```
Y_ak = K_ak*(source_a+6*beam_a) + 3*H_ak + gap*J_ak + d_W*T3_ak.
```

Consequently the coefficient mapping is

```
beta_ak = 6*beam_a*K_ak + 3*H_ak,
A_ak    = (T3_ak, J_ak, K_ak, 0)     for a=x,
          (T3_ak, J_ak, 0, K_ak)     for a=y.
```

The exact natural interval extension is evaluated on the supplied whole
graph-coordinate box. In particular, the adapter divides by neither K nor
any geometry coefficient. K=0 and all source-coordinate fibers survive.
`d_W,gap,source_x,source_y` remain at indices (12,13,16,17); the other fourteen
physical coordinates remain unknown. No prism is reordered. No auxiliary
coordinate is inferred from an optical state.

The original native non-angular bounds include the exact stored-binary glass
endpoints. Angular coordinates have the reduced graph's rational outer caps
plus retained native prior descriptors. The exact rational sample grid and
closed relaxation of strict optical guards remain the source model's existing
scope; the adapter does not strengthen that to binary-time equality or a new
global physical-equivalence theorem.

Extra source constraints and auxiliary variables are accepted, with all
canonical constraints retained. The complete supplied graph and all supplied
coordinate bounds are fingerprinted. Fresh replay rejects altered equations,
guards, names, priors, output indices, sample time, coefficients or source
cell. A supplied narrower auxiliary box must already be justified for the
solutions being considered. The adapter does not prove that external box.
The data-binding verifier also receives the caller's expected row selection;
its default is all canonical rows. A sparse certificate requires the caller
to supply the same `row_keys` explicitly. The certificate cannot choose how
the caller's target values are assigned to axis/sample rows. Scope flags and
physical/affine/nonlinear index declarations are also checked against the
fresh source result.

This gives coefficient enclosures for every PHYSICAL/SOURCE-GRAPH SOLUTION
inside that box. It does not, by itself, enclose the separately defined
critical-safe clipped extension at unphysical centers. Supplying enclosures
for that extension is an additional obligation when using the uniform
fourteen-dimensional modulus in
`PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md`.

The lower certificate excludes all source solutions compatible with these
enclosures and tolerances. The upper witness concerns the affine output
formula for any coefficient choice in the declared interval family. It does
not prove that a coefficient choice is realized by physical upstream
hardware, nor that z_star satisfies arbitrary additional geometry-dependent
constraints. Physical admissibility must be established separately before
turning this witness into a physical fit.

## 6. Controls and limits of the result

The source-hashed control currently passes 140 checks. Forty-eight small
rational LPs, with interval coefficients and closed sign branches, agree
exactly with an independent active-set enumerator using separate rational
Gaussian elimination. Further cases cover rank zero, rank one, rank four,
opposite and duplicate rows, singleton coordinates, boundary optima, native
geometry ranges with zero source gain, heterogeneous deterministic noise,
and exact tolerance equality.

One shared-hardware two-row example has exact minimax residual 1 although
each row independently has residual 0 when allowed its own hardware. This
demonstrates the shared-variable obligation, on abstract rational data only.
A nonzero-width coefficient family has a certified interval
[20/21,20/19] with one uniform upper witness. Pivot, bit, row and sign limits
retain sound ranges and every branch. Mutated actual inputs, primal/dual
witnesses, output maps, priors and upstream equations are rejected.

All optical evaluators, observation-constraint construction and contractor
entry points are patched to fail during symbolic source-adapter controls.
The complete 200-sample symbolic graph binds all 400 coefficient rows while
retaining the same full four-coordinate native affine box. No profile LP is
run on those optical rows, and no optical observations or states are
substituted. The controls establish
the new primitive's proof behavior and abstract functionality. They do not
establish practical full-prior cell exclusion, blind inversion, or robustness
at any new physical wedge-angle threshold.
