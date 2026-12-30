> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_INVERSE_DESIGN.md)

# Full 18-parameter global time-series inversion

September 16, 2026. **Mathematical design, not an implemented or benchmarked
global solver.** Derived from the current forward model and saved failure
evidence. No recovery, forward-model, or certification runs were performed.

**Subsequent theory search:** [ALGEBRAIC_INVERSE_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_INVERSE_THEORY.md)
derives an exact polynomial representation retaining all eighteen unknowns.
Real quantifier elimination provides a stronger finite-decision framework,
including exact boundary cases, for its stated arithmetic/model contract.
Practical runtime is unproved. The affine bounds here remain possible
accelerators; generic nonlinear subdivision is no longer the leading theory
direction. Neither note authorizes numerical reruns.

## Research decision

**Required scope: all eighteen physical parameters remain unknown and must be
recovered or bounded from the same observations.** This includes all three
speeds, six wedge/phase angles, three glass indices, two geometry distances,
two beam angles and two beam-position offsets. Success requires the requested
accuracy in every one of the eighteen native coordinates. No coordinate may
be supplied from simulation truth or treated as calibrated to simplify the
problem. The user's September 16 clarification explicitly rejects weakening
the task to a fourteen-parameter inverse.

The fourteen-plus-four split below is an internal computational structure of
this full eighteen-parameter problem. The four affine coordinates remain free
unknowns, with their full compatible ranges and uncertainty retained. A fixed
q in an intermediate linear problem is a trial nonlinear choice, not known
physical information. The full feasible set is reconstructed as

\[
\{(q,c+Dz):q\text{ is allowed},\ z\in P(q)\},
\]

in the original coordinate order. Every accuracy and ambiguity decision uses
all eighteen coordinates. The later compact-domain and convergence hypotheses
remain explicit restrictions of the theorem; this clarification does not
extend that theorem to unproved portions of the original physical prior.

Prioritize an inverse that preserves every compatible physical explanation and
can certify a requested parameter accuracy globally. The current local solver
and its repairs can propose answers; their stopping criteria cannot establish
that no other answer exists. The missing component is a global exclusion
argument outside the proposed solution neighborhoods.

The intended terminal results are an accuracy enclosure, a verified ambiguity
pair, or a proof that the observation is inconsistent with the declared model
and error allowance. A stopped search must retain its remaining enclosure and
report unfinished certification. It must not rename an unresolved computation
as an impossibility result. Finite termination below has explicit hypotheses;
we have not established a practical all-case algorithm.

The complete original parameter box cannot have a unique inverse everywhere:
zero wedges hide rotation parameters, and a flat first plate permits exact
glass/source compensation. These are proved model symmetries in
[failure_geometry.tex](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/failure_geometry.tex). They do not explain every archived
noiseless failure. For the 15,759 admissible archived truths, the existing local
injectivity result makes global containment the next mathematical question.

## 1. Solve all eighteen unknowns using their exact affine structure

Split the physical vector into fourteen nonlinear coordinates q and four affine
coordinates l=(d_W, gap, bm_px, bm_py). For fixed q on the declared regular branch,

\[
F(q,l)=b(q)+A(q)l.
\]

This follows by induction through the ray trace. Refraction directions and
surface slopes depend on q. Surface base heights are affine in the geometry.
Propagation divides an affine position expression by a direction-dependent
denominator; it therefore preserves affine dependence on l. The source position
starts affine. The same argument applies to each axis and every recorded time.
See [fmodel.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/fmodel.py) and the numerical implementation in
[separable.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/separable.py). Clipped, inadmissible branches of
the numerical candidate finder do not supply a physical certificate.

Normalize the affine prior as l=c+D z, where D is diagonal and positive and
z is in [-1,1]^4. Fixed coordinates can instead be removed. Define

\[
\beta(q)=b(q)+A(q)c,\quad M(q)=A(q)D,
\quad F(q,l)=\beta(q)+M(q)z.
\]

At a fixed q, the **whole** compatible affine set is the polytope

\[
P(q)=\{z\in[-1,1]^4:
      |M(q)z-(y-\beta(q))|\le\eta\mathbf1\}.
\]

The nonlinear subdivision has fourteen coordinates, while P(q) retains the
other four unknowns jointly. The inverse problem and its certification remain
eighteen-dimensional. Keep P(q), not one least-squares minimizer. The original
coordinate tolerances apply after
transforming back to physical units. Affine elimination introduces no prism-order,
distinct-speed, sign, or gain-coordinate restriction. Any subsequent restriction
to a compact regular domain is declared separately.

## 2. A four-variable relaxation excludes an entire nonlinear region

**Proposition 1 (sound affine relaxation).** On a nonlinear box Q, suppose
outward-verified coefficient bounds give

\[
|\beta(q)-\beta_0|\le r_\beta,\qquad
|M(q)-M_0|\le R\quad(q\in Q).
\]

Let d=y-beta_0 and epsilon=eta*1+r_beta+R*1. Every compatible system with q in Q
satisfies

\[
z\in P_Q:=\{z\in[-1,1]^4:|M_0z-d|\le\epsilon\}.
\]

**Proof.** For |z|<=1, coefficient uncertainty changes the predicted observation
by at most r_beta+R*1, componentwise. Add the observation-error allowance and
apply the triangle inequality. Consequently P_Q empty excludes every q in Q
for every allowed affine parameter vector. The converse is not asserted: the
relaxation can contain combinations that no common q realizes.

There are four optimization variables but up to twice the number of observed
scalar coordinates in linear constraints. At 1,600 two-axis samples this means
up to 6,400 observation inequalities, before box constraints. Removing four
nonlinear coordinates does not by itself establish fast execution.

**Optional tightening with sixteen sign regions.** The estimate R|z|<=R*1
loses dependence on affine coordinates. On each of the sixteen regions
0<=S_sigma z<=1, with S_sigma=diag(sigma_j) and sigma_j in {-1,1}, use instead

\[
(M_0-RS_\sigma)z\le d+\eta\mathbf1+r_\beta,\qquad
(-M_0-RS_\sigma)z\le-d+\eta\mathbf1+r_\beta.
\]

These inequalities follow from |z|=S_sigma z in that region. They remain
linear. Verified infeasibility of all sixteen regions excludes the whole affine
prior. The dual checks below apply after adding each region's linear constraints
to Gz<=h and retaining |z|<=1. This is a finite sign split, with no continuous
subdivision of the four affine coordinates; its runtime benefit is unmeasured.

## 3. Turn numerical directions into checkable lower bounds

Write G=(M_0; -M_0) and h=(d+epsilon; -d+epsilon), so P_Q is
Gz<=h, |z|<=1. A floating-point LP result is a proposal, not a certificate.

**Proposition 2 (dual checks without exact dual equalities).** Any chosen
componentwise nonnegative multiplier lambda proves P_Q empty if

\[
\lambda^T h+\|G^T\lambda\|_1<0.
\]

It also supplies, for any direction a, the safe bound

\[
\sup_{z\in P_Q}a^Tz
\le \lambda^T h+\|a-G^T\lambda\|_1.
\]

**Proof.** Feasibility implies lambda^T Gz<=lambda^T h and
(G^T lambda)^T z>=-||G^T lambda||_1. This proves the exclusion test. For the
second inequality, write a^T z=lambda^T Gz+(a-G^T lambda)^T z and use |z|<=1.
All acceptance inequalities require outward arithmetic, including signs,
products and norms. A rounded LP multiplier need not satisfy an exact dual
equality; the displayed norm bounds its defect. Taking a=+e_j and -e_j supplies
upper and lower coordinate bounds, intersected with [-1,1].

**Proposition 3 (box-wide residual lower bound).** Let e_0=r_beta+R*1.
For every nonzero signed observation-space vector v,

\[
\inf_{q\in Q,\ |z|\le1}\|F(q,c+Dz)-y\|_\infty
\ \ge\ L_v(Q):=
\max\left(0,
\frac{|v^Td|-\|M_0^Tv\|_1-|v|^Te_0}{\|v\|_1}\right).
\]

**Proof.** The triangle inequality bounds
|v^T(y-F)| below by |v^T d|-||M_0^T v||_1-|v|^T e_0. Holder's inequality
bounds it above by ||v||_1 ||y-F||_infinity. Combine and use nonnegativity.
For a numeric certificate, bound the numerator downward and the denominator
upward, verifying that the denominator is positive.

This is a concrete bridge from fitting to proof. A numerical residual or LP
dual vector can propose v; **L_v(Q)>eta rules out the entire region**. A failed
local fit's own residual is not such a lower bound. An inconclusive v does not
prove feasibility or require discarding Q.

To keep cancellation, an implementation can enclose v^T beta(q) and each
component of v^T M(q) directly before taking absolute values. Directional
Taylor/Hessian bounds can tighten these enclosures. Multiplying already
absolute entrywise bounds by |v| can be much looser. This is a proposed use of
the second-order certificate machinery, not a measured speedup.

## 4. Global enclosure algorithm

For the theorem below, declare a compact regular domain: a finite union of
nonlinear boxes Q_0, paired with the affine prior. The forward map must extend
continuously to a neighborhood with uniform positive margins for the selected
Snell and propagation branch. A covering of the original prior may also carry
certified physical exclusions. Merely failing to verify a positive margin does
not exclude a cell.

The original strictly admissible domain is not automatically compact; it can
approach the TIR boundary. GLOBAL_OPTICAL_MARGINS.md now derives uniform forward
and propagation-denominator bounds from this prior itself. A further positive
exit Snell-root margin still changes the domain and must be disclosed. A proof
on such a restricted domain does not certify the
omitted boundary regions of the original prior. The current physical branch
conditions in fmodel depend on q; any additional constraints on positions or
geometry must also be preserved by the covering and relaxations.

```text
Input: all observed coordinates y, error allowance eta, physical prior,
       native-coordinate tolerances tau, regular-domain contract.
Maintain: nonlinear cells and their entire affine outer polytopes.

For each cell Q selected by a fair refinement schedule:
    Prove physical exclusion, or verify the branch used to evaluate Q.
    Enclose beta(Q), M(Q); form the four-variable outer LP.
    Try verified dual exclusion and outward coordinate-extremum bounds.
    Remove Q only after a proved exclusion; retain all other possibilities.
    Intersect children with inherited constraints to preserve nesting.
    Use local fitting and weak/collision coordinates to propose solutions
        or witnesses; check them against every observed coordinate.
    Reuse local inverse bounds only on their certified domains.
    Refine surviving nonlinear cells; increase precision as needed.

Across every surviving cell, including cells waiting to be processed:
    Compute the global outer range [L_j,U_j] of each physical coordinate.
    If no cell survives: certify model/data inconsistency.
    If U_j-L_j <= 2*tau_j for all j:
        return midpoint and coordinate bounds for every compatible system.
    If two proved compatible physical systems have d_tau distance > 2:
        return them and the half-separation impossibility bound.
    Otherwise continue, retaining the remaining enclosure if interrupted.
```

The coordinate midpoint need not itself be a physical system. Its guarantee is
an estimate within tolerance of every compatible system, conditional on such a
system existing. If a physical output is required, take a verified physical
candidate x and check max(|x_j-L_j|,|x_j-U_j|)<=tau_j for every j; this is a
different acceptance rule. A numerical fit or a narrow outer set alone does not
prove existence. Existence must be an explicit data assumption or separately
verified.

A subset of time samples suffices for exclusion: a system failing a subset
cannot fit the whole record. All full-data-compatible systems are also in the
subset's feasible set, so an accuracy enclosure from a subset remains a valid
conditional upper bound. In contrast, an ambiguity endpoint must satisfy the
whole observation. For the convergence theorem, eventually impose every sample
and use convergent coefficient/extremum enclosures; permanently omitted rows
can leave spurious alternatives.

## 5. What can actually be proved about completion

Let S={theta in Theta: ||F(theta)-y||_infinity<=eta}. Assume the compact regular
domain above, fair subdivision with the largest retained nonlinear box diameter
tending to zero, and uniformly convergent coefficient enclosures. Each retained
cell carries its complete rational outer polytope. Its feasibility is decided
by a terminating exact procedure, or a terminating LP procedure with verified
feasibility/infeasibility results; empty polytopes are removed. Certified
coordinate-extremum overestimation errors tend uniformly to zero along
refinement. If inflated outer polytopes are used, they must contain the stated
relaxation, their constraint inflation must tend uniformly to zero, and their
feasibility processing must still terminate. Arithmetic precision must increase
if fixed precision prevents convergence. Optional proposal work must not starve
this schedule.

**Proposition 4 (outer convergence and strict accuracy decisions).**

1. Every stage contains S. If the full polytopes are retained, the outer sets
   approach S in one-sided Hausdorff distance when S is nonempty. Their physical
   coordinate extrema converge to those of S.
2. If S is empty, all cells are eventually excluded in a finite stage.
3. If S is nonempty and
   R_eta(y)=max_j(sup_S theta_j-inf_S theta_j)/(2*tau_j)<1,
   a finite stage verifies the coordinate-midpoint accuracy criterion.
   This is conditional recovery unless nonemptiness is separately established.

**Proof.** Soundness follows from Proposition 1 and the dual checks. For
convergence, suppose there are retained points a fixed positive distance from
S at arbitrarily fine stages. Compactness supplies a convergent subsequence of
(q,z). The widths of its q cells and their coefficient-enclosure errors vanish.
Its limit therefore satisfies every exact residual inequality and belongs to
S, a contradiction. Approximate LP solves require their enclosing errors to
vanish too. The same argument contradicts arbitrarily late retained points if
S is empty. Coordinate extrema converge by compactness and soundness. A strict
gap below one then gives a finite accuracy decision. Retaining only coordinate
hulls need not approximate a non-box affine fiber in Hausdorff distance; with
convergent extrema calculations it still gives the stated range convergence.

**Ambiguity requires a separate inner argument.** If two feasible endpoints
have distance strictly above 2 and both satisfy the data inequalities strictly,
a fair dense candidate search in the prior, with increasing verified precision,
eventually certifies a nearby pair, provided those endpoints can be approximated
by its candidates. Positive physical margins are required too. This is a
conditional finite witness result, not a practical proposal algorithm. Boundary
endpoints require separate existence proofs; a large outer set is insufficient.

At eta=0 strict feasibility is impossible. A proof that C(F(theta)-y)=0 for a
rectangular preconditioner C does not establish F(theta)=y. All original
equations need an existence argument. Likewise, R_eta(y)=1 is an exact decision
boundary: the limiting criterion can hold without any finite enclosure closing.
These statements do not assert undecidability of this particular model.

The archive's term "noiseless" means synthetic floating-point simulator data.
The mathematical F omits some floating-point guards in core. Consequently
synthetic provenance does not itself establish S_0(y) nonempty for F. The error
budget must include a certified simulator/arithmetic discrepancy when needed,
or exact consistency must be explicitly assumed and justified. This issue is
separate from physical sensor noise and must not be hidden by changing eta.

No runtime bound useful for the archive follows. Fourteen-dimensional
subdivision can still be prohibitive. Small physical margins, very weak prisms,
remote alternatives, and small decision gaps can demand fine refinement.
The current binary64 interval routines also do not implement the unbounded
precision premise of this convergence theorem.

## 6. Priorities tied to the saved failures

1. **Complete the global exclusion mathematics above.** The first deliverable
   is the affine coefficient enclosure and dual certificate, with a verifiable
   proof record. It provides the missing connection between a successful local
   fit and exclusion of alternatives elsewhere in the permitted domain.
2. **Tighten the region bounds before proposing a campaign.** Derive directional
   second-order enclosures and exploit the affine polytope. Simple interval
   subdivision alone is not a credible practical solution to 14 dimensions.
3. **Keep weak-prism and collision proposal paths.** Saved recoveries motivate
   gain coordinates, clustered frequencies and refinement after a late frequency
   repair. They may prioritize the search but cannot delete allowed branches.
   The implemented gain rectangle is only a subset of the transformed prior.
4. **Define the exact paper claim and arithmetic contract.** Distinguish proved
   outer containment, independently checkable numerical certificates, exact
   algebraic obstructions, conditional termination, and measured performance.
   No full-tail performance claim is available from this design.

For the old 18,402 labels: the 2,643 truth-side physical violations remain their
own finding. They do not prove that those observations admit no other valid
system. For each of the 15,759 admissible failures, success would require either
global accuracy containment at the declared eta or a valid ambiguity witness
at that same eta. Existing finite-noise pairs do not retrospectively explain
the original noiseless failures. The existing truth-centered local boxes are
proof of local structure, not initializers for a blind algorithm.

## Established background and proposed contribution

Global interval set inversion and elimination of separable parameters are
established methods. This design combines them with the Risley model's exact
four-coordinate affine structure and the existing deterministic certificates;
it does not claim invention of branch-and-bound or variable projection.

- Jaulin and Walter, *Set Inversion via Interval Analysis for Nonlinear
  Bounded-error Estimation*, Automatica 29 (1993), 1053-1064:
  [author-hosted paper](https://webperso.ensta.fr/Jaulin/paper_automatica93.pdf).
- Golub and Pereyra, *The Differentiation of Pseudo-Inverses and Nonlinear
  Least Squares Problems Whose Variables Separate*, SIAM J. Numer. Anal. 10
  (1973), 413-432:
  [original article](https://epubs.siam.org/doi/10.1137/0710036).

The linear relaxation and scalar dual inequalities above are derived here
directly. They are mathematical statements, not newly executed certificates.
The strongest research target is a useful global accuracy test with an honest
ambiguity alternative. A fast solver that handles every archived admissible
case has not yet been demonstrated.
