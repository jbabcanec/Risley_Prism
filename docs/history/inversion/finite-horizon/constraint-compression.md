> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_CONSTRAINT_COMPRESSION_2026_09_17.md)

# Certified regional deletion of observation constraints

September 17, 2026. Exact symbolic and synthetic work only. HANDOFF.md, the
latest DIARY.md, the current global construction, and the earlier affine
elimination/Farkas notes were read. No optical evaluation, inverse decision,
observation input, archive input or recovery campaign is used.

This note gives a checkable way to remove complete families of observation
half-bands before generating active supports. It preserves every compatible
full18 parameter and every affine nuisance coordinate. The certificate is an
explicit polynomial identity plus nonnegative polynomial expansions, not an
assumed global implication oracle. A synthetic 200-scalar record reduces to
four scalar bands throughout a nonlinear interval. Conversely, even quadratic
positive-source families can require arbitrarily many rows in a single global
representation. No such reduction has been established for an optical record;
T5 is still open.

## 1. Exact implication certificate on a nonlinear region

Write each retained or proposed deleted closed half-band as

    g_i(q,ell) = b_i(q) - a_i(q) ell >= 0,
    ell = (d_W,gap,p_x,p_y) in C,
    C = [50,200] x [2,15] x [-5,5] x [-5,5].                 (1)

The fourteen coordinates q remain unknown. All original physical guards and
the prescribed positive optical root graph H(q,z)=0 remain in force. A region
Q is specified independently, for example by a rational box and retained
polynomial inequalities. It may be a region in lifted (q,z) coordinates with
proved root enclosures; a box containing unrelated root values is a sufficient
outer region, not a substitute for the root equations or branch signs.

For deleted row i, list retained rows J and polynomials D,L_j,S, and explicit
polynomial multipliers of H, proving on the graph

    D a_i = sum_(j in J) L_j a_j,
    D b_i - sum_(j in J) L_j b_j = S,
    D > 0, L_j >= 0, S >= 0 on Q.                           (2)

All denominators are cleared with separately certified positive factors.
Equivalently, the two equalities in (2) are polynomial identities modulo H,
and the supplied ideal multipliers allow direct expansion checks. Then

    D g_i = sum_j L_j g_j + S >= 0.                         (3)

This deletes row i exactly, including zero margin and equality. Coefficients
may move with q and the prescribed roots. A certificate using a source or
geometry prior row retains that row. Multiple deletions must reference the
final retained set, or have an acyclic dependency order expanded to that set;
circular implications are not a certificate.

This is the familiar sufficient Farkas implication, specialized to regional
parameter-dependent coefficients. General linear-inequality redundancy is
classical; see [Charnes, Cooper and Thompson's 1962 redundancy
paper](https://pubsonline.informs.org/doi/10.1287/opre.10.5.711).
No pointwise Farkas-completeness claim supplies these regional multipliers.

An equivalent useful certificate permits S(q,ell) affine in ell and proves
its nonnegativity at every vertex of C. Affine interpolation then proves
S>=0 throughout C. This avoids adding ell to a nonlinear sign problem.

### A finite verifier for the signs

Map each certificate box to [0,1]^d by an exact rational affine substitution.
For a polynomial P(t)=sum_alpha c_alpha t^alpha of coordinate degrees n,
compute its tensor Bernstein coefficients

    beta_k = sum_(alpha<=k) c_alpha
             product_v binom(k_v,alpha_v)/binom(n_v,alpha_v). (4)

The tensor basis polynomials are nonnegative and sum to one. Therefore all
beta_k>=0 certify P>=0; all beta_k>0 certify P>0. Constant polynomials and
zero coefficients are allowed. The identity and signs in (4) use rational
arithmetic. The bounding property is classical and appears explicitly in
[Garloff, Schabert and Smith, 2012](https://www-home.htwg-konstanz.de/~garloff/pamm_gss.pdf).

A more flexible certificate gives an identity

    P = sum_v R_v(t)^2 B_v(t),                             (5)

where each B_v has nonnegative Bernstein coefficients. Supplied already
nonnegative region generators can also multiply such terms. Expanding (5)
and checking the coefficient lists is sufficient. This accepts exact zero
margins that direct Bernstein coefficients can miss. For example
(t-1/2)^2 has a negative degree-two Bernstein coefficient, while its one-square
certificate is immediate. Failure of this verifier means UNRESOLVED, not
false redundancy, and there is no claimed subdivision termination at zeros.
Rational enclosures of algebraic coefficient signs can replace rational
coefficients only with a separate exact sign certificate; the replay below
uses rational coefficients exclusively.

## 2. Four geometry corners suffice for same-axis dominance

The original scalar optical transfer has the proved form

    F_i = beta_i + T_i d_W + J_i gap + K_i p_axis, K_i>0.  (6)

The two bands |F_i-y_i|<=eta_i, eta_i>=0, are equivalent to

    L_i <= p_axis <= U_i,
    L_i=(y_i-eta_i-beta_i-T_i d_W-J_i gap)/K_i,
    U_i=(y_i+eta_i-beta_i-T_i d_W-J_i gap)/K_i.             (7)

An upper row i can be deleted in favor of upper row j if U_i>=U_j.
A lower row i can be deleted in favor of lower row j if L_i<=L_j.
No beam/source coordinate is supplied or estimated here.

Define the division-free expressions

    P^+_(i,j) = K_j(y_i+eta_i-beta_i-T_i d_W-J_i gap)
                - K_i(y_j+eta_j-beta_j-T_j d_W-J_j gap),
    P^-_(i,j) = K_i(y_j-eta_j-beta_j-T_j d_W-J_j gap)
                - K_j(y_i-eta_i-beta_i-T_i d_W-J_i gap).   (8)

These are affine in (d_W,gap). Each required sign on Q x [50,200] x [2,15]
is equivalent to four signs on Q, one at each geometry corner. The forward
implication follows from convex interpolation; the converse follows by
evaluating the corners. A certificate for those four signs is sufficient
even when it also includes root equations and nonnegative region factors.

For example upper rows obey the exact identity

    K_j (y_i+eta_i-F_i) - K_i (y_j+eta_j-F_j) = P^+_(i,j). (9)

Thus no division or lower numerical bound on K is needed to verify the
identity. The strict sign K_j>0 remains essential to its conclusion. On
nonphysical closure strata where K can vanish, retain the original rows or
use (2) with a different strictly positive D. The original strict optical
guards cannot be erased by multiplying by K.

Both halves of a scalar observation may be removed when their respective
certificates pass, possibly using different witnesses. More general moving
convex combinations of retained normalized source bounds, or (2), can delete
rows for which no pairwise dominance works. Upper and lower half-bands remain
separate logical constraints; proving one redundant never deletes the other.

## 3. Exact reconstruction, regional cover, and perturbations

Let S be the original compatible set restricted to Q. Replace only certified
closed observation half-bands by their retained certificate rows; keep all
four affine priors, all physical/root guards, and Q. The resulting set is
exactly S, point by point. Consequently its projection, every native infimum
and supremum, every endpoint-attainment flag, and every compatible center are
unchanged. A solution already contains all four affine coordinates; there is
no lost-source reconstruction problem. Equation (3) reconstructs the omitted
inequality proof at that same solution.

For a finite proved cover Q_1,...,Q_h, apply the deletion separately and take
the union of the resulting compatible sets. Shared boundaries must belong to
at least one cell. A failed sign test leaves the affected row present. New
region-boundary inequalities participate in support counting; covering a
domain by many cells is not free. No default truncation of the full prior or
selection of one favored component is permitted.

The previous bound of at most eighteen active scalar optical blocks survives
unchanged for ordinary box faces in the fourteen physical chart coordinates:
such a face requires no additional sample block. A lifted-root face or a
polynomial face depending on several optical blocks must instead charge the
union of all blocks needed by that face. Counting it as just one scalar
constraint does not retain the eighteen-block bound. All regions used here
are independent of ell, preserving affine dependence on all four nuisances.

Crucially, compress BEFORE assigning the independent infinitesimal right-hand
side perturbations in T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md. Assign fresh
independent perturbations only to the retained inequalities and region faces.
Their unperturbed set is exactly S, so the same finite critical-point argument
applies to that representation. Retain the primary delta floors on every
original strict guard and every strict query cut.

Original redundancy need not persist between independently relaxed versions
of both systems. For a minimal example, p<=0 implies the redundant row 2p<=0.
After relaxing to p<=epsilon_1 and 2p<=epsilon_2, the first row alone permits
p=epsilon_1, violating the second when 0<epsilon_2<<epsilon_1. This does not
invalidate compression; it invalidates treating the two perturbed systems as
identical. Deleted rows are absent from perturbed-candidate filters and are
restored by their exact certificates AFTER taking the objective/level standard
parts while retaining delta. One then specializes delta positively as in the
existing construction. The identities and sign certificates hold over the
same real closed extension; no unproved limit of unbounded multipliers is used.

With bounded rational weights lambda_j and an explicit positive redundancy
margin sigma, direct perturbation transfer can instead be checked from
sum lambda_j epsilon_j <= epsilon_i+sigma. The zero-margin case need not pass.
Making omitted perturbations dependent to force this inequality would forfeit
the independent-level genericity premise and is not the proposed procedure.

Strict native .001 accuracy uses the existing full-S endpoint and attainment
rules. It is unchanged because S itself is unchanged. All shifted chart faces,
the common slack r, its positive primary floor, and its bounds are retained;
this note does not compare tangent error to native error. In particular,
positive perturbed slack whose standard part is zero remains a failure of the
strict center test. Compression does not repair or hide that equality case.

### What support families actually disappear

Generate active supports for the reduced representation. Every support
containing a deleted observation half-band is omitted, without an optical
solve or guessed active set. This does not say the row was inactive in the
original representation, nor that the two perturbed support sets coincide.
Both represent the same final exact feasible set through different kernels.

Physical guards at that sample remain unless separately certified redundant.
Therefore deleting both observation halves does not by itself remove the
sample's root graph or all of its possible active blocks. The previous global
root-degree and guard-support bottlenecks can remain. This is a rigorous
constraint reduction, not a useful optical complexity bound.

## 4. Exact synthetic replay: 200 scalar bands become four

This is a synthetic affine-in-nuisance family, not an optical realization.
Let q in [0,1], z_1=d_W-125 and z_2=gap-17/2 with the full affine prior C.
Use four anchor polynomials

    A_x=(1+q)p_x+z_1+q z_2,
    B_x=(2-q)p_x-z_1+(1-q)z_2,
    A_y=(1+q^2)p_y+q z_1+z_2,
    B_y=(2-q^2)p_y+(1-q)z_1-z_2.                          (10)

Each source gain is between one and two. All geometry and source coordinates
are free, both axes share the same geometry, and the centered ell=(125,17/2,0,0)
makes the compatible set nonempty for every q.

For each axis retain its two anchors. Add 98 distinct rows indexed i=1,...,98,

    a_i=i/99, w_i=a_i q+(1-a_i)q^2,
    F_(axis,i)=(1-w_i)A_axis+w_i B_axis.                  (11)

Set every synthetic center to zero and allowance to one. Exact degree-two
Bernstein coefficients of w_i are (0,a_i/2,1); those of 1-w_i are
(1,1-a_i/2,0). Thus both are nonnegative on the entire interval. For either
sign s=+1 or -1,

    1-s F_(axis,i) = (1-w_i)(1-s A_axis)+w_i(1-s B_axis). (12)

The 196 mixed bands are redundant, including equality, for all four affine
coordinates simultaneously. The original 200 scalar bands / 400 half-bands
reduce exactly to four scalar bands / eight half-bands. At q=1/2 with suitable
affine values, a mixed output can lie strictly between its two anchors, so
neither pairwise half-band implication generally replaces the moving convex
combination. Only the certificates, not q or ell, are supplied to the verifier.

The replay expands every identity in (12), computes all rational Bernstein
coefficients, verifies distinct row polynomials and source-gain signs, and
checks a separate four-corner certificate with an exact zero. It also checks
the perturbation counterexample and the strict-center equality distinction.
It imports no optical module, stored observations or archive data.

## 5. No uniform global coreset follows from this structure

Fix arbitrary m>=2, a_i=i/(m-1), i=0,...,m-1. In the synthetic box
q in [0,1], p in [0,2], impose m scalar bands

    |p-(q-a_i)^2| <= 1.                                  (13)

These are degree-two, analytic, positive-source-gain-one constraints with one
nonlinear and one affine coordinate. Every lower half-band is implied by
p>=0, because (q-a_i)^2<=1. Nevertheless EVERY upper half-band is necessary.
At q=a_i choose

    p=1+1/(2(m-1)^2).                                    (14)

This is in the prior, violates upper row i, and satisfies every other upper
row since |a_i-a_j|>=1/(m-1). It satisfies all lower rows. Thus no fixed global
subset smaller than m preserves this set. Extra unused bounded coordinates
can be appended; they do not alter the argument. This is not a realization of
the optical transfer and does not prove incompressibility of optical data.

Regional compression does work: on the closed Voronoi interval where a_i is
nearest to q, row i supplies the smallest upper bound 1+(q-a_i)^2, and all
other upper rows are redundant. The exact difference factors as

    (q-a_j)^2-(q-a_i)^2=(a_i-a_j)(2q-a_i-a_j).             (15)

Tie boundaries may be assigned to either neighbor or both. The number of
regions grows with m. Consequently finite dimension, bounded degree,
analyticity and positive affine gains alone cannot supply the desired
record-length-independent global subset. Additional optical identities or
successful regional certificates must supply the actual reduction.

## 6. Evidence and remaining obligation

The new control source is experiments/t5_constraint_compression_controls.py;
its report is written exclusively under
experiments/results/t5_constraint_compression_2026_09_17/. The report binds
this proof, its source and the prior integration proofs by SHA256. The
synthetic family is generated algebraically inside the source; no observed
scan, forward simulator or inverse solver is loaded.

The initial run passed 459 controls. Independent review then found an API
scope bug: the record verifier checked signs on the unit box without rejecting
a caller's inconsistent box declaration. The original source, proof and report
are preserved. The corrected API explicitly accepts only declared unit boxes,
validates dimensions and coordinate symbols, and rejects reversed geometry
bounds. Other boxes require the exact affine normalization in Section 1.
New negative controls are recorded in controls_corrected.json; the separate
interface_review_finding.md records the finding without rewriting the first
run. The original unit-box mathematical replay was valid; its interface had
not enforced that scope.

The actual advance is an executable certificate checker, an exact regional
deletion/reconstruction theorem compatible with the full strict decision
construction, and a large explicit synthetic compression. Finding useful
certificates for complete regions of the original optical problem and
controlling the remaining guards/supports are still required. No major
target is marked complete.
