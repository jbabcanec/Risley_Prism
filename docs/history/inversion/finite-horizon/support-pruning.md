> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_SUPPORT_PRUNING_2026_09_17.md)

# Rejecting whole active-support families by source geometry

September 17, 2026. HANDOFF.md, the latest DIARY.md and the preceding finite
global construction were read. This work uses exact symbolic and synthetic
algebra only. No optical evaluation, inverse decision, observation array,
archive input or recovery campaign is used. All fourteen nonlinear and all
four affine physical coordinates remain unknown.

The new mechanism rejects entire branches of active supports before solving
their polynomial critical systems. It uses the objective's normal cone, not
only active-row rank. The positive, separate x/y source gains reduce that cone
test exactly from four dimensions to two; the compatible-center version
reduces five dimensions to three. Supplied polynomial certificates have a
finite exact verifier. A synthetic many-row branch passes affine-rank and
mandatory-source tests but all its supports are rejected by one certificate.
This is an implemented certificate checker, not an optical support-search
implementation or a proof that the remaining search is useful. T5 stays open.

## 1. The objective provides a necessary condition on an entire family

Use the representation AFTER any certified deletion in
[T5_CONSTRAINT_COMPRESSION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_CONSTRAINT_COMPRESSION_2026_09_17.md).
Write its closed inequalities, including prior faces, as

    a_i(q) ell <= b_i(q), ell=(d_W,gap,p_x,p_y).             (1)

Rows depending only on q have a_i=0. Prescribed positive optical roots may be
included in q's representation; they introduce no affine unknown. For the
center problem include slack r in the affine geometry block, giving five
affine unknowns. Work with the primary strict floors, independent outward
levels and generic linear objective from
[T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md).
Here c denotes the affine part of that FULL perturbed maximizing objective.

Let a support-tree node require rows J, permit additional rows R, and exclude
all other rows from its possible active support. Set A=J union R. Suppose a
supplied direction d(q) proves, throughout the candidate region,

    a_i(q) dot d(q) <= 0 for every i in A,
    c dot d(q) > 0.                                       (2)

Then NO global maximizing support is a descendant of that node. At fixed q,
a maximizer of the full problem also maximizes c dot ell on its affine fiber.
The normal cone of a polyhedron is the nonnegative cone of its active outward
normals, including when the fiber has lower dimension. Thus

    c = sum_(i active) lambda_i a_i, lambda_i>=0.           (3)

Taking the dot product with d contradicts (2). Equivalently, the direction
in (2) is a feasible improving direction from a point with exactly those
active rows: finitely many inactive rows have strictly positive slack. The
normal-cone argument also works directly over the real closed infinitesimal
field. It requires neither nonlinear LICQ nor a bound on multipliers.

The normal-cone and LP-duality facts are classical; see the instructor's
[MIT linear-programming duality notes](https://courses.csail.mit.edu/6.854/16/Notes/n12-duality.html).
The contribution here is the source-specific cone reduction below, its use
as a whole-support-family certificate, and its exact integration with the
existing singular/strict construction.

For an existential query, maximize its generic objective: if the compact
floored set is nonempty, a maximizer exists. Consequently preserving all
maximizing supports preserves the witness construction. For a different
coordinate extremum, change c and recheck the certificate. One objective's
tree is not automatically valid for another objective or a minimization.

## 2. An exact two-dimensional cone test

Separate geometry u=(d_W,gap) and the two sources. The original optical
outward normals have the form

    sigma*(T_i,J_i,K_i,0), or sigma*(T_i,J_i,0,K_i),
    sigma in {-1,+1}, K_i>0.                              (4)

Source prior faces have K=1 and zero geometry part. Geometry prior faces
have zero source part. For the center query take u=(d_W,gap,r): source/slack
faces still touch at most one source, and all remaining faces belong to the
geometry-only group. Thus the following argument applies unchanged in
dimension l=4 or l=5.

The generic objective has c_px,c_py nonzero. Put s_a=sign(c_pa) and
d_a=abs(c_pa)>0. Orient source coordinate a by s_a and positively normalize
each source-bearing row by the magnitude of its source coefficient. Its
normal becomes either

    (p,+e_a), p in P_a, or (-m,-e_a), m in M_a.            (5)

P_a is the favored-sign group, M_a the opposite-sign group. Let G be the
geometry vectors of source-free normals. Zero vectors are harmless. Then

    c belongs to cone{allowed affine normals}

if and only if BOTH P_x,P_y are nonempty and

    c_u belongs to d_x conv(P_x) + d_y conv(P_y)
       + cone( G union {p-m:p in P_a,m in M_a,a=x,y} ).     (6)

An empty M_a contributes no difference generators. Formula (6) is exact,
including zero weights, rank loss and source prior faces. It uses all allowed
rows and does not fix any nuisance parameter.

Proof: for one axis let total favored and opposite nonnegative weights be
d_a+t and t. If t=0 their geometry contribution is d_a conv(P_a). Otherwise
write their normalized barycenters as pbar,mbar. Their contribution is
d_a*pbar+t*(pbar-mbar). Expand the last difference as a nonnegative sum of
pair differences by transporting the positive and negative masses. Conversely
each p-m comes from two nonnegative source-normal weights whose source parts
cancel, and d_a conv(P_a) supplies exactly d_a in that source coordinate.
Sum the two axes and the geometry-only rows. This proof works over the same
ordered field as the independent perturbations.

Thus the four-dimensional test is a polygon plus a cone in TWO geometry
coordinates. The center problem is the analogous three-dimensional test.
No assertion is made that q-space has shrunk: its fourteen coordinates still
control these moving polygons and cones.

### A certificate that does not divide by K

Choose a geometry direction h and scalars alpha_x,alpha_y satisfying

    h dot p <= alpha_a <= h dot m for p in P_a,m in M_a,
    h dot g <= 0 for g in G,
    h dot c_u > d_x*alpha_x+d_y*alpha_y.                  (7)

The upper restriction is absent if M_a is empty. Then

    d=(h,-s_x*alpha_x,-s_y*alpha_y)                        (8)

satisfies (2) in the original source coordinates. At fixed q, finite
polyhedral separation makes this test complete whenever c is outside the
cone. Regional certificates h(q),alpha_a(q) are sufficient; this note does
not assume that finding them is easy or that a fixed regional certificate
always exists.

For verification, use (2) directly in the ORIGINAL normals. Multiplying by
known positive optical denominators gives polynomial sign checks on the
prescribed root graph. No division by small K and no lower conditioning
bound on K are needed. Its strictly positive physical sign is still used in
the cone derivation. Boundary points with K=0 require their own unreduced
normal test; the original delta-floor construction keeps physical candidates
on the strict branch.

## 3. Rank, paired faces and mandatory source signs

Three inexpensive necessary tests precede (2).

First, a fiber vertex requires affine rank l. If either axis has no source
row, full rank is impossible. Otherwise divide each source row by its SIGNED
source coefficient and select one pivot (v_x,e_x),(v_y,e_y). Subtract the
corresponding pivot from every other same-axis normalized row. Elementary
row operations give the exact identity

    rank(all affine rows)=2+rank( geometry-only rows,
                         all same-axis differences ).     (9)

This reduces rank to a two-dimensional span ordinarily or a three-dimensional
span with center slack. A supplied nonzero annihilator of those differences
and geometry rows certifies deficient rank on a region. A mere small numerical
determinant never certifies it. Rank l alone is insufficient for (3).

Second, each axis must contain a favored-sign source row: positive d_a cannot
be formed from nonpositive source components. This is stronger than requiring
one row from each axis, but remains weaker than the complete cone test.

Third, original opposite half-bands cannot both be active after independent
outward relaxation. If the normals are a,-a and the original right-hand
sides sum to w>=0, the relaxed endpoint equalities would imply

    0=w+epsilon_plus+epsilon_minus>0.                     (10)

This includes w=0 exact bands and prior intervals. Labels alone are not a
certificate: the opposite-normal identity and nonnegative width must both
be verified. Query cuts or arbitrary guards must not be declared a pair
merely because they concern one coordinate.

With p genuine disjoint pairs and u unpaired rows, the exact number of
size-r subsets passing ONLY the paired-face rule is

    [z^r] (1+2z)^p (1+z)^u.                              (11)

Mandatory-sign and rank tests can reduce it further. Equation (11) is a
combinatorial bound, not a claim about realized optical critical supports.

## 4. A finite support tree with replayable rejected branches

For each objective and each member of a proved region cover:

1. Apply certified original constraint compression, keeping its reconstruction
   certificates; then assign fresh independent levels to retained rows.
2. Start a tree with required set empty and allowed set all retained rows.
   A node records required, optional and excluded row identifiers, and the
   capacity l<=r<=14+l. Split an unresolved row into include/exclude children;
   including one member of a proved pair excludes its opposite.
3. Reject cardinality failures, deficient possible rank, missing favored source
   signs, or a verified certificate (2) on the union of required and optional
   rows. Every descendant inherits the rejection. Keep the certificate and
   its EXACT allowed-row list; it cannot silently omit inconvenient normals.
4. At a complete surviving support use the existing finite critical-system,
   real-root and ordered-limit construction. Exhaustive split accounting and
   the certificates cover every omitted support.

This tree is finite without any success assumption about regional pruning:
unresolved branches eventually become finite leaves. The previous terminating
algebraic solver is the fallback. Certificate verification uses explicit
polynomial identities and signs, not an inner nonlinear decision oracle.
Finding short useful certificates, and the size of the surviving tree, remain
computational questions. This is not a new worst-case polynomial runtime claim.

### Perturbed regions and exact zero margins

Normal-cone pruning happens at the PERTURBED candidate stage. Its signs must
hold there, not only on the original region. A sufficient implementation uses
a fixed rational outer box Qplus containing every sufficiently small outward
relaxation of the original q-region, and proves (2) on Qplus. Polynomial
identities with exact zero persist; inequality signs on a tight face need not.
For example q>=0 permits -q<=0, but its relaxed version q>=-epsilon does not.
Do not use that original-region sign to prune perturbed supports.

The objective sign also includes all smaller generic objective perturbations.
A rational positive primary margin with an explicit small perturbation budget
is sufficient. Purely infinitesimal margins instead require an exact ordered
coefficient sign check. Failure to certify a sign means UNRESOLVED, never
rejection. Direct nonnegative Bernstein coefficients on a rational box give
one finite verifier; exact graph-ideal identities or supplied square/region
factor decompositions can extend it. Their search is not presumed complete.

This differs from original row compression: compression preserves the exact
unperturbed set before levels are assigned. It does not require the deleted
rows to follow between independent perturbations. Both procedures restore
all original strict and equality semantics through the prior ordered-limit
rules. Full-S endpoint values and attainment still precede the native .001
center query; no new tolerance convention is introduced.

## 5. Exact synthetic family replay

Let q's original region be [1/4,3/4], with certified perturbation outer box
[0,1]. All four affine coordinates keep their original intervals. Other
nonlinear coordinates can be free in their original boxes. Use 50 upper x
normals and 50 upper y normals. For i=1,...,50 set

    K_x=1+i*q/100, A_x=1+q/2+i/100, B_x=q+i/100,
    K_y=1+(51-i)*q^2/100, A_y=1+q^2/2+i/100,
    B_y=-q+i/100,
    a_x=(K_x*A_x,K_x*B_x,K_x,0),
    a_y=(K_y*A_y,K_y*B_y,0,K_y).                          (12)

K is positive, and both A values lie in [1,2] on the outer box. This is a
synthetic coefficient family with the optical source-column pattern; no
claim is made that it is realizable by prisms.

Consider the support-tree branch requiring the four prior normals

    -e_d, +e_gap, +e_px, +e_py,                           (13)

permitting all 100 normals (12), and permitting both sides of fourteen q
prior pairs subject to the paired-face rule. All other affine faces are
excluded in this branch. Its four required rows have determinant -1; both
favored source groups are present. Use objective

    c=(1,1/100,1/100,1/100), d=(1,0,-3,-3).              (14)

For every optical-pattern row a dot d=K*(A-3)<=-1; for the four required
normals the values are -1,0,-3,-3. Nonlinear-only faces have zero dot product.
Meanwhile c dot d=47/50>0. Thus a single certificate rejects the whole branch,
independently of every right-hand side. A further affine objective perturbation
of magnitude at most1/1000 in each coordinate leaves margin at least933/1000.

The number of distinct paired-compatible supports in this branch, all
containing its rank-four required basis and respecting the eighteen-row cap,
is exactly

    sum_(k=0)^14 sum_(j=0)^min(k,14)
                 binom(14,j)*2^j*binom(100,k-j).           (15)

The report stores this exact integer rather than labeling it an optical
speedup. A smaller exhaustive tree independently checks equality between
the listed descendants and the generating-function count. The controls also
replay the cone transport identity, compare rank before and after source
elimination, and reject deliberately corrupted certificates.

The side-effect-free API in experiments/t5_support_pruning_controls.py accepts
serialized rows and a direction, verifies every exact polynomial sign, and
returns the rejected-family claim with its row list. Running the file as a
script writes its frozen report under
experiments/results/t5_support_pruning_2026_09_17/. Importing it does not run
controls, write reports or import an optical model.

## 6. The remaining obstruction is visible

At the root node, all positive and negative affine prior normals are allowed.
Their cone is the whole affine space. Therefore NO normal-cone separator can
reject that root, regardless of observation data. A branch must first exclude
some normals, or a separate original-data implication certificate must remove
constraints from the representation. This precise barrier prevents a claim
that (2) alone makes the full global problem easy.

Likewise the regional moving cone can cross a rank or normal-fan boundary.
A failed fixed direction does not identify the boundary or prove infeasibility.
The exact leaf fallback remains necessary. The support family in (15) proves
that the certificate can discard a large, structurally admissible collection;
it does not measure a population of optical records or reduce every instance
to that collection. Useful full-prior optical confinement and an implemented
complete optical decision remain absent. No finish-line target is crossed off.
