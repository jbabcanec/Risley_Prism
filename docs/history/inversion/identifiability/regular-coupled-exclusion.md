> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md)

# Coupled finite-scan certificates with parameter-dependent cofactor weights

September 17, 2026. Symbolic mathematics, primary-source reading and exact
rational/synthetic algebra controls only. No optical evaluations, inverse
decisions, new scan fixtures, archive inputs or recovery campaigns. HANDOFF.md
and the latest DIARY.md were read. T10 remains deferred.

## 1. What changes

The four affine unknowns are shared by every sample and both axes. A fixed
numerical dual weight can lose this structure when it must cover a broad
nonlinear parameter region. Cofactors supply weights depending on the same
unknown parameters, canceling all four affine columns identically before
forming bounds. This gives:

1. A complete finite family of division-free inequalities eliminating the four
   affine unknowns while preserving their original priors, including all
   observational rank deficiencies.
2. Direct native coordinate-bound certificates from coupled observations,
   with exact deterministic noise propagation and full fiber reconstruction.
3. A sharp limitation of fixed output duals: a positive-source-gain, rank-four
   synthetic family has minimum residual exactly 1/6 on a whole interval,
   while its target lies inside the convex hull of attainable outputs.
   A single cofactor certificate excludes that interval at allowance 1/8.

The general linear-algebra completeness principle is classical, not a new
theorem of convex geometry. Its specialization and its parameter-dependent
certificate use are the contribution here. It is stronger than the preceding
fixed-weight regional relaxation; it is not stronger than an exact affine LP
at one fixed q. No useful bound on any actual optical instance is claimed.
Verifying signs of the composed optical expressions on a large nonlinear
region remains an important unresolved calculation.

## 2. Exact full18 observation bands and identity-row augmentation

Let q contain the fourteen original nonlinear coordinates. The remaining
unknowns, in their original native units, are

    ell=(d_W, gap, p_x, p_y) in C
        =[50,200] x [2,15] x [-5,5] x [-5,5].             (1)

For each retained scalar observation i=(axis,time), the exact optical transfer is

    F_i(q,ell)=beta_i(q)+a_i(q) ell,
    a_x=(T_x,J_x,K_x,0), a_y=(T_y,J_y,0,K_y).              (2)

Here K is the positive source gain on the strict branch, T is the final air
slope, J is the common-gap coefficient, and beta=6Kb+3H. All depend on the
same q and shared rotors. Neither prism order nor any parameter value is
supplied from truth. This is the exact representation proved in
RAY_TRANSFER_ELIMINATION.md and OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md.

For measured values y_i and valid deterministic allowances eta_i>=0, set
b_i=y_i-beta_i and require |a_i ell-b_i|<=eta_i. Append four more rows:

    a_(m+j)=unit_j,
    b_(m+j)=(125,17/2,0,0)_j,
    eta_(m+j)=(75,13/2,5,5)_j.                            (3)

Call the augmented (m+4)-by-4 matrix B(q), its band centers b(q), and its
nonnegative band radii e. It has column rank exactly four for every q,
regardless of the optical rows. No hypothesis about the rank of an optical
Jacobian or observation submatrix is being added.

## 3. Complete elimination by five-row cofactor inequalities

For every ordered five-element row subset I=(i_1,...,i_5), let

    v_(I,r)(q)=(-1)^(r+1) det B_(I without i_r)(q),
    C_I(q)=sum_(r=1)^5 v_(I,r)(q) b_(i_r)(q),
    E_I(q)=sum_(r=1)^5 e_(i_r) |v_(I,r)(q)|.              (4)

The sign convention is immaterial for the absolute comparisons below.
Laplace expansion gives v_I^T B_I=0 identically in q and
C_I=det[B_I,b_I] with the corresponding column convention.

**Theorem 1.** At every physically admissible q, including the closed outer
branch when its coefficients are defined, the full compatible affine fiber
is nonempty if and only if

    |C_I(q)| <= E_I(q) for every five-element I.           (5)

Every determinant and every zero in (5) is retained literally. A five-row
matrix of rank less than four has v_I=0 and gives the valid vacuous condition
0<=0. Such subsets do not justify discarding smaller nontrivial dependencies.
Those dependencies occur in other five-row subsets as follows.

Necessity follows by multiplying the five bands by v_I. For sufficiency,
the interval-box/subspace alternative says that a box disjoint from Im B
is separated by a support-minimal nonzero vector of ker B^T. Such a circuit
has c<=5 nonzero entries and its c rows have rank c-1. Extend their span to
rank four with 5-c further rows, possible because B includes the identity.
The resulting five-row matrix has a one-dimensional left kernel equal to
that circuit with zeros on the added rows. Its cofactor vector is nonzero
and proportional to the separator, violating (5). This proves sufficiency.

The interval-box alternative used here is Theorem 3 of
[Rockafellar, The elementary vectors of a subspace of R^n (1969)](https://sites.math.washington.edu/~rtr/papers/rtr020-ElemVectors.pdf),
pages 111--112. It follows by separating a box from a subspace and decomposing
the separator into support-minimal vectors without sign cancellation
(Theorem 1). We apply this existing result to the exact optical affine fiber.

Consequently no source, geometry, zero-wedge or collision rank stratum is
silently removed. In particular, testing only five optical rows is not
complete: the four prior rows in (3) and smaller circuits represented through
them are essential.

### Exact affine residual formula

If the optical allowances share a common value R while the prior radii in
(3) stay fixed, put

    n_I(q)=sum_(optical rows in I) |v_(I,r)(q)|,
    p_I(q)=sum_(prior rows in I) e_(i_r)|v_(I,r)(q)|.

For every nonzero v_I, n_I>0: the four identity rows alone are independent.
The exact best full-prior affine residual is therefore

    R_C(q)=max_(I:v_I nonzero)
              max(0, |C_I(q)|-p_I(q))/n_I(q).             (6)

This is an exact finite maximum, not a fitted residual or statistical scale.
Near a vanishing cofactor vector, use (5) directly instead of dividing by
n_I. The compact primal four-variable LP remains a stable fallback. Formula
(6) must not be interpreted as a uniform lower bound on its denominators.

## 4. A regional certificate whose weights track q

For a whole nonlinear region Q, choose a five-row subset I. If an exact
symbolic, rational interval, or other sound bound proves

    inf_(q in Q physical) [C_I(q)-E_I(q)] > 0,             (7)

the complete full18 region Q x C is excluded. The negative orientation works
as well. Compute C_I before enclosing its terms: its determinant contains
cancellations between the optics, shared geometry and observations. Enclosing
each v_i b_i separately can throw that information away again.

This differs from freezing numerical dual multipliers at one q. The weights
v_I(q) cancel B(q) for every q in the region. No parameter-space diameter,
reference truth, positive residual gap assumption, or physical midpoint is
needed to state or verify (7). The verification itself can still be difficult;
having an exact formula is not evidence that its global sign is easy.

If one certificate fails, a cover by several certified regions/circuits may
work. Pointwise infeasibility does not imply that the same circuit has a
positive margin everywhere. Exhaustively listing binomial(m+4,5) subsets is
not proposed as a practical algorithm. A small selected circuit can give a
sound exclusion; completeness requires accounting for all remaining cases.

## 5. Native bounds and reconstruction, with exact observation noise

Take any four augmented rows S whose matrix M(q) has determinant Delta(q)>0
throughout a region Q. For a native coordinate j, let D_j(q) be det M with
column j replaced by the four band centers. Define

    E_j(q)=sum_(r=1)^4 e_(S_r)|cofactor_(r,j)(M(q))|.

Every compatible full fiber point satisfies

    |Delta(q)*ell_j-D_j(q)| <= E_j(q).                   (8)

Thus, for any proposed native bound c,

    D_j(q)-c*Delta(q)-E_j(q) >=0 on Q  => ell_j>=c,
    D_j(q)-c*Delta(q)+E_j(q) <=0 on Q  => ell_j<=c.         (9)

Strict inequalities give strict coordinate bounds. Negative determinant
orientation is handled by replacing (Delta,D_j) with (-Delta,-D_j) in (8),
leaving E_j unchanged. A determinant
that changes sign requires retaining both signs and its zero stratum; one
cannot divide it away merely because the optical roots are regular.

These are direct bounds on all four eliminated native coordinates. The
uncertainty terms are necessary: inserting the observed center values into
Cramer's rule as exact equalities would discard compatible noisy systems.
Full reconstruction remains the polytope of all original bands (2)--(3),
not the Cartesian product of separate coordinate bounds. At zero allowance,
an invertible four-optical-row matrix determines ell exactly as D_j/Delta;
all other rows and all original priors must still be checked.

### Two axes and two times: an explicit optical factorization

Select rows x1,x2,y1,y2 and write their optical coefficients as (u,v,h).
Define, separately for a=x,y,

    U_a=h_(a1)u_(a2)-h_(a2)u_(a1),
    V_a=h_(a1)v_(a2)-h_(a2)v_(a1),
    Z_a=h_(a1)b_(a2)-h_(a2)b_(a1),
    eps_a=h_(a1)eta_(a2)+h_(a2)eta_(a1).                  (10)

Positive source gains give

    |U_a*d_W+V_a*gap-Z_a| <= eps_a.

Put Delta_2=U_x V_y-U_y V_x. The four-row optical determinant is exactly
-Delta_2 in row order x1,x2,y1,y2. With

    D_d=Z_x V_y-Z_y V_x, D_g=U_x Z_y-U_y Z_x,

every compatible system obeys

    |Delta_2*d_W-D_d| <= |V_y|eps_x+|V_x|eps_y,
    |Delta_2*gap-D_g| <= |U_y|eps_x+|U_x|eps_y.             (11)

These combine both observed coordinates and shared geometry. They do not
introduce separate fitted distances for the two axes. Equation (11) is
division-free; applying (9) still requires a verified determinant orientation.

## 6. A sharp synthetic barrier for fixed output duals

This section is an algebraic control of the certificate mechanism. It is
explicitly **not a claimed realizable optical family**. Its coefficients have
the exact two-axis source pattern and positive unit source gains, and its four
affine coordinates retain precisely the native rectangle (1).

Let q vary throughout [-1,1], and define five output rows

    F_x1=d_W-125+p_x,
    F_x2=q*(d_W-125)+(gap-17/2)+p_x,
    F_x3=p_x,
    F_y1=gap-17/2+p_y,
    F_y2=p_y.                                             (12)

The target is y=(0,1,0,0,0). The matrix of four affine coefficients has rank
four for every q: rows x1,x3,y1,y2 have determinant of absolute value one.
The five-row cofactor vector, up to a nonzero constant, is

    v(q)=(-q, 1, q-1, -1, 1).

It satisfies v^T A=0 and v^T(y-beta)=1 identically in q, while

    ||v(q)||_1 <=6 on [-1,1].                              (13)

Hence every fit has maximum residual at least 1/6. The lower bound is attained
at q=-1, d_W=125-1/3, gap=17/2+1/3, p_x=1/6, p_y=-1/6: every residual has
magnitude 1/6. The full global residual is therefore exactly 1/6. At allowance
1/8, one parameter-dependent certificate has surplus at least
1-6/8=1/4 over the entire interval, without any parameter subdivision.

Nevertheless y is the midpoint of two attainable outputs. Choose
(q,d_W)=(1,126) and (-1,124), and set gap=17/2,p_x=p_y=0. Their outputs are
(1,1,0,0,0) and (-1,1,0,0,0). Both use interior prior values for the four
affine coordinates. Therefore every fixed linear functional L obeys

    L(y) <= sup_(q,ell) L(F(q,ell)).                        (14)

No fixed output hyperplane can separate the data from this family, even if
its support bound is computed exactly. Any relaxation containing the convex
hull of attainable outputs must retain this false explanation. Allowing noise
does not repair that convexification failure. The cofactor certificate
succeeds because it keeps the common q inside its signed weights.

This is a barrier to one fixed output dual/global output convexification,
not to LP methods in general. Parameter partitioning, parameter-dependent
duals, or lifts retaining the relevant nonlinear relations may overcome it.
It does not prove that existing optical LP relaxations fail on a given scan.

## 7. Two compositional traps specific to this inverse

**Regular non-returning scans need not supply an invertible optical pivot.**
Suppose only the first prism has a nonzero wedge, while the second and third
are flat. Their speeds can still be arbitrary nonzero non-returning values;
their zero wedges remove their time-dependent optical action. For a flat prism
A=1 and the incoming air slope is unchanged. Consequently the exact full-trace
columns satisfy J=2T. Changing gap by delta and d_W by -2delta therefore
preserves every observation while all other parameters remain unchanged.
This occurs inside a strictly regular small-wedge family and can have a
nonconstant scan. Thus a fixed four-optical-row Cramer chart cannot cover all
regular cases. Identity augmentation in (3) and the full band representation
handle the rank loss without inventing a unique geometry.

**Conditional terminal-face uniqueness cannot simply be added as two further
eliminated coordinates.** Solving a last face from one observation at fixed
upstream ray, index and distances makes that face a function of the still
unknown geometry/source coordinates. Substitution generally destroys their
affine dependence. Conversely, after Cramer reconstruction ell=ell(q), changing
the last face also changes compensated upstream position and distances. Its
total derivative includes those changes and need not inherit a partial
derivative sign holding at fixed nuisances. Combining both steps needs a
separate Schur-complement or global injectivity argument. It does not justify
declaring an automatic 18-4-2=12 dimensional search.

## 8. What remains and evidence

The nonlinear coordinates q remain free, coupled and subject to every
original physical/rotor constraint. Formula (5) eliminates the affine
existential quantifier exactly; it does not solve the remaining fourteen-variable
inequalities. The next substantive requirement is an observation-dependent
positive cofactor combination or determinant bound on a sizeable physical
region that survives the existing lag and amplitude tests. No such optical
region has been evaluated in this mathematical pass.

The useful output here is a more expressive complete certificate family, an
exact native-bound mechanism, and a sharp barrier showing why frozen dual
weights can fail even with positive gains and perfect affine rank. It supplies
neither complete confinement nor a useful all-case runtime guarantee.

Reproducible exact algebra controls are in
experiments/regular_coupled_exclusion_controls.py, with exclusive evidence in
experiments/results/regular_coupled_2026_09_17/controls.json. They check
cofactor identities, two-axis determinant factorization, circuit criteria
against independent exact vertex feasibility, lower-rank observation cases,
noise/native-coordinate propagation and the synthetic global 1/6 barrier.
No existing frozen source or shared research log is modified.

Independent mathematical review found no substantive issues. A wording
correction makes the negative-determinant orientation explicit. The original
proof and its 113-check report remain preserved as proof_initial.md and
controls.json in that evidence directory; review_v2.json binds the clarified
final proof. No controls were rerun for this algebraically identical wording.
