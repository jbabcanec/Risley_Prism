> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_AFFINE_EXTREMUM_COVER_2026_09_17.md)

# A complete affine atlas for native extrema, and its remaining nonlinear obligation

September 17, 2026. T5-only symbolic work. No optical forward or inverse calls,
observations, archive inputs, case searches or recovery runs. All eighteen
physical coordinates remain unknown. Frozen earlier artifacts are unchanged.

This note proves finite coverage of all attained native coordinate extrema by
four-active-band affine charts, including optical rank loss. A closed,
division-free completion of every chart preserves feasibility at zero
determinant. It does **not** compute those extrema, bound the difficulty of
their nonlinear equations, or complete T5. In particular, a complete atlas is
not a complete isolated-root enumeration.

## 1. Exact setting

Write the fourteen nonlinear native coordinates as q and the four affine
coordinates as ell=(d_W,gap,p_x,p_y). The original affine prior is

    C=[50,200] x [2,15] x [-5,5] x [-5,5].

At the retained samples, F_i=beta_i(q)+a_i(q) ell, with rows

    a_x=(T_x,J_x,K_x,0),   a_y=(T_y,J_y,0,K_y).

Set b_i=y_i-beta_i and e_i=eta_i. Append the four identity prior rows with
centers (125,17/2,0,0) and radii (75,13/2,5,5). Denote this augmented matrix by
B(q), and its total number of rows by n=m+4. Its column rank is four for every
q, even when the optical rows lose rank. Define

    P(q)={ell: |B_i(q) ell-b_i(q)|<=e_i for all i},
    S={(q,ell): q in D, ell in P(q)}.                       (1)

Here D is a compact nonlinear physical domain on which the coefficients are
continuous, and all sampled guards independent of ell are retained. The
moderate-observation theorem supplies such a domain whenever every retained
|y_i|+eta_i<=50: impose the proved positive transmitted-root lower bounds.
The theorem concerns that model and sampled physical validity; adding other
geometry-dependent physical rules would require adding them to (1).

Assume S is nonempty. It is compact, and every P(q) is a bounded polytope,
possibly empty or lower dimensional. Four affine priors remain constraints,
not calibrated inputs. See REGULAR_COUPLED_EXCLUSION_2026_09_17.md and
ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md for the underlying reductions.

## 2. Four active bands cover every native extremum

For a four-element row subset I and endpoint signs sigma in {-1,+1}^4, put

    M_I=B_I,  c_I=b_I+sigma*e_I,
    Delta_I=det M_I,   w_I=adj(M_I)c_I.                    (2)

For either determinant sign epsilon in {-1,+1}, define a chart by

    q in D,  epsilon*Delta_I>0,
    |B_k w_I-b_k Delta_I|<=e_k*epsilon*Delta_I  for all k. (3)

No division occurs in the chart tests. Reconstruct ell=w_I/Delta_I only on
this nonzero-determinant chart. Both determinant signs and every endpoint
sign are retained. At zero allowance, duplicate endpoint choices are harmless.

**Extremum-cover theorem.** The union of the lifted charts (3) is exactly the
set of vertices of all nonempty fibers P(q). Its projection onto q equals
the projection of S. Every minimum and maximum of every one of the eighteen
native coordinates over S is attained by a point in this union.

Proof. At a vertex of a bounded polytope in R^4, the active constraint normals
span R^4. Otherwise, a nonzero direction orthogonal to all active normals
permits sufficiently small displacements in both directions; the finitely
many inactive inequalities have positive slack. That contradicts being a
vertex. Choose four independent active band rows and their attained endpoint
signs. Cramer's rule gives (2)-(3). Conversely, a feasible point satisfying
four independent active row equalities is a vertex: any decomposition into
two feasible points forces both to satisfy those equalities and hence to
equal the same point. This argument also covers lower-dimensional fibers.

Every nonempty bounded fiber has a vertex. For a nonlinear-coordinate
extremum, first choose an attained optimizer q and then any vertex of P(q).
For an affine-coordinate extremum, optimize that linear coordinate over the
optimizer's fiber; a vertex of its maximizing/minimizing face attains the
same value. It is also a vertex of P(q). This proves all thirty-six claims.

For a fixed feasible q, the convex hull of its chart vertices reconstructs
the entire fiber P(q). Convex combinations across different q are not valid
reconstruction. Keeping the original bands is the simpler equivalent form.

There are at most 16*binomial(m+4,4) row/endpoint choices, each with two
determinant sign branches. This is an explicit finite atlas, not an execution
bound. For m=400 scalar observations, even the unfiltered row/endpoint count
is over seventeen billion. The theorem does not recommend listing them all.

### Individual chart limits do not invalidate coverage

A chart in (3) need not be closed, and its best value can be approached only
as Delta_I tends to zero. This is not a counterexample to the theorem.
Compactness of S supplies an attained global optimizer, and its fiber has
an optimizing vertex with some other nonzero active basis if necessary.
Completeness must consider that basis; it need not pretend every original
chart attains its own extremum.

## 3. Exact closed completion, with no zero-determinant ghosts

For each row/endpoint choice in (2), keep B unchanged and modify its band
centers and radii as follows:

    b'_i=c_i, e'_i=0 for i in I;
    b'_i=b_i, e'_i=e_i otherwise.                         (4)

The resulting fiber is the original fiber intersected with those four
endpoint faces. The replacement does not discard any original inequality:
an attained endpoint satisfies its original band. Identity rows in B still
give rank four, including when a selected identity band becomes an equality.

For every five-row subset J let v_J be its signed four-row cofactor vector.
The complete circuit theorem gives an explicit division-free description:

    Q_(I,sigma)={q in D:
      |sum_(j in J) v_(J,j)b'_j| <=
       sum_(j in J) e'_j |v_(J,j)| for every J}.          (5)

This is a compact set. It is exactly the projection of the feasible endpoint
face, not just an outer closure of (3). In particular, points at Delta_I=0
in (5) have an actual compatible affine point. Vanishing all five-row
cofactors on one subset does not waive the other subsets; the augmented
rank-four circuit theorem includes every smaller nontrivial dependence.

The finite union of the sets (5) is precisely the q-projection of S: every
feasible q has a vertex, and every completed chart is feasible by definition.
These completed sets may contain more points than the topological closures
of their nonzero-determinant charts, but every such point is valid.

At a rank-r endpoint face with r<4, take a vertex of that nonempty bounded
face. It has four independent active normals in the original band system.
A maximal independent subset of the selected rows can be extended by 4-r
further active rows. Thus at most four increases of affine rank restore a
nonzero basis at that fixed q. The selected dependent endpoint equalities
are retained as filters. This is finite pointwise rank coverage, not an
algorithm for selecting a feasible nonlinear q from (5).

For an affine objective, optimize it over the completed face before choosing
its vertex. Consequently rank restoration also preserves the extremal
objective value on that face. No observation rank or singular fiber is
silently discarded.

## 4. Why augmented identity rows do not give active-basis conditioning

The following example uses the exact two-axis row sparsity and positive
source coefficients. It is a synthetic affine family, not a claim that these
coefficients are realized by the optical model.

Use centered native variables z1=d_W-125, z2=gap-17/2 and original priors.
For a nonlinear scalar t in [0,1], let four outputs be

    (p_x, t*z1+p_x, p_y, t*z2+p_y),                       (6)

with zero target and zero allowance. Every source coefficient is one.
For t>0 the only fiber is (z1,z2,p_x,p_y)=(0,0,0,0), strictly inside every
affine prior face. Hence every independent active basis comes from those
four observational normals and has absolute determinant t^2. This can be
arbitrarily small.

Yet the matrix augmented by the four prior identity rows always obeys
det(B^T B)>=1 by Cauchy-Binet, since its identity minor equals one. That
lower bound concerns all rows, including inactive prior rows. It gives no
positive uniform lower bound on a maximum-volume **active** basis. At t=0,
the fiber expands to the geometry prior rectangle with p_x=p_y=0, and its
vertices use the geometry prior normals together with source normals.
They are still covered by Sections 2-3.

Even a continuous single-valued affine reconstruction need not exist.
Replace (6) by

    (p_x, t*z1-r+p_x, p_y, z2+p_y).                       (7)

Near (t,r)=(0,0), the projected compatible set contains r=t and r=-t.
For nonzero t the first path forces z1=1 and the second forces z1=-1.
No choice of a compatible affine point can be continuous at their common
limit. All coefficients are polynomial, the source gains remain one, and
the observational matrix has rank four away from t=0. One smooth fourteen-
coordinate reconstruction chart is therefore not supplied by these
structural properties alone.

## 5. Why a critical-point list is an additional theorem

On every nonzero chart, each native objective is q_j or w_j/Delta. The
remaining constraints in (3), the physical domain and all prior boundaries
must still be solved over fourteen nonlinear coordinates. Clearing a fixed
determinant sign is sound, but does not prove that the critical equations
have finitely many roots or that ordinary KKT conditions apply.

There is an immediate obstruction to a naive Fritz John enumeration using
the actual zero-noise band syntax. Any exact residual equation r(q)=0 is
represented by r<=0 and -r<=0. At every feasible point, equal positive
multipliers on these two inequalities and zero objective multiplier satisfy
abnormal Fritz John stationarity. Thus the candidate set can be the entire
feasible set, for every objective. Optical branch regularity does not fix
this cancellation.

Treating exact bands as equalities removes that syntactic redundancy, but
does not establish a constraint qualification for the reduced residuals.
For example, retain the four positive-gain rows in (6) at t=1, introduce
two free nonlinear coordinates (u,v) in [-1,1]^2, and add an x-axis row with
output p_x+v^2 and zero target. The compatible set has its affine variables
zero, v=0 and u arbitrary. After exact affine elimination, its nonlinear
equation is v^2=0. Its derivative vanishes on the whole feasible set, so an
abnormal equality multiplier makes every u in [-1,1] a candidate value for
maximizing u. The true extrema remain only -1 and 1. Replacing the equation
by its real-radical equation v=0 repairs this example; proving and performing
such singular-stratum reductions in the full optical system is additional
work. This example is again synthetic and imposes no optical impossibility.

Generic critical-point or stratification algorithms can address these
phenomena. Invoking their existence would return to the already known exact
algebraic decision theorem. A useful new T5 result needs the actual remaining
nonlinear structure, a complete witness/exclusion mechanism, and coverage
of its singular and tolerance-equality cases.

## 6. T5 status and reproducible controls

The new result supplies an exact finite extremum atlas and a rank-safe closed
completion. It justifies neither a practical global localization nor a new
claim of full18 decidability. It does not close T5. In particular, the atlas
has not produced a global extremum or a compatible witness for an optical
observation contract. The missing computation is not affine reconstruction:
it is global nonlinear feasibility/extremization, including singular sets.

The accompanying exact scalar/synthetic controls check the chart signs,
Cramer reconstruction, active-basis degeneration, the Cauchy-Binet contrast,
closed-face compatibility at rank loss, and both abnormal-stationarity
examples. They do not evaluate optics or infer a population claim.
