> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_RECORD_ATTACK_2026_09_27.md)

# Finite terminal-speed projection from the complete moving record

September 27, 2026. Mathematical construction and nonoptical controls only.

The exact terminal-rotor reduction of September 17 left a specific finite
subproblem open: project the noisy intersection of 200 rotating normal
rectangles onto the unknown terminal speed, without deleting zero wedges,
speed collisions, tangencies, or isolated feasible speeds. This note supplies
an explicit finite event construction for that subproblem. Its polynomial
degrees depend linearly on the record length, through *differences* of sample
indices. It does not solve the fifteen-coordinate upstream confinement
problem, or establish a useful all18 running-time bound.

The earlier free-coefficient approaches cannot simply replace this step:
the broad separated-speed prior already contains exact cubic design rank
loss, and the physical-coefficient constraints remain essential. This note
uses the physical terminal inverse and the exact rotor relation instead.

## 1. Precisely what is supplied and what is eliminated

Use the exact grid t_k=k/20, k=0,...,K-1, with K=200 in the native contract.
Fix the fifteen upstream coordinates xi defined in
[T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md).
They include n3, geometry and source variables, not just prisms one and two.
That note's guarded terminal inverse supplies exact rectangles

    R_k = [l_kx,u_kx] x [l_ky,u_ky]

of admissible projected terminal normal sines. Its hypotheses, including
the stated moderate-output condition for its unique inverse, are retained.
This note neither proves that inverse on a larger output class nor replaces
an attainable endpoint by an unattainable observation center.

Let omega=2*pi*N3/20, z=(s_0x,s_0y), and amax=sin(18 degrees). The exact
normal sequence is Rot(k*omega)z. For each wedge sign sigma, require

    |z| <= amax,
    |z_y| <= tan(18 degrees)*sigma*z_x.

These are a centered disk and two halfplanes. The two inequalities imply
sigma*z_x>=0. All four faces of every R_k, pulled back by Rot(-k*omega),
are also halfplanes. Thus, for each sign, terminal feasibility is exactly

    |z| <= R,    n_j(omega).z <= b_j,    j=1,...,m,             (1)

where R=amax, m=4K+2, and each normal is a UNIT vector

    n_j(omega)=(cos(beta_j-k_j*omega),sin(beta_j-k_j*omega)),
    k_j in {0,...,K-1}.                                      (2)

For rectangle rows beta is a multiple of pi/2. Sector rows have k_j=0
and algebraic unit components involving sin/cos(18 degrees); b_j=0.
The native terminal-speed interval is |omega|<=7*pi/20. No separation
from either upstream speed is imposed. The disk retains the full signed
eighteen-degree native wedge cap, hence includes the fifteen-degree target.
This is not a narrowing to the five-degree contraction family.

## 2. Four explicit event families

For distinct rows write

    rho_ij = n_i.n_j,
    D_ij   = det(n_i,n_j),
    B_ir   = b_i*rho_ir-b_r,
    T_ijr  = b_i*D_jr-b_j*D_ir+b_r*D_ij,
    C_ij   = b_i^2+b_j^2-2*b_i*b_j*rho_ij-R^2*D_ij^2.       (3)

D and rho involve the frequency DIFFERENCE k_i-k_j. Consequently:

* D_ij and B_ir have trigonometric degree at most K-1;
* T_ijr has degree at most K-1, despite involving three distinct rows;
* C_ij has degree at most 2(K-1).

The identity reducing T to frequency differences matters: expanding three
unrelated sine/cosine factors and charging their total degrees loses it.
Identically zero event functions are retained as persistent equalities;
they do not produce infinitely many events.

## 3. An exact Boolean feasibility criterion

The following four types of witnesses are necessary and sufficient for
INFEASIBILITY of (1). All strict and non-strict comparisons are literal.

1. One row misses the disk: b_i < -R.

2. An antiparallel pair has no common point:
   D_ij=0, rho_ij=-1, and b_i+b_j<0.

3. Two nonparallel rows jointly miss the disk:

       D_ij != 0,
       L_i = rho_ij*b_j-b_i >= 0,
       L_j = rho_ij*b_i-b_j >= 0,
       C_ij > 0.                                          (4)

   Here L_i=B_ji and L_j=B_ij. If one multiplier vanishes,
   the criterion still applies. Equality C_ij=0 is feasible
   for these two rows and must not be rejected.

4. Three halfplanes have a Farkas witness. Set

       lambda=(D_jr,-D_ir,D_ij).

   For either epsilon=+1 or -1, require epsilon*lambda>=0
   coordinatewise and epsilon*T_ijr<0. The strict final
   comparison already ensures the multiplier is nonzero.

Proof of soundness. Case 1 is the support function of the disk. Case 2
adds opposite halfplane inequalities. In case 3 let

    p=(b_j*J*n_i-b_i*J*n_j)/D_ij,

where J rotates a vector anticlockwise by pi/2. Then n_i.p=b_i and
n_j.p=b_j. The nonnegative L values give

    p + (L_i/D_ij^2)*n_i + (L_j/D_ij^2)*n_j = 0.

Thus p is the minimum-norm point of the intersection of those two
halfplanes. Also

    |p|^2-R^2 = C_ij/D_ij^2.

Case 4 follows from the two-dimensional cofactor identity
lambda_i*n_i+lambda_j*n_j+lambda_r*n_r=0 and lambda.b=T_ijr.

Proof of completeness. Apply planar Helly to the disk and all halfplanes.
An empty intersection has a witness of at most three sets. A witness of
three halfplanes either has rank two, giving the cofactor multiplier of
case 4, or has an inconsistent antiparallel pair, case 2. For the disk
and at most two halfplanes, rank-one normals reduce to cases 1 or 2.
Otherwise their closest feasible point is the origin, a perpendicular
one-row projection, or the intersection of both boundary lines. Only a
projection beyond the disk (case 1) or an intersection with nonnegative
KKT multipliers beyond the disk (case 3) can make the disk intersection
empty. This proves completeness, including lower-dimensional polygons.

This is an explicit elimination of the two initial-normal coordinates.
It is not an appeal to an unspecified quantifier-elimination oracle.

## 4. Equivalent small feasible witnesses

A feasible point can always be found among:

    z=0;
    z=b_i*n_i;
    z=(b_j*J*n_i-b_i*J*n_j)/D_ij, with D_ij!=0.             (5)

Check every original row and the disk for a proposed point. To prove
completeness, project the origin onto the nonempty polyhedron of all
halfplanes. The closest point has norm no larger than any feasible disk
point. If it is nonzero, either its active normals span one dimension,
giving a one-row projection, or two independent active rows identify it
as their intersection. This argument also handles equality-only lines
and singleton intersections.

For a one-row candidate, the other-row residuals are B_ir. For a pair
candidate, the residual in row r is -T_ijr/D_ij and its disk residual is
C_ij/D_ij^2. Thus the same event families control feasible witnesses.
KKT multipliers are unnecessary when checking a feasible candidate.

## 5. Exact finite speed projection

Let E contain both native speed endpoints and all zeros within them of
the NONZERO functions D, B, T and C in (3). On every connected open
component of the complement of E, every comparison in Section 3 has
constant truth value. Feasibility is therefore constant there.

Test one exact interior point of each component, and test every event
point separately. The resulting union of intervals and isolated points
is exactly the feasible terminal-speed projection for the chosen sign.
Union the two signs. Interval endpoints are included exactly when the
point test accepts them. This last step is required: exact rectangles
can specify an isolated speed, and disk tangency is not infeasibility.

The half-angle variable h=tan(omega/2) is finite throughout the native
interval, with

    |h| <= tan(7*pi/40),
    exp(i*omega)=(1+i*h)/(1-i*h).

Multiplying a degree-d trigonometric polynomial by (1+h^2)^d produces
a REAL polynomial of degree at most 2d. The multiplier is strictly
positive. Native events therefore have degree at most 796, over their
coefficient field; no denominators can vanish in this transformation.

If supplied native xi values, observations and allowances are rational,
the rotor and angle constants are algebraic (their arguments are rational
multiples of pi), as are all guarded optical roots and rectangle endpoints.
sin/cos(18 degrees) and tan(7*pi/40) are algebraic as well. Consequently
the finite event construction can use real-algebraic arithmetic with
root isolation and sign evaluation. The same assertion holds if these
constants are supplied directly as exact real-algebraic numbers.

IMPORTANT DEGREE SCOPE: 796 is the polynomial degree OVER the field
generated by those coefficients. It is not a bound on degrees after
eliminating all optical coefficients down to the rationals. That field
can be large. Nor does this paragraph replace an arbitrary real upstream
tuple by a rational tuple in a global completeness proof.

For completeness, a deliberately loose uniform number of interior event
roots is

    2(K-1) * [binom(m,3)+5*binom(m,2)].                    (6)

There is one D and one C per unordered pair, two B functions per pair,
and one T per unordered triple; C has twice the degree. At K=200,m=802,
(6) is 34,729,322,790. This is a finite SCALAR event bound, not a useful
runtime guarantee or a global all18 complexity result. Many events are
identically zero, repeated, outside the speed interval or unnecessary
for a particular certificate. No empirical event count is reported.

## 6. On-demand certificate continuation without a hidden termination claim

The full cubic-size event list need not be built before useful work.
At an exact test speed obtain either a feasible support from (5) or an
infeasible support from Section 3. Continue its explicit moving formula,
isolating only the roots of its validity guards. A feasible pair needs
its D,C and the T functions against the original rows; an infeasible
pair or triple uses only the guards for that small support. All these
guards belong to the SAME finite event family (3).

Maintain certified intervals, their endpoint status and the uncovered
intervals. Always process boundary points explicitly. At an event where
a selected denominator vanishes, classify the point directly and continue
with a different support on either side. Persistent determinant zeros
are exact degeneracies, handled by cases 1,2,4 or another feasible support.
For a guaranteed finite implementation, the unresolved complement can
always be refined with the remaining finite event family; the lazy
strategy is an acceleration of that construction, not a new assumption
of termination. A failed numerical proposal leaves its region unresolved.

A fixed numerical Farkas/separation multiplier can also certify a local
interval, but repeatedly choosing such fixed multipliers is NOT by itself
a finite traversal proof. Their guard polynomials vary with the chosen
test points, so a naive implementation can approach a boundary forever.
Use the moving support formulas above or anchor the traversal to the
fixed finite event family. No optical speed sweep has been executed.

## 7. Zero wedges, phases, collisions and the remaining bottleneck

If every R_k contains the origin, z=0 is feasible for every terminal speed.
This is exactly the zero-wedge branch; the terminal phase remains free
through its original prior. The algorithm must not return a selected
speed as an identified value on that branch. If the origin is excluded,
each accepted (omega,z!=0) gives the signed wedge and phase using the
original two-sector formulas. Equal or opposite upstream speed values
require no exceptional rule in this construction.

The new projection does not make the fifteen upstream coordinates known.
It does not change the exact equality DH=diag(1/F_m)DF from the earlier
terminal analysis, or make its rank an upstream identifiability theorem.
It cannot be composed by subtracting four affine variables after the
terminal substitution without a separate proof. The full-record input
contract, physical guards, native parameter priors and required final
residual certificate remain indispensable.

Therefore T5 and useful all18 inversion remain open. The concrete advance
is an exact, finite, degeneracy-preserving solution of the previously
unspecified terminal-speed projection, with explicit small-support
witnesses and event degrees. Its integration with a useful global upstream
operator remains the principal obligation.

## Evidence

`experiments/finite_record_event_control_2026_09_27.py` checks the exact
cofactor, projection, KKT and circle identities, the degree reduction,
the native algebraic constants and a synthetic rotor fixture with an
isolated feasible speed. It also checks that allowing zero in every
rectangle preserves the entire speed interval. These are nonoptical
algebra/planar controls; no scan, optical inverse or archive trial is run.

The fixed-speed rational implementation is
`risley_lattice/rotor_disk_feasibility.py`, with independent certificate
replay and control `experiments/rotor_disk_feasibility_control_2026_09_27.py`.
It accepts arbitrary rational halfplane normals; unit normalization is
needed only for the compact event formulas of this note. An incremental
projection supplies a point, a Farkas contradiction using at most three
rows, or a disk separator using at most two rows. The checker verifies
the original row combination and a strict Cauchy--Schwarz inequality.

Independent review of that module confirms why the boundary update is
valid: when a new halfplane excludes the old closest point, the new
closest point lies on the added line; restricting the earlier rows to
that line gives a scalar interval, and clipping the perpendicular foot
to that interval computes its minimum-norm point. Parallel-line and
empty-interval contradictions retain the original rows. The resulting
certificate is replayed independently before acceptance. The event
control additionally compares the unit-normal Boolean criterion above
against this checker on 500 exact rational systems.

`risley_lattice/rotor_event_projection.py` now executes a budgeted finite
event sweep for rational unit-normal coefficients. It builds the event
polynomials, isolates the roots of their common squarefree product, uses
gcd/Sturm signs at algebraic event points, and tests rational points in
the open cells. The report saves the exact isolating intervals, every
stratum's verdict, and the event-product coefficients. Exceeding the
explicit row or degree budget raises an unresolved result, not exclusion.

Four completed nonoptical sweeps retain, respectively, the isolated speed
h=1/2; the closed nonzero-width interval
[sqrt(39/161),sqrt(41/159)]; the entire zero-wedge speed interval; and a
persistent disk tangency. All 618 event/algebra checks pass. Synthetic
fixtures are explicitly separate from native algebraic caps. This
implementation does not yet handle the original optical algebraic
coefficient fields, nor does it implement lazy support continuation.

Reports are `experiments/results/universal_attack_2026_09_27/` files
`finite_record_event_control.json` and `rotor_disk_control.json`.
Exact real-algebraic event isolation for the original optical coefficient
fields has not been implemented or executed.
