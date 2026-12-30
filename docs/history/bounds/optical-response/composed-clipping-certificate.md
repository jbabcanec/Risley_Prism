> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COMPOSED_CLIPPING_CERTIFICATE_2026_09_27.md)

# Exact contraction certificates for the data update composed with clipping

There is now an exact, finite certificate test for a three-coordinate data
update followed by the wide-angle prefix retraction. It optimizes the
weighted maximum norm instead of imposing the earlier universal coordinate
scales. Its hypotheses are global nonnegative coordinate-difference bounds
for the actual update; it does not manufacture those optical bounds.

The read-only application to the saved five-degree proof is decisive:
**all 637 existing Euclidean certificates pass, but every absolute matrix
obtainable by the stated per-column conversion fails every weighted maximum
norm.** Its best possible factors range from 1.14190445 to 1.72165815.
The previously proved worst Euclidean factor remains .994877952. Thus
optimizing weights after discarding the collective covariance cannot extend
that proof. New signed/correlated update bounds are required at fifteen
degrees; the theorem below says precisely what a scalar-matrix route needs.

No forward optical response, sampled rotor-state sequence or inverse
iteration was evaluated. The saved physical cover is unchanged and its
known SHA256 is checked before the audit.

## 1. The direct composed difference envelope

Suppose G is the actual proposed three-coordinate update and, for all
feasible x,y in its declared domain,

    |G(x)-G(y)| <= M |x-y|,

componentwise, with a proved nonnegative 3x3 matrix M. Local Jacobian
enclosures on a nonconvex domain do not automatically imply this hypothesis.
Suppose the endpoint differences of the prefix retraction P satisfy the
global bounds already derived in the wide-angle operator note, with
nonnegative couplings a=L21, b=L31, c=L32. The coordinates and scales used
for M and these couplings must agree.

Scalar clipping obeys the median maximum inequality. Consequently, for
z=|x-y|, differences of T=P composed with G are bounded recursively by

    H1(z)=M1*z,
    H2(z)=max(M2*z, a*H1(z)),
    H3(z)=max(M3*z, b*H1(z)+c*H2(z)).                (1)

Here Mi denotes row i. This uses differences of the already updated/clipped
prefix; it does not multiply a blanket Lipschitz bound for P by a blanket
bound for G. Flattening (1) gives the finite row families

    R1={M1},
    R2={M2,a*M1},
    R3={M3,b*M1+c*M2,(b+c*a)*M1}.                   (2)

Then H_i(z)=max_{r in Ri} r*z. These are at most six rows and at most six
matrices obtained by independently choosing one row in each Ri. Call that
finite matrix family A. It is an independent-row-uncertainty family. Some
row choices may not represent actual simultaneous optical derivatives;
they represent the declared conservative difference envelope.

For any w>0,

    q(w)=max_i H_i(w)/w_i

is a valid contraction bound in ||v||_w=max_i |v_i|/w_i. If q(w)<1,
T contracts on its complete feasible domain. This is an inner-fiber theorem
only if G is an inner-fiber update; no conclusion about all18 parameter
contraction across ambiguous fibers follows. A projected feature fixed point
also requires a separate full-record compatibility argument.

## 2. Necessary and sufficient criterion for this comparison envelope

The sharp weighted-maximum bound obtainable from (1) is

    inf_{w>0} q(w) = max_{A in A} rho(A).            (3)

The infimum need not be attained, particularly with reducible policies.
Strict contraction exists if and only if the right side is less than one.
More generally, a strict bound below a given q0>0 exists if and only if
every policy matrix has spectral radius below q0.

A short proof handles nonnegative and reducible matrices without an
unstated positivity assumption. For every positive w, A*w<=H(w), so each
rho(A)<=q(w). Conversely perturb every policy by epsilon*ones*ones^T.
The resulting H_epsilon maps the nonnegative simplex continuously to
strictly positive vectors. Normalizing its output and applying Brouwer
gives a positive eigenvector. At that vector select each maximizing row;
it is a positive policy matrix eigenvector, so the eigenvalue equals that
policy's Perron root. All other policy roots are no greater by comparison
with the same vector. Thus the eigenvalue is the largest perturbed policy
root. Letting epsilon decrease to zero and using continuity of finitely
many matrix spectral radii proves (3).

This is the applicable nonlinear Perron/Collatz-Wielandt principle. A
primary source for the related independent-row spectral result is Vladimir
Kozyakin, **Hourglass alternative and the finiteness conjecture for the
spectral characteristics of sets of non-negative matrices**,
[arXiv:1507.00492](https://arxiv.org/abs/1507.00492), especially Theorem 1.
The [full primary text](https://ar5iv.labs.arxiv.org/html/1507.00492) was
read on 2026-09-27. That theorem is stated for positive compact row families;
the explicit epsilon argument above supplies the nonnegative extension
needed here. General matrix families do not have this one-policy spectral
property, so arbitrary correlated derivative sets must not be silently
treated as independent-row families.

## 3. Exact rational implementation and witnesses

`risley_lattice/composed_clipping_certificate_2026_09_27.py` accepts rational
M, (L21,L31,L32) and a rational threshold 0<q0<=1. It uses no floating
eigenvalue decision and no trusted LP status.

A positive certificate is a rational w with every row inequality

    (q0*e_i-r)*w >= 1,  r in Ri,    and w_j>=1.

Any strict feasible weight can be scaled to satisfy these constraints.
The polyhedron has a vertex whenever it is nonempty: coordinate lower
bounds remove lines, and minimizing the sum of coordinates has compact
sublevel sets. Exhausting its at most 84 candidate three-row vertices
therefore decides feasibility exactly. The returned actual q(w)<q0 is
recomputed with rational arithmetic.

If the weight system is infeasible, (3) supplies a policy A with
rho(A)>=q0. A nonnegative Perron vector belongs to the nonempty rational
polytope

    v>=0, sum(v)=1, A*v>=q0*v.

That polytope has a rational vertex. At most six policies and fifteen
candidate vertices per policy produce a rational obstruction witness.
Its meaning is independently elementary: if A*w<q0*w for a positive w,
compare v with t*w at a coordinate maximizing v_i/w_i; monotonicity gives
an immediate contradiction. Equality at rho(A)=q0 is included.

The module returns either a weight witness or a policy/vector witness.
Every returned witness is checked by a separate verification function.
Malformed witnesses, missing fields and Boolean policy indices are rejected.
Numeric inputs pass through Python Fraction: rational/decimal strings have
their stated exact value, whereas a floating input denotes its exact binary
value and supplies no outward-error guarantee. The caller must justify its
comparison bounds before invoking this arithmetic checker.
Threshold bisection yields a rational bracket for the optimum when it is
below one. Controls cover reducibility, zero matrices, exact equality,
large nonnormal transients, clipping-induced feedback, changes of coordinate
scale, and corrupted certificates.

An obstruction certifies that **this absolute comparison envelope** admits
no strict weighted-maximum proof. It does not prove that the actual optical
map is noncontractive: signs, correlations, inactive branch combinations or
other norms may improve the conclusion.

## 4. How much can optimized weights help?

Use the proved fifteen-degree/.01 couplings

    (a,b,c)=(650,208000,13000).

For the rational synthetic update having only M23=1/13200 nonzero,
the old universal scales (1,650,8658000) bound G by 111/110>1. The direct
composed test instead certifies the sharp factor 65/66<1, with substantially
smaller feasible scales. H1=0 and H3=(65/66)*z3 here; the large b term
never activates. This example quantifies a genuine rescue by composing
before optimizing. It is a nonoptical control, not a bound for our data map.

There are also unavoidable feedback thresholds in this envelope. In (2),
H2 contains a*M12*z2 and H3 contains both c*M23*z3 and
(b+c*a)*M13*z3. Hence strict contraction in ANY positive weights requires

    M12 < 1/650,
    M23 < 1/13000,
    M13 < 1/8658000.                               (4)

These are necessary, not sufficient. The last threshold is approximately
1.155e-7. Weight tuning cannot overcome a violation of (4). The enormous
universal endpoint constants are therefore a substantive limitation;
useful fifteen-degree certificates would likely need tighter endpoint
couplings on proved regions, sharper directional update estimates, or a
method retaining correlations beyond an absolute scalar matrix.

The test does not assume G must contract in the previously fixed universal
weights. It should not be advertised as avoiding every possible optimized
nonexpansive metric for P: those related cone formulations may share the
same strict-feasibility threshold. The concrete improvement above is over
the fixed universal-weight test.

## 5. What the complete saved five-degree cover actually supports

The frozen report is
`experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_affine_cover4.json`,
SHA256 `5e190a04e2623105af5517b61d5e0550415cb04ef40a644b99f13f91ebca8264`.
It retains three relative slope radii r_i and the joint source-eliminated
record gain K, with rotor RMS square bound R2=211/400. The existing proof
gives

    q_Euclidean^2=K^2*R2*sum_i r_i^2.

Restricting that differential/difference estimate to a single coordinate
supplies the valid column bound ||D_i G||_2<=K*sqrt(R2)*r_i. A direct
componentwise conversion is therefore

    M_ji=c_i for every j, c_i=K*sqrt(R2)*r_i.

This rank-one matrix has exact Perron root sum_i c_i. Its optimized
weighted-maximum factor squared is

    q_absolute^2=K^2*R2*(sum_i r_i)^2.               (5)

At five degrees the entire wedge rectangle is already feasible, so the
appropriate clipping couplings are zero. No fifteen-degree coupling is
inserted into this audit. All calculations use the saved exact rational
r_i and K^2, making (5) an exact rational comparison without square-root
rounding decisions.

The executed audit verifies the report hash, 637 leaves and empty pending
list, and recomputes the saved q_Euclidean^2 on every leaf. All 637 remain
below one. In contrast every q_absolute^2 is strictly above one: the best
factor is approximately 1.141904453 and the worst 1.721658145. The worst
saved Euclidean factor remains approximately .9948779513. An explicit
policy obstruction is also replayed through the exact implementation.

This does not show that no stronger rowwise estimate can be derived from
the physical slope windows. It shows that **the specified safe column-to-
absolute-matrix conversion is insufficient in every saved cell**, and no
diagonal reweighting of that matrix can fix it. Its loss relative to the
collective bound is a factor sqrt((sum r_i)^2/sum r_i^2), close to sqrt(3).
Replacing the existing collective proof by this matrix would discard the
very covariance information that currently makes the cover succeed.

## 6. Concrete missing inputs at fifteen degrees

The next scalar-matrix test requires a proved global difference matrix for
the actual fifteen-degree proposed update, including the implicit clipped
source readout, transformed observations, rotor fitting, and all selected
feature correlations. A positive physical source derivative alone does not
prove that a signed fitted-constant functional is monotone; its fitted
source margin must be established or that readout must be redesigned.

The endpoint couplings must be expressed in the same coordinates as M and
hold between every pair in each claimed feasible domain, not only along
unjustified segments through a nonconvex wedge set. Once those inputs exist,
the exact test below is immediate and complete for this comparison class.
At present no saved fifteen-degree update matrix supplies them.

Even a successful inner contraction would still need full-record
compatibility/residual control, finite update arithmetic, and blind selection
of the remaining hardware and rotors. A residual-decreasing global method
could bypass parameter contraction, particularly where compatible hardware
is ambiguous. Neither ambiguity resolution nor full18 convergence is claimed.

## Reproduction

Run `python experiments/composed_clipping_control_2026_09_27.py`.
The source-hashed report
`experiments/results/constructive_turbo_2026_09_27/composed_clipping.json`
contains exact positive/negative witnesses, the saved-cover hash, and all
637 rational leaf comparisons. The control passes and makes zero optical
forward evaluations or inverse iterations.
