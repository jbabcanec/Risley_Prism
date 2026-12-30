> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_MINIMAX_ATTACK_2026_09_17.md)

# Exact native accuracy becomes a five-affine slack problem

September 17, 2026. T5-only mathematical work and exact synthetic controls.
No optical forward evaluation, inverse decision, observation input, archive
read or case search. The original full18 prior, physical order and strict
native tolerance 0.001 are preserved. Earlier artifacts remain frozen.

The constructive result is a common representation for the previously
separate compatible-center decision. Once the native coordinate endpoints
and their attainment status are known, all eighteen accuracy inequalities
become linear coordinate faces in the existing algebraic charts. A single
additional slack is affine together with the four geometry/source variables.
The exact sign of its global optimum decides strict accuracy, including
equality, on the compact moderate-observation class. Its nonlinear dimension
remains fourteen. The same construction extends to nonattained endpoints by
putting slack only on strict faces and keeping weak faces unrelaxed.

This removes a variable native angular-radius optimization and a separate
quantified-center formulation. The companion
[finite algebraic construction](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md)
supplies the endpoint, attainment and final center computations through bounded
active optical blocks and exact algebraic limits. This note specializes its
nineteen-variable version to the actual native accuracy rule. Neither the
optical construction nor useful all-case execution has been demonstrated;
T5 is not closed by a finite construction with an enormous conservative bound.

## 1. Existing endpoint geometry, with exact coordinate charts

Let S be the nonempty compatible full18 set. Write a_j and b_j for its native
coordinate infimum and supremum. The complete arbitrary-center interval is

    b_j-tau_j < z_j < a_j+tau_j                           (1)

when both extrema are attained. If the supremum is not attained, replace
the left inequality by <=; if the infimum is not attained, replace the right
inequality by <=. This is the existing attainment-aware center theorem.
Compatible outputs must additionally belong to S. In the moderate-observation
class S is compact, so all its endpoint faces in (1) are strict.

Use the existing invertible algebraic physical coordinates x. Seven native
coordinates are unchanged. For every angular or speed coordinate,

    z_j = c_j atan(x_j),

where c_j=1/(pi*Delta) for speed, 360/pi for native phase, and 180/pi for
wedge or source angle. The rational base step Delta is chosen as in the
existing exact finite-timestamp representation. Let A_j and B_j be the
infimum and supremum of x_j over S. Monotonicity gives the native extrema;
their values need not themselves be algebraic, while A_j and B_j are.

For T_j=tan(tau_j/c_j), a nonredundant lower or upper face transforms to

    L_j=(B_j-T_j)/(1+B_j*T_j),
    U_j=(A_j+T_j)/(1-A_j*T_j).                            (2)

The strict/weak flag is unchanged. For an unchanged coordinate use
L_j=b_j-tau_j and U_j=a_j+tau_j. All retained constants in (2) are algebraic
for the declared exact input/tolerance contract. No numeric inverse tangent
or rounding of the native tolerance is used.

### Clip native faces before applying the tangent addition formula

Let [lo_j,hi_j] be the original native prior interval. A lower face lying
strictly below lo_j is redundant; an upper face strictly above hi_j is
redundant. At equality with a prior endpoint, preserve a strict face: replacing
it by the closed prior would change the accuracy question. A weak face at the
same endpoint is already implied by that prior. The original prior is retained
in every case. Do not move a strict redundant face onto the prior boundary.

If tau_j exceeds hi_j-lo_j, both accuracy faces are redundant. At equality
with that width, endpoint strictness can still matter. For a smaller positive
tolerance, lower-face clipping is determined by comparing b_j with
lo_j+tau_j, and upper-face clipping by comparing a_j with hi_j-tau_j. These
comparison constants lie inside the native prior, so their chart tests have
the original branch. Only a retained face inside the native prior is then
transformed by (2). This avoids applying tangent addition across a pole for
a large tolerance. For the fixed 0.001 target the original angular and speed
charts already have ample branch room, but the clipping rule is still exact.

An incompatible ordering of retained lower and upper bounds immediately
rules out a center under the appropriate open/closed endpoint convention.
This is an accuracy obstruction, not incompatibility of the observation S.

## 2. A slack whose sign is exactly the requested decision

Partition retained accuracy faces into strict and weak faces. Each face is
of the form

    g(x)=x_j-L_j     or     g(x)=U_j-x_j.

Define the feasible augmented set

    E={ (x,r): x in S, -H<=r<=1,
        g(x)>=r for every strict face,
        g(x)>=0 for every weak face }.                   (3)

Choose a fixed H large enough to make the lower slack bound harmless. For
the declared 0.001 prior, H=256 is sufficient: after clipping, retained faces
are within the prior; unchanged-coordinate widths are at most150, and all
transformed angular coordinates have magnitude below one. Empty sets of
strict faces are allowed; then r=1 is available at any weak-face-feasible x.

**Slack equivalence.** A compatible physical output meets all original
pointwise strict native accuracy conditions exactly when (3) has a point
with r>0.

Indeed r>0 implies every strict face and preserves every weak face. Conversely,
for a compatible accurate x there are finitely many strict face margins,
all positive. Their minimum, capped at one, is a valid positive r. If no
strict face exists, take r=1. The chart scales affect the numerical value of
r but not its sign. It is not a native error radius and must not be reported
as one. No coordinate or nuisance parameter has been supplied from truth.

If S is compact and the weak-face subset is nonempty, E is compact and its
maximum r_* is attained. Thus

    r_*>0 : compatible strict native recovery is possible;
    r_*<=0: compatible strict native recovery is impossible.        (4)

If the weak-face subset is empty, recovery is impossible separately. In the
compact moderate-observation case all retained faces are strict, so S nonempty
and H=256 guarantee E nonempty; (4) covers equality without a further open-set
existence question. If clipping removes all faces, r_*=1 as expected.

For arbitrary outputs replace x in S by the original prior rectangle; then
the face test is just an interval computation. Its positive result must not
be reported as a compatible-output result when S is disconnected.

## 3. The new variable is affine; the nonlinear dimension does not increase

Write x=(q,ell), with fourteen nonlinear chart coordinates and
ell=(d_W,gap,p_x,p_y). For fixed q, the original observation bands are

    |beta_i(q)+A_i(q)ell-y_i|<=eta_i.

In (3) put v=(ell,r). Observation rows have r coefficient zero. An affine
coordinate accuracy face has normal e_j-e_r or -e_j-e_r when strict, and
e_j or -e_j when weak. A nonlinear-coordinate strict face is the scalar
bound r<=q_j-L_j or r<=U_j-q_j. Its q dependence changes the right side,
not the affine dimension. Weak nonlinear faces simply restrict q.

Together with the original ell rectangle and r in [-256,1], these constraints
define a bounded five-dimensional polytope P_5(q), possibly empty or lower
dimensional. The full center problem is exactly

    maximize r over q in the original physical domain, v in P_5(q). (5)

Every attained global optimum of (5) has an optimizer at a vertex of its
five-affine fiber. Fix its q and maximize r on the fiber; an optimizing face
of a bounded polytope has a vertex, also a vertex of the full fiber. At that
vertex five independent active affine normals exist, including lower-
dimensional fibers. This is the same argument as the four-affine extremum
cover, now in dimension five. No convex combination across different q is
allowed.

Five-active-face Cramer charts therefore cover an optimizing point. Their
closed completion must keep the selected active equalities together with
all original inequalities at determinant zero, exactly as in the existing
four-affine completion. Singular bases are not discarded or inverted.

A pointwise complete circuit description is also available. Convert each
one-sided row to a finite band by using the valid lower or upper bound
provided by the compact v rectangle; reject a negative band radius. Append
the five identity prior rows. The augmented band matrix has rank five.
Every support-minimal left-kernel dependence has at most six rows, and any
smaller circuit extends to a six-row rank-five subset. The signed five-by-five
cofactor inequalities for all six-row subsets are therefore equivalent to
P_5(q) nonempty. This uses the same elementary-vector theorem as the existing
rank-four result. It is not an efficient-enumeration claim.

### The finite critical-candidate construction applies to this problem

Sections 2--6 of
[T5_GLOBAL_FEASIBILITY_ATTACK](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md)
establish independent-level regularity and finite saturated complex critical
systems, while preserving affine dependence on v. The center problem has
nineteen variables, so at most nineteen constraints are active on the
perturbed domain. Choose an optimal five-affine vertex; five active normals
form its affine basis. At most fourteen other active constraints remain.
Thus the center step has the same fourteen nonlinear coordinates as the
original extremum calculation, with a fifth affine coordinate and one
additional total active constraint.

Its finite quotient-algebra and univariate-root construction generates and
filters those candidates, including the exact standard-part and strict
specialization steps discussed below. There is no separate unspecified
compatible-center oracle after applying that construction.

The present slack structure sharpens its generic nineteen-variable bound.
A five-affine basis must contain a row with nonzero r coefficient. Every
original optical observation and physical guard has r coefficient zero;
therefore at least one active row is a center/slack cut requiring no optical
block. If there are s<=19 active constraints, at most s-1<=18 scalar optical
blocks are needed. With nine root variables per block, R<=162. Including
physical/slack variables, roots, Lagrange multipliers and saturation, the
unreduced kernel has at most

    19 + 2*162 + 19 + 1 = 363 variables.                  (6)

This improves the companion's generic 381-variable bound for this specific
query. Remaining samples are exact filters; the number of candidate supports
and the coefficients' algebraic degrees still grow with the record.

The affine structure also sharpens the isolated-candidate degree bound.
Let D=28(6K+7) be the companion's optical degree bound, and let s<=19 be the
number of active constraints. Group the fourteen nonlinear coordinates,
the five affine coordinates, the R root variables, and the R+s multipliers
by formal symbols X,E,Z,L. Write A=D*X+28*Z. The multihomogeneous degree
product, after the saturation-variable factor has been forced, is

    A^R (A+E)^s (A+E+L)^(14+R) (A+L)^5.

Root equations have no affine coordinates. Active constraint equations are
affine in them; stationarity in q or roots remains affine, while stationarity
in an affine coordinate is independent of them. The saturation product is
also independent of the affine coordinates. These facts justify the four
group bounds rather than a total-degree power in all 363 variables.

Taking the coefficient of X^14 E^5 Z^R L^(R+s) gives

    M_s <= C_5(s,R) * binomial(14+R,14) * D^14 * 28^R,
    C_5(s,R) = sum_(i=0)^5 binomial(s,i)
                 *binomial(14+R,5-i)*binomial(14+R+i,R+s). (7)

Out-of-range binomial coefficients are zero. To verify the coefficient,
choose E^i from (A+E)^s and E^(5-i) from the next factor. The remaining
multiplier factor is (A+L)^(14+R+i); taking L^(R+s) leaves A^(14+R).
At s=19 only i=5 contributes, so C_5(19,R)=binomial(19,5)=11628.
Use R<=9(s-1); the largest root count is162. Formula (7) bounds isolated
complex candidates for one active support, not root-isolation time, coefficient
growth or the full support enumeration. In particular, keeping rotor-index
growth in D^14 does not turn this bound into useful all-case execution.

These are proved construction bounds, not a claim that genericity follows
from physical regularity alone, or that such systems are practically solved.
The independent perturbations, denominator guards and ordered limits are
essential. Optimizing a variable native angular radius would not give this
same algebraic and affine problem.

## 4. Exact equality requires the standard part, even at regular roots

Let a compact compatible set be encoded by

    S={q: q(q-1)=0}={0,1},     tau=1.

Both native extrema are attained, so compatible accuracy requires q in (0,1).
The maximum slack min(q,1-q) on S is exactly zero. An arbitrary output q=1/2
would work, but neither compatible output does. The two polynomial roots are
regular: the derivatives are -1 and 1.

Relax the equality to |q(q-1)|<=epsilon. For every 0<epsilon<1/2, q=epsilon
is now feasible, with positive slack epsilon. Reading the sign of a positive
infinitesimal perturbed optimum would therefore falsely certify strict
accuracy, even though the original fiber has no singular root.

For compact outer relaxations E_epsilon containing E and converging to E,
the optimal slack converges to r_*. The lower inequality follows by retaining
an original optimizer. For the upper inequality, take perturbed maximizers,
extract a convergent subsequence in the common compact box, and pass to the
original constraints; its limit is feasible in E. This proves convergence
without a constraint qualification on E. Exact algebraic perturbation must
therefore read the standard part of the optimized slack and compare THAT
value with zero. A positive infinitesimal with zero standard part belongs
to the equality obstruction in the compact setting. Exact limiting optimizers
with positive limiting slack are genuine compatible accurate outputs.

## 5. Original strict domains require two different uses of limits

Outside the compact moderate-observation class, bounded S can have unattained
endpoints. The equivalence (3) remains valid with attainment-aware weak faces,
but a maximizing point need not exist. If the weak-face subset is nonempty,
sup r>0 is equivalent to existence of a positive-r witness; no attainment of
that supremum is required for this existential conclusion.

Endpoint VALUES must describe the full original S. A physical-floor family
S_delta with every strict guard at least delta can exhaust S as delta decreases.
For a bounded set, infima/suprema of the exhaustion converge to the full-S
endpoints. Any construction must prove this for the actual compatible set,
not substitute a raw closed optical graph containing critical ghosts.
Attainment of each limiting endpoint is then a separate original-strict
feasibility query. Only after those values and flags are fixed may (3) be formed.

The order is essential. Take S=(0,1], tau=1/2. Its true accurate-center
conditions are z>1/2 and z<=1/2, so no output works. But the floor-restricted
set S_delta=[delta,1] has strict center z=1/2+delta/2 for every delta>0.
Computing accuracy against S_delta and specializing delta positively produces
a false claim about S. It does not repair the full-S universal condition.

Conversely S=(0,2), tau=1 has the valid strict center z=1, despite both
supremum errors equaling one. Neither endpoint is attained, so (1) correctly
becomes the two weak equalities z>=1 and z<=1. Slack is not imposed on these
weak faces; (3) accepts z=1,r=1. A blanket compact/slack-all-faces convention
would falsely reject it.

After the full-S endpoints and flags are fixed, a strict-witness construction
may keep a primary positive infinitesimal physical floor delta, use much
smaller independent perturbations for candidate generation, remove those
smaller perturbations, and finally specialize delta to a positive real value
preserving every required sign. It must not take delta to zero when delivering
a strict physical witness. Every original strict condition needs this primary
floor, including the accuracy requirement r>0, represented by r>=delta.
The weak face inequalities remain non-strict. Merely retaining strict optical
guards while letting r vanish would not certify the requested output.
That existential construction is compatible with
(3); it does not replace the endpoint-limit and attainment steps above.

## 6. What changed, and what still has to be computed

The compatible-center question is now a concrete five-affine optimization
with fourteen nonlinear coordinates and an exact sign rule. The same
finite-candidate construction used for native extrema addresses it through
five affine basis rows and at most fourteen additional active constraints.
The original 0.001 rule is preserved through algebraic chart shifts; equality,
disconnected fibers and nonattained endpoints have explicit semantics.

This is a positive structural reduction of the center step and a concrete
algebraic construction in theory, not a completed global optical computation.
The companion construction computes the original extrema, attainment queries
and final positive-slack witness query with its exact sign and limit rules.
It has not been executed on an optical observation, and its conservative
finite bound supplies no useful all-case cost. No new optical classification
or T5 completion is asserted here.

Exact synthetic controls accompany the note. They check tangent-addition
identities and branch-safe clipping semantics, native strict/weak endpoint
cases, five-affine support examples, a disconnected compatible equality,
positive relaxed slack with zero original slack, and the physical-floor
counterexample. They evaluate no optical model or observation instance.

The first invocation used the bundled Python interpreter, which lacked SymPy
and stopped at its import before any control ran. The initial source, note
and import-error record are preserved in the minimax results directory.
The existing system Python311 with SymPy1.14.0 runs the final controls;
no mathematical condition was weakened to address that environment error.
