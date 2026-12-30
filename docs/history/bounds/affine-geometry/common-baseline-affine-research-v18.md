> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md)

# A source-specific affine support reduction for the common baseline

September 27, 2026. **Recommendation:** factor the positive shared distance
out of the gain support before compiling the v18 actual-source dual. The
result is exactly affine in all four geometry/source coordinates. Their
whole-box support maximum can then be reduced to sixteen complete corner
expressions, without splitting rotor signs or fixing any hardware.

This is a concrete algebraic improvement to the next source compiler, not
an implemented optical bound or a new general convex-duality theorem. All
controls use free symbols and unrelated rational examples. No optical
expression, state, rotor, derivative, observation or contractor is evaluated.
Frozen v1-v17 and the stable v18 baseline module are unchanged.

## Primary-source check and prior scope

The retained Ryu--Boyd *A Primer on Monotone Operator Methods* (2016), printed
pp.5--6, gives the conjugate definition and the Fenchel equality for a closed,
proper convex function. The retained Ben-Tal--Goryashko--Guslitzer--Nemirovski
adjustable-robust paper was also checked through the repository's existing
primary-source audit. Its fixed-recourse and quantifier premises do not turn
the nonlinear optical coefficient family into an exact finite-vertex LP.
The existing v18 baseline note already proves the exact fixed-feature
projection and attaining dual; repeating that algorithm would add nothing.

For a focused primary author-source check, Stephen Boyd and Lieven
Vandenberghe's *Convex Optimization* (Cambridge University Press, 2004) was
retrieved from the [authors' full text](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).
Sections3.1.1 and3.2.3, printed pp.67 and80--81, supply the convex-combination
inequality and the pointwise-maximum/support-function rules. Section8.1.3,
printed pp.401--402, derives the projection dual

    maximize lambda*y - h_C(lambda),  ||lambda||_*<=1,

for a closed convex set C. A positive feasible dual value is a separating
certificate. The weak support inequality used below needs neither an
optimizer nor a strong-duality assertion. Retrieval URLs, SHA256 values and
the exact read scope are retained under
`tmp/common_baseline_affine_research_v18_2026_09_27/`.

The corner reduction below is an elementary consequence of affinity and
convex combinations, specialized to the actual v18 positive-distance
structure. It does not invoke X-Newton or Jaulin as new methods; v17 already
credits those. It also does not improve the existing generic profile merely
by changing its dual notation.

## The actual-source support is affine in Z

Write q for the fourteen nonlinear transformed coordinates and
Z=(d,g,p_x,p_y), with native d>=50. For fixed exact dual weights lambda_ka,
let w_a=sum_k lambda_ka. The actual source features and baselines are

    x_kaj=d*xi_kaj(q),              xi_kaj=A_j*u_kaj,
    B0a=p_a+(6+2g+d)*t_a+C_a(q),
    C_a=3*a_a*sum_j 1/sqrt(n_j^2-a_a^2).

The rowwise lower and upper gains m_kaj,U_j are fixed certified constants
on the current candidate class. In particular they may distinguish rows
with only a half-margin proof from directly output-qualified rows. They
must not vary implicitly with the point being enclosed.

The v18 support expression is

    H(q,Z)=sum_a w_a*B0a
             +sum_(k,a,j) max(m_kaj*lambda_ka*x_kaj,
                              U_j*lambda_ka*x_kaj).

Positive homogeneity, using the SAME d>0 in every feature, gives exactly

    S(q)=sum_(k,a,j) max(m_kaj*lambda_ka*xi_kaj,
                         U_j*lambda_ka*xi_kaj),
    beta(q)=sum_a w_a*(6*t_a+C_a),
    c_d(q)=sum_a w_a*t_a+S(q),
    c_g(q)=2*sum_a w_a*t_a,
    H=beta+c_d*d+c_g*g+w_x*p_x+w_y*p_y.                 (1)

No sign of a wedge, rotor component or lambda is assumed. Maxima remain
inside nonlinear coefficient S(q); the identity only moves the common
positive distance outside them. A negative-distance generic example breaks
this factorization, so its sign premise must be authenticated.

The stable generic baseline compiler allows arbitrary feature DAGs, for
which its piecewise-affine caution is appropriate. Equation(1) is a stronger
statement about its authenticated optical specialization. It is not a
license to apply affine corner logic to arbitrary caller-defined features.

## Exact corner theorem and the remaining enclosure problem

Let Zbox be one complete four-coordinate interval box, with positive distance,
and let V be its sixteen vertices, including duplicate vertices for singleton
coordinates if convenient. For each fixed q, affine barycentric interpolation
proves

    max_(Z in Zbox) H(q,Z)=max_(v in V) H(q,v).

For any nonlinear set Q on which the formulas are defined,

    sup_(q in Q,Z in Zbox) H(q,Z)=max_(v in V) sup_(q in Q) H(q,v). (2)

No convexity of Q is required. Extra physical/source constraints coupling
q and Z restrict that Cartesian product; (2) is then a safe outer upper
bound, not equality with the restricted feasible family. Corner points need
not themselves be physical candidates. The same unknown q must be retained
through each whole corner expression before taking its enclosure.

If each corner has a verified whole-Q upper bound U_v, then U_H=max_v U_v
is safe. Equivalently, a complete lower proof for -H may be reused with the
opposite sign. An omitted corner, a center-selected maximizing corner, or
separate independent copies of the same q do not prove the exact equality
(2). Independent coefficient enclosures still give safe outer upper bounds;
they can lose the proposed sharpening. At zero axis mass the corresponding
baseline cancels, but S(q) can still be negative;
choosing d_max unconditionally remains wrong. The sixteen-corner rule handles
that sign change without a case assumption.

A small nonoptical comparison shows a possible benefit. Let q in[1,2],
d in[2,3],g in[0,1],p in[-1,1], and take one generic unit weight with
baseline p-(d+2g)q, feature d*q and gain interval[1,2]. The exact support is

    H=p-(d+2g)q+max(dq,2dq)=p+(d-2g)q.

Its whole-box maximum is7. Natural separate interval evaluation of the two
terms gives upper11. The source-specific collection and complete corner
expressions attain7 here. This example is unrelated to the optical prior;
it proves a possible enclosure benefit, not a measured optical improvement.

## Concrete next implementation and unchanged obligations

An actual-source wrapper can reconstruct xi directly from the authenticated
rotor/amplitude chart and form(1), retaining the original candidate-domain
prefix. It should not infer affinity from a numerical division by d or an
unverified simplification of arbitrary DAGs. Existing structural affine
extraction can then process the q-only max atoms. Construct all sixteen
raw corner expressions, preserve shared q expressions and original domains,
and use an upper enclosure for every corner. A resource cap must leave a
missing corner unresolved unless an independent full-box bound is retained.

For a fixed dual, the existing strict separation test is unchanged:

    lambda*y-U_H > sqrt(N)*eta_x*||lambda_x||_2
                         +sqrt(N)*eta_y*||lambda_y||_2.

Original N, both error budgets, exact source/row association, native
fifteen-degree membership and qualification of every retained row remain
mandatory. The fourteen-dimensional q enclosure is still the main optical
obligation. A nonlinear union of possible records is generally nonconvex;
absence of a support separator cannot establish its feasibility or a global
inverse. The literature supplies the separation mechanism, while(1) removes
one avoidable affine-hardware dependency from the next optical certificate.
