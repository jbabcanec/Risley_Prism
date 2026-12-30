> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RMS_CURVATURE_TRANSPORT_V24_2026_09_27.md)

# Curvature and active-face transport of the original affine RMS profile

This v24 theorem gives a conditional, whole-nonlinear-cell lower bound for
the same original RMS objective used in v23. The four affine unknowns remain
jointly profiled; the fourteen nonlinear coordinates remain shared in every
coefficient and guard. No positive Gram floor is assumed on the full native
prior. A smaller-face version handles some singular full Gram matrices.
All controls are unrelated generic rational systems. No optical coefficients,
states, rotors, observations or numerical optical programs are evaluated.

The affine decomposition, convex duality, source-bound row compilation,
Taylor enclosures, fixed row-dual support and v23 ridge determinant are prior
work. The intended advance is a quantitative **source-verifiable curvature
and face-admission contract**, not a new elimination dimension or inverse
uniqueness theorem. Useful optical floors and separation gaps are still open.

## 1. Original objective and the fixed-preconditioner contract

Use v23's normalized full affine box x in [-1,1]^4 and exact shared source
coefficients C(q),b(q). With fixed nonnegative axis weights summing to one,

    f_q(x)=(C(q)x-b(q))^T W(C(q)x-b(q))
          =x^T G(q)x-2h(q)^T x+c(q),
    G=C^TWC, h=C^TWb,
    B=N*(lambda_x*eta_x^2+lambda_y*eta_y^2).

N is the original sample count per axis. Selecting rows does not replace
N or supply new error budgets. Actual source provenance, distinct sample/axis
ownership, all original domains and the extension's agreement obligations
remain mandatory. Positive weights imply G is positive semidefinite; an
arbitrary symmetric caller matrix does not acquire that property by fiat.

Choose one rational invertible matrix S, one rational m>0, an anchor x0 in
the cube and fixed nonnegative bound multipliers mu_plus,mu_minus. Fresh
whole-cell enclosures must prove

    E(q)=S^T G(q) S >= m I                               (1)

in positive-semidefinite order for every q in the declared cell Q. Then
G >= M=m S^{-T}S^{-1}>0. An exact sufficient contract for (1) consists of
all 32 polynomial inequalities

    E_jj - sum_(i!=j) sigma_i E_ji - m >= 0,
    j=1,...,4, sigma in {−1,+1}^3.                       (2)

Their conjunction is precisely symmetric diagonal dominance with diagonal
floor m. Indeed it implies E_jj-m >= sum_(i!=j)|E_ji|. Bounding each cross
term by 2|u_i u_j| <= u_i^2+u_j^2 proves u^T(E-mI)u>=0.
No sign of an off-diagonal entry is assumed, and no corner is omitted.
The same q, S and m must occur in all guards. Matrix S changes the quadratic
coordinates of the proof; it does **not** rotate or approximate the physical
cube. A failed, capped or zero-floor check is unresolved.

## 2. A no-ridge lower bound and its scale

Set

    e(q)=h(q)-G(q)x0+(mu_minus-mu_plus)/2,
    t0=mu_plus.(x0-1)+mu_minus.(-x0-1).

The Lagrangian f_q(x)+mu_plus.(x-1)+mu_minus.(-x-1) is at most f_q(x)
on the cube. Its gradient at x0 is -2e. Completion of the square and (1)
therefore give the uniform bound

    p(q):=min_cube f_q >= f_q(x0)+t0-e(q)^T G(q)^(-1)e(q)
                           >= f_q(x0)+t0-||S^T e(q)||^2/m.       (3)

There is no regularization penalty. The strict source surplus is

    m*(f_q(x0)+t0-B)-||S^T e(q)||^2 > 0                 (4)

over Q. It excludes the whole four-affine fiber over Q, not merely the
anchor. Equality survives. Any fixed nonnegative multipliers are sound;
complementarity at the anchor is useful for tightness but unnecessary for
validity. These expressions have degree at most four in the original C,b
entries, compared with the five-by-five determinant's degree at most ten.
This is algebraic degree, not a promised runtime or enclosure improvement.

For a quantitative cell statement, suppose q0 is an admitted reference,
x0 and these multipliers satisfy the **unregularized** cube KKT conditions
there, and rho bounds a declared normalized q-distance from q0. If verified
whole-cell estimates give

    f_q(x0) >= f_q0(x0)-L*rho,
    ||S^T e(q)|| <= K*rho,

then

    p(q) >= p(q0)-L*rho-K^2*rho^2/m.                 (5)

Thus an original weighted RMS gap g=p(q0)-B>0 persists whenever
L*rho+K^2*rho^2/m<g. The quadratic term is a **profiling-defect loss**;
the physical profile itself can vary linearly. A floor measured only at
q0 does not justify (5): (1) must hold over the same entire cell. No optical
reference or such L,K,m is evaluated in this work.

## 3. Why this is different from optimizing the ridge

Without genuine source curvature, replacing G by G+delta I gives the v23
charge 4delta. The elementary defect estimate adds K^2*rho^2/delta.
Their best possible combined envelope is

    inf_(delta>0) [4delta+K^2*rho^2/delta] = 4K*rho.

Fixed-delta quadratic transport is therefore not a uniform second-order
claim. A rational fixed preconditioner cannot manufacture missing rank.
For example, the all-flat normal-incidence stratum has native rank-deficient affine columns,
so no uniform positive four-dimensional floor follows on the full prior.

There is also a cheap ridge-free tangent bound. For g_q=2G(q)x0-2h(q),

    p(q) >= f_q(x0)-g_q.x0-||g_q||_1.                (6)

It is exact at a cube KKT anchor. This is ordinary box support/Fenchel
duality, related to the earlier fixed row-dual corner support; it is not
advertised as a new theorem. At x0=0 its penalty is 2||h||_1, at most
4||h||_2, so it dominates the optimized four-dimensional **isotropic ridge
defect estimate**. This comparison is not a dominance claim over the full
v23 ridge determinant, which uses the actual inverse curvature implicitly.
The gain in (3) requires proving and using actual curvature, rather than
relabeling that same linear-radius estimate.

## 4. Curvature on a smaller face, including singular full G

Partition coordinates into free F and active A. Fix x0_a=s_a in {−1,+1}
for a in A. Choose a rational invertible |F|-square S_F and m>0, and prove

    E_F=S_F^T G_FF S_F >= m I                         (7)

over Q, for example by all |F|*2^(|F|−1) signed diagonal-dominance guards.
The full G may be singular. The full positive-semidefinite Gram provenance
is nevertheless retained; (7) alone would not justify a convexity argument
for an arbitrary indefinite full matrix.

Define

    e_F=h_F-G_(F,all)x0, eta=S_F^T e_F, D2=eta^T eta,
    g=2Gx0-2h, z_a=S_F^T G_Fa, k_i=(S_F S_F^T)_ii.

There is a unique stationary point on the affine face with the free
coordinates unconstrained:

    y_A=s_A, y_F=x0_F+S_F E_F^(-1)eta.               (8)

It is a proof point, not automatically a point in the cube. The exact
estimates

    |y_i-x0_i| <= sqrt(k_i D2)/m,
    |G_aF(y_F-x0_F)| <= ||z_a||*sqrt(D2)/m            (9)

follow from ||E_F^(-1)||<=1/m.

**Lower-bound guards.** For each a in A, put v_a=−s_a g_a and certify

    v_a >= 0,
    m^2*v_a^2 - 4*(z_a^T z_a)*D2 >= 0.              (10)

These imply s_a gradient_a f_q(y)<=0 and gradient_F f_q(y)=0. For every
x in the cube, convexity now gives

    f_q(x) >= f_q(y)+gradient f_q(y).(x-y) >= f_q(y).

This argument remains valid when y_F is outside the cube: its free gradient
is zero and only the correctly signed active coordinates enter the tangent.
Consequently (7),(10) alone give the full-fiber lower certificate

    p(q) >= f_q(x0)-e_F^T G_FF^(-1)e_F
                      >= f_q(x0)-D2/m.              (11)

The strict exclusion is m*(f_q(x0)-B)-D2>0. No free-coordinate admission
test is needed for this **lower bound**.

**Attainment guards, if wanted.** To assert that y itself is a feasible
minimizer, additionally certify for every i in F

    m^2*(1-|x0_i|)^2-k_i D2 >= 0.                   (12)

Here x0_F is in the cube. Conditions (9),(12) put y_F in the closed cube.
Then y is a global minimizer, although it need not be unique. The rounded
lower bound in (11) need not equal its value unless the matrix inequality
is exact. Confusing these two different attainment statements would be an
error. Closed equality in all guards is allowed.

For empty F, take D2=0 and no curvature or free-admission guards. Condition
(10) reduces to the ordinary signed-gradient corner condition; (11) is then
the exact corner value. Zero-width original coordinates remain represented
by their zero normalized columns; putting such a coordinate in A fixes a
redundant proof coordinate, not a different physical value.

## 5. A hybrid lower bound without strict active signs

Failure of (10) does not license use of the uncharged face value. There is
instead a safe, possibly weaker alternative. At the stationary point (8),
minimizing its supporting plane over the active-coordinate box gives

    p(q) >= f_q(y)-2*sum_(a in A) max(s_a gradient_a f_q(y),0).

Using (9) yields the directly checkable relaxation

    p(q) >= f_q(x0)-D2/m
       -2*sum_a max(s_a g_a+2*||z_a||*sqrt(D2)/m,0).  (13)

It interpolates between full curvature and corner tangent support. The
control's strict face gate uses (10); (13) is a proved fallback formula,
not an implemented whole-source interface. A source implementation would
have to enclose its same-expression square roots and maxima soundly.

There is a quantitative whole-cell face-persistence criterion. Suppose
e_F(q0)=0, D(q)<=K*rho, ||z_a(q)||<=J_a,
v_a(q)>=sigma_a-L_a*rho, and sigma_a>0 at q0. Then (10) follows from

    (L_a+2J_a*K/m)*rho <= sigma_a.                  (14)

Optional free admission follows from
sqrt(k_i)*K*rho <= m*(1-|x0_i|). A source floor (7) must also be verified
on the same cell. On such a face the value bound again has the quadratic
profiling loss K^2*rho^2/m. If complementarity is non-strict, the penalty
in (13) may instead be first order. Neither active-set constancy nor a
positive gap is inferred just from a single endpoint or midpoint.

## 6. Distinct exact generic demonstrations

The companion control implements a small univariate rational-source face
checker. Before deriving G,h,c, it proves every original rational coefficient
denominator nonzero on the full interval, including canceled and zero-weight
rows. A positive or negative denominator is allowed; an unresolved pole retains
the cell. The interface cannot reconstruct a removable pole already simplified
away by its caller. It then derives G,h,c from the supplied generic coefficient rows, checks
all signed curvature guards and active signs by exact rational Bernstein
bounds, and distinguishes lower exclusion from optional stationary-point
admission. It is a control utility, not an authenticated optical compiler.

* Let D=I+11^T be a four-square matrix, S=I−11^T/5, with 1 the
  four-vector of ones, and
  f_q(x)=||D(x-q e1)||^2+1 on q in[-1/2,1/2]. Then S^TGS=I and the
  curvature lower bound at x0=0 is identically1. The identity-coordinate
  diagonal-dominance test fails, and even a separately known identity
  floor gives the much weaker1−150q^2. The tangent bound is
  1+7q^2−50|q|. Thus the fixed rational preconditioner improves a whole
  region's proof, rather than merely changing a pointwise condition number.
  This does not show that the exact v23 determinant would fail.
* The rank-two family
  f_q=(x1+x2/2−1/2−q)^2+(x2−2)^2+1/4, q in[-1,1], has no full4
  curvature floor. Taking free coordinate1 and x2=1 gives (10),(12),
  including equality guards, and lower bound5/4. The tangent lower reaches
  only1/4. The two unused coordinates remain unknown.
* For f=(x1−2)^2+(x2−2)^2+1/4, the analogous virtual stationary point
  has x1=2. The face lower5/4 remains valid and can exclude a smaller
  budget, but its free-admission test fails; the actual cube minimum is9/4.
* A rational hidden-face example sets
  b2(q)=2q^2/(1+q^2), b3(q)=2q/(1+q^2), and
  f_q=(x1−q/4)^2+(x2−b2)^2+b3^2+1/4 on[-2,2].
  On x2=1 its stationary face value is identically5/4. The active sign
  passes at both endpoints but fails at q=0, where the cube has an exact
  residual minimum1/4. The complete whole-cell checker retains this
  cell. Omitting (10) would falsely exclude it at budget1.

These are free generic coefficient families, never assigned optical
hardware, observations or rotor meanings. The checks also cover empty
faces, zero Gram matrices, strict threshold equality, caps and the error
of applying a curvature floor established only at the reference point.

## 7. Primary source and remaining physical obligation

Boyd and Vandenberghe, *Convex Optimization* (2004), author-hosted text
<https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf>, was read here at
Section9.1.2, printed459–460, equations(9.7)–(9.10). Its strong-convexity
quadratic lower model gives the standard gradient-gap bound. The retained
text was acquired and hashed in v18; no download or frozen artifact changed.
This note uses Hessian2G, so the factor in (3) agrees with that convention.
The source-bound preconditioner, explicit active-face guards, virtual-point
versus attainment distinction and all original RMS/source obligations are
derived here, not attributed to an unread external theorem. The report binds
the retained primary text and records this limited read scope.

The next physical milestone is to prove useful guards from the original
shared coefficients on a stated actual nonlinear region. The v23 finite
Snell/column secants or the v24 moving-source Schur representation may help
retain cancellations. They do not by themselves prove a positive floor.
Full-prior coverage must preserve cells where rank changes, active signs
fail, arithmetic is unresolved or the actual RMS gap is zero. No full18
confinement, new optical exclusion, observed Taylor jet or blind angular
initialization tolerance is established by these generic certificates.
