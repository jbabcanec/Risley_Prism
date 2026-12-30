> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_MOVING_SCAN_2026_09_22.md)

# Constructive use of physical jets on the native moving record

September 22, 2026. Mathematical derivation and read-only source inspection.
No archived observation, optical recovery experiment, manuscript edit, or
commit was used. This note addresses the user's new immediate objective:
construct one physical explanation first, postponing global uniqueness.

The useful new combination is an explicit physical jet inverse with an
exact residual correction on the original observation sites. Its individual
linear-algebra ingredients are standard. Sections 5-7 prove constructive
convergence on successively larger open small-wedge classes. This is not
a full-prior guarantee or a tested optical recovery implementation.

## 1. What the original samples actually give

For a proposed signed speed and phase triple, set

    u_ki = cos(2 pi N_i t_k + phi_i)
    v_ki = sin(2 pi N_i t_k + phi_i),     k = 0,...,199.

For one axis let E_D be the matrix whose columns are all monomials in
its three rotor coordinates of total degree at most D. There are 20
columns at D=3 and 35 at D=4. All these rows use the original moving
measurements. They are not frozen configurations or additional data.

If E_D has full column rank, compute a left inverse P using QR or another
stable factorization. A column-scaled basis is allowed, provided the
coefficient conversion is retained exactly in the formulas below.
For y = F(theta) + e and the true degree-D Taylor coefficient vector C_D,

    P y = C_D(theta) + P R_D(theta) + P e,
    R_D(theta) = F(theta) - E_D C_D(theta).                 (1)

Thus a fitted polynomial coefficient is generally not the center Taylor
coefficient. The difference in (1) is an identity, not a small-error
assumption. In particular increasing floating-point precision cannot remove
the term P R_D.

There is a useful sufficient rank condition. If all sampled exponentials
with integer frequency labels m satisfying |m|_1 <= D are distinct, their
number is

    M_D = (4 D^3 + 6 D^2 + 8 D + 3) / 3.

Any consecutive M_D samples form an invertible exponential Vandermonde
matrix. Expanding a nonzero polynomial in the three cosines into those
distinct exponentials shows that its sample vector cannot vanish. Hence
E_D has full column rank whenever K >= M_D. For D=3 and 4 these sufficient
counts are 63 and 129, both below 200. This is only a rank result: a small
frequency separation can make the left inverse arbitrarily large.
Actual rank may persist when this sufficient noncollision condition fails.

## 2. Independent audit of the normal-incidence quadratic inverse

Write the center expansion for one axis as

    X(u) = p + sum_i l_i u_i + sum_i q_ii u_i^2
                 + sum_{i<j} q_ij u_i u_j + higher terms.

Here A_i is the signed sine of the native wedge angle, c_i=n_i-1,
and the physical order is 1,2,3. At zero incident beam angle the exact
derivative identities in the research log give

    q_ii = -p A_i^2 c_i,
    q_ij = -p A_i A_j c_i c_j / n_j,        i<j.             (2)

For p != 0 normalize b_i=-q_ii/p and a_ij=-q_ij/p. If all wedges
are nonzero, b_i>0. Set B_i=A_i c_i. Then

    b_i = B_i^2/c_i,       a_ij = B_i B_j/n_j.

Consequently

    rho = a_12 a_23 / (a_13 b_2) = (n_2-1)/n_2,
    n_2 = 1/(1-rho),
    B_2 = sign(l_2) sqrt(b_2 (n_2-1)),
    B_1 = a_12 n_2/B_2,       n_1 = 1+B_1^2/b_1,
    w = a_23/B_2,            R = b_3/w^2 = n_3^2/(n_3-1).

The native index prior lies below 2, so n_3 is the smaller root of

    n_3^2 - R n_3 + R = 0.

The cancellation-resistant expression is

    n_3 = 2 R / (R + sqrt(R^2-4 R)).                        (3)

Then B_3=n_3 w and A_i=B_i/(n_i-1). Signs are physical, not arbitrary:
the linear levers below are positive, so sign(l_i)=sign(A_i).

The exact linear coefficients are l_i=B_i L_i, with

    L_3 = d_W,
    L_2 = d_W + gap + 3/n_3,
    L_1 = d_W + 2 gap + 3/n_2 + 3/n_3.

Thus

    d_W = l_3/B_3,
    gap = l_2/B_2 - d_W - 3/n_3.                            (4)

The unused identity L_1-L_2=gap+3/n_2 is an exact consistency check.
The second axis supplies its independent constant p and another check of
the same shared hardware. One may use the axis with the larger nonzero
offset to reduce divisions by a small p. The source-zero branch requires
different coefficients; it is not silently covered by (2)-(4).

These statements concern exact derivatives at normal incidence. Estimating
them from a finite moving record needs (1), and nonzero beam incidence
changes the identities. A normal-incidence seed may be proposed for a
full18 solve, but both beam angles must then be free and the exact native
model must decide whether it is a compatible explanation.

## 3. An exact finite-record correction that avoids the projection error

Let S select only the low-order coefficients consumed by a chosen branch
of the physical inverse I, and write C=S C_D. Define B=S P. Extra cubic
or quartic columns are nuisance regressors: B annihilates them exactly.
Their analytic optical coefficients therefore do not need to be computed.

Given a current physical candidate theta, form

    C_target = C(theta) + B [y - F(theta)],
    theta_next = I(C_target).                              (5)

Every forward value in (5) is evaluated at the actual 200 sample times.
Equation (1) gives the equivalent exact identity

    C_target = B y - B R_D(theta).                          (6)

So (5) removes the current candidate's complete finite-record leakage,
including orders higher than D. It does not assume that a discrete
least-squares coefficient is a Taylor coefficient. The current candidate
is used only to predict leakage, not to generate substituted observations.

If the target is noiseless, the candidate has the correct rotors, and the
physical inverse applies to the target's submodel, the true parameters
are exact fixed points of (5). This is a structural property, not a claim
that the iteration reaches them from arbitrary starts.

## 4. The actual convergence quantity

Work in any smooth branch on which I(C(theta))=theta, and scale physical
coordinates before taking norms. At a noiseless true fixed point,

    D theta_next = I - J_I B J_F
                 = -J_I B J_R_D.                           (7)

The last equality uses B E_D J_C_D=J_C and J_I J_C=I.
Equation (7) is why absolute remainder size is the wrong sole diagnostic
for this constructive step. The relevant quantity is the remainder's
derivative after projection and the physical inverse. The following
small-wedge theorem proves that such regions exist, without claiming a
useful threshold over the entire native prior.

For deterministic per-observation bounds |e_k|<=eta_k, coefficient noise
in row j is bounded by sum_k |B_jk| eta_k. Under a certified contraction
factor q<1 and a compatible bound on J_I, the resulting physical error
can be propagated with the factor 1/(1-q). Without these hypotheses,
neither a point singular value nor a small fitted residual is a parameter
error certificate.

## 5. A convergent finite-record construction for small wedges

This theorem keeps the original 200 sites. It assumes known rotors and
normal beam incidence; those are substantive restrictions.

Let

    beta = (alpha_1,alpha_2,alpha_3,n_1,n_2,n_3,d_W,gap,p_x,p_y),
    A_i = epsilon alpha_i,          0 < epsilon <= 1.

Fix an interior beta_star with nonzero alpha_i and p_x, native indices
strictly between 1.3 and 1.8, and positive native distances. Choose a
small closed convex neighborhood U of beta_star that preserves these
conditions and the signs of the alpha_i. The other axis may be used if
p_y rather than p_x is nonzero. Assume that both axis matrices E_3 have
full column rank at the proposed true rotors.

Use the ten selected coefficients

    C = (p_x,p_y,l_2x,l_3x,q_11x,q_22x,q_33x,q_12x,q_13x,q_23x).

Set

    D_epsilon = diag(1,1,epsilon,epsilon,
                     epsilon^2,epsilon^2,epsilon^2,
                     epsilon^2,epsilon^2,epsilon^2),
    G(beta) = D_epsilon^{-1} C(epsilon,beta).

The identities in section 2 show that G is independent of epsilon.
They give an analytic inverse I on an open neighborhood of G(beta_star):
use the same formulas, replacing A_i by alpha_i and using normalized
linear/quadratic coefficients. Every denominator is nonzero; the
square-root branch in (3) is simple because n_3<2. The sign of the
second linear coefficient selects the fixed signed-wedge branch.
There are ten parameters and ten coefficients. The identity
I(G(beta))=beta also proves that the Jacobian of G is nonsingular.

Let B be the ten corresponding rows of the block left inverse of E_3,
and let F_epsilon(beta) denote the two-axis native sample vector.

**Theorem.** There is epsilon_star>0 such that, for every
0<epsilon<epsilon_star and noiseless data y=F_epsilon(beta_star),
the following data-derived seed and iteration are defined, remain in U,
and converge to beta_star:

    beta_0 = I(D_epsilon^{-1} B y),
    beta_{r+1} = I(G(beta_r)
                    + D_epsilon^{-1} B[y-F_epsilon(beta_r)]).    (8)

Moreover beta_0-beta_star=O(epsilon^2), and the contraction factor is
O(epsilon^2), with constants uniform on a sufficiently small fixed U.

**Proof.** At epsilon=0 all prisms are flat, all rays are normal, every
transmission/forward/intersection margin is strictly positive, and the
indices are bounded away from zero. The exact Snell and intersection
formulas therefore give a common real-analytic neighborhood of
[0,epsilon_0] x U for some epsilon_0>0. This follows directly from the
finite composition of square roots and divisions in the exact forward
model; no whole-torus claim away from that neighborhood is needed.

Taylor expansion in epsilon through degree three is identical to total
tilt degree three. Consequently

    F_epsilon(beta) = E_3 C_3(epsilon,beta) + R_epsilon(beta),
    ||R_epsilon|| <= M_0 epsilon^4,
    ||D_beta R_epsilon|| <= M_1 epsilon^4,                   (9)

uniformly on U. Finite constants can be chosen as

    M_0 = sup ||partial_epsilon^4 F|| / 24,
    M_1 = sup ||D_beta partial_epsilon^4 F|| / 24

on [0,epsilon_0] x U. The integral Taylor remainder proves both bounds.
Only the original sample sites enter these derivatives. Choose a convex
coefficient ball V around G(beta_star) on which I is analytic, and let
L bound ||J_I|| there.

Since ||D_epsilon^{-1}|| <= epsilon^{-2}, the uncorrected coefficient
error is at most ||B|| M_0 epsilon^2. For sufficiently small epsilon it
lies in V and gives seed error at most L||B||M_0 epsilon^2.

Because B E_3 selects C, the iteration input in (8) is exactly

    G(beta_star) + D_epsilon^{-1} B
                         [R_epsilon(beta_star)-R_epsilon(beta)]. (10)

Its derivative with respect to beta has norm at most
||B||M_1 epsilon^2. Therefore the iteration derivative has norm at most

    q_epsilon = L ||B|| M_1 epsilon^2.                      (11)

Take a closed beta-ball of radius r contained in U. For sufficiently
small epsilon, (10) remains in V on this ball, q_epsilon<1/2, and the
seed error is less than r/2. The true beta_star is a fixed point. The
mean-value bound then shows that the ball maps into itself, and the
contraction theorem proves convergence. QED.

All constants in this proof are attached to explicit finite formulas:
the observed-site matrix, the analytic inverse, and fourth directional
derivatives of the exact forward map. In principle interval bounds make
epsilon_star quantitative. The theorem does not assert that those bounds
have been computed or that epsilon_star reaches a useful native wedge
range. It does establish an actual finite-data constructive bridge for
this nondegenerate submodel, rather than assuming access to frozen data.

**Bounded noise.** If y=F_epsilon(beta_star)+e, write
E_noise=||D_epsilon^{-1} B e||. Provided all iteration arguments remain
in V and

    q_epsilon r + L E_noise <= r,
    L(||B||M_0 epsilon^2 + E_noise) <= r,

the same proof gives a unique iteration fixed point in the ball and

    ||beta_noise-beta_star|| <= L E_noise/(1-q_epsilon).     (12)

This is a conditional local algorithm statement. Typically E_noise
scales as epsilon^{-2} times the native observation allowance. Small
wedges help the noiseless contraction while worsening noise resolution.
The signs, inverse domain, and self-mapping hypotheses must be checked;
there is no noise-independent full-prior recovery assertion.

## 6. Unknown near-normal incidence: an open twelve-parameter class

The exact algebraic rank control in
`experiments/quadratic_jet_rank_control.py` supplies an additional
nondegeneracy premise. It forms the two-axis quadratic-jet Jacobian in
the ten normal shape coordinates and the two incident direction sines.
At the rational witness

    alpha = (1/10,1/8,-1/12), n = (7/5,3/2,8/5),
    d_W = 100, gap = 6, p_x = 2, p_y = -3,
    sigma_x = sigma_y = 0,

the twelve rows consisting of all ten x-axis quadratic coefficients,
the y constant, and the first y linear coefficient have nonzero
determinant modulo the prime 1000000007. The reported residue is
933379057, with every rational denominator nonzero modulo the prime.
Thus the exact rational minor is nonzero. The beam columns come from
explicit degree-three expansions of the unsquared Snell and intersection
laws; the script checks those expansions symbolically.

For general fixed incidence, a Taylor coefficient of tilt degree j is
exactly homogeneous of degree j in A. After A=epsilon alpha and division
of that row by epsilon^j, the twelve-coordinate quadratic coefficient map
G is again independent of epsilon. The rank witness therefore concerns
this normalized map as well. By the analytic inverse function theorem,
G has an analytic inverse I on an open neighborhood of that witness,
including both unknown nonzero incident angles.

**Corollary.** With fixed known rotors whose degree-three matrices have
full rank, there is an open shape neighborhood of the stated rational
witness and a positive small-wedge threshold on which the original
200-point record admits a convergent constructive inversion of all
twelve shape, glass, geometry and beam coordinates.

**Constructive justification.** For a coefficient tuple near the witness,
apply the explicit normal quadratic readout to its x coefficients and
y constant, then set both proposed beam angles to zero. Call this map
R. It is continuous and R(G(beta_0))=beta_0 at the normal witness.
Since the full normalized G has an invertible Jacobian there, Newton's
method for G(beta)=c has a local convergence neighborhood. Shrinking the
coefficient neighborhood if necessary makes R(c) lie inside that
neighborhood for every retained c. Thus the full local inverse I is
computable by Newton iteration from a data-derived normal preseed; it is
not assumed as an oracle or initialized from an unknown true parameter.

The degree-three native regression gives a normalized input differing
from G(beta_star) by O(epsilon^2). After reducing the shape neighborhood
and epsilon threshold, the preseed-plus-Newton construction evaluates its
local inverse. The corrected native-record iteration then has exactly
the remainder-difference form (10), now with twelve coefficients and
twelve parameters. Analyticity and the inverse derivative bound give the
same O(epsilon^2) contraction and invariant-ball proof. Approximate inner
Newton solves can be made arbitrarily accurate; retaining a prescribed
inner error adds that error to the usual contraction recurrence.

This proof gives existence of an open constructive class. It does not
give its radius, a useful wedge threshold, or a floating-point implementation
certificate. Recovery of the six unknown speed/phase coordinates requires
the separate argument in the next section.
The normal preseed's error before its coefficient Newton solve is
O(|sigma_x|+|sigma_y|+epsilon^2), not uniformly O(epsilon^2) for arbitrary
fixed nonzero incidence. The exact finite-record correction proof applies
after using the full twelve-coordinate coefficient inverse.

## 7. A full18 constructive theorem on an open small-wedge stratum

The known-rotor assumption can be removed locally by recovering the
rotors more accurately than the quadratic coefficient readout requires.
This section concerns exact noiseless native data. All eighteen physical
coordinates are unknown to the algorithm.

The exact sampling statements use the declared mathematical uniform grid
t_k=k/20, k=0,...,199. Binary64 time construction, trigonometric evaluation
and the canonical core's floating-point guards contribute a deterministic
data allowance when applying this theorem to stored core-generated data;
they are not assumed to satisfy the exact recurrence with zero error.

### Hypotheses and fixed discrete charts

Use the same shape witness and its open full-rank quadratic-jet chart as
section 6. Take the two incident direction sines in a sufficiently small
neighborhood of zero. Write the signed wedge sines as A=epsilon alpha,
with alpha in a fixed neighborhood of the witness. The frequencies and
phases lie in an open neighborhood on which

    lambda_m = exp(2 pi i (m dot N) Delta t),  |m|_1 <= 3,

are pairwise distinct. There are 63 such nodes. This excludes exact
sample aliases and the relevant low-order relations; no uniform bound
over near collisions is asserted. In particular each fundamental is
nonzero and the three fundamental nodes are distinct. Keep phases in
the interior of their native interval and signed wedge branches fixed.

These conditions define an ordinary open stratum. A proposed frequency
label does not identify a physical prism order. The algorithm enumerates
the six assignments of the three recovered rotors to chain positions.
For each run it uses one fixed assignment and the same continuous
phase/sign branch throughout. At least one run is the correct chart.
Selecting a different best order inside each correction call is not
allowed in the proof: such switching need not be differentiable.
Dovetail the six chart runs and their inner local iterations, increasing
finite iteration budgets as necessary, so a divergent wrong chart cannot
prevent progress on the convergent chart.

There is a particularly well-conditioned finite-chart witness:

    N = (24,7,2)/10 = (2.4,0.7,0.2).

The 63 retained labels give distinct integer DFT bins
24 m_1+7 m_2+2 m_3 modulo 200, all between -72 and 72. This is a finite
integer fact, independently checked by enumeration. For a direct proof,
a collision gives 24 h_1+7 h_2+2 h_3=0 with |h|_1<=6. If |h_1|>=2,
24|h_1|<=7(6-|h_1|) is impossible. If h_1=0, coprimality of 7 and 2
forces either h_2=h_3=0 or |h_2|+|h_3|>=9. If |h_1|=1, h_2 must be
even; the nearest cancellations have (|h_2|,|h_3|)=(4,2) or (2,5),
both exceeding the remaining l1 budget five. Bin differences have
magnitude at most 144<200, so there is no nonzero modular alias either.

Consequently V*V=200 I exactly. This uses only the retained finite
lattice; the speeds may have higher-order rational relations.

For the real polynomial readout, use the tensor Chebyshev basis
psi_a=product_i T_{a_i}(u_i), |a|_1<=3. If s(a) is the number of nonzero
entries of a, then its 2^s(a) Fourier labels are disjoint from those of
every other such multiindex. Orthogonality gives exactly

    E_Cheb^T E_Cheb = diag(200/2^s(a)).                    (20)

This remains true for arbitrary fixed phase offsets and for the y-axis
sine coordinates. Unit-column normalization makes the Gram matrix the
identity. Thus the native finite polynomial readout need not suffer
the enormous conditioning loss of the earlier implicit-curve fit.

This witness also gives simple deterministic measurement-noise bounds.
Let c_a be the fitted Chebyshev coefficients. The desired Taylor rows are

    p    = c_0 - sum_i c_{2 e_i},
    l_i  = c_{e_i} - 3 c_{3 e_i} - sum_{j!=i} c_{e_i+2 e_j},
    q_ii = 2 c_{2 e_i},       q_ij = c_{e_i+e_j}.

Since the Chebyshev left-inverse row has l1 norm at most 2^s(a),
sample noise bounded by eta contributes at most 7 eta to the constant,
16 eta to each linear coefficient, and 4 eta to each quadratic
coefficient. These are bounds on the finite projection of measurement
noise. They do not include omitted optical orders, uncertain rotors,
or the physical inverse's sensitivity, and do not determine the full
nonlinear convergence radius or certifiable native-noise threshold.

All asymptotic parameter norms below use

    Theta = (N, phi, alpha, n, d_W, gap, sigma_x, sigma_y, p_x, p_y).

There are eighteen coordinates. This is the ordinary physical parameter
space with a linear 1/epsilon scaling of the three wedge-sine coordinates.
The scale epsilon is an analysis coordinate for the family, not an
additional measured optical parameter. Scaling back to A cancels it
from the actual physical coefficient readout and additive correction.

### Step 1: a data-derived frequency preseed

At zero incidence the complex scan z_k=x_k+i y_k has expansion

    z_k = z_0flat + epsilon sum_i a_i exp(i phi_i) lambda_i^k
                    + O(epsilon^2),
    a_i = alpha_i (n_i-1) L_i != 0.

The first difference removes z_0flat. Its normalized leading term is a
sum of three distinct exponentials with nonzero coefficients
a_i exp(i phi_i)(lambda_i-1). The 3 by 3 Hankel matrix of six consecutive
leading differences is invertible: its determinant factors into the
three nonzero coefficients and the square of the three-node Vandermonde
determinant. Three-term Prony recurrence coefficients are therefore
smooth functions of these six differences near the leading sequence.
The three simple roots give locally smooth frequency labels. Only seven
original observations are needed for this preseed calculation; the
remaining observations are retained for the next steps.

For small unknown incidence, the normalized leading trace also has
conjugate components at -N_i of size O(|sigma_x|+|sigma_y|) and smooth
perturbations of its main components at N_i. The N_i themselves are
signed. Ordinary perturbation of this
invertible finite Prony construction gives

    N_pre - N = O(|sigma_x|+|sigma_y|+epsilon).              (13)

The division by epsilon is only for analysis: the common scale cancels
from the recurrence solve. Native frequencies lie inside the principal
sample-alias interval, so a locally fixed argument branch maps roots to
signed frequencies. If phases are ever read from differenced amplitudes,
the factor lambda_i-1 must first be divided out. The construction below
instead reads phases after refitting the original scan.

### Step 2: cubic frequency-lattice refinement with a uniform local basin

Let V(N) be the 200 by 63 complex exponential matrix for |m|_1<=3.
The node hypothesis makes it full column rank. Center the data and
dictionary and drop the resulting zero constant column, or retain the
full uncentered dictionary and its exact constant projection; the
constant optical response is annihilated for every trial N. This avoids
a spurious divergence when analyzing data divided by epsilon.

Fit the three real frequencies by variable projection of the 63 free
complex amplitudes. Near a fixed true N the reduced squared residual,
divided by epsilon^2, is jointly real analytic in trial N, true Theta,
and epsilon, including epsilon=0. At zero incidence and epsilon=0 its
projected frequency derivatives are nonzero multiples of

    (I-P_V) [ t_k exp(2 pi i N_i t_k) ]_k,       i=1,2,3.

These three columns are complex-linearly independent modulo V. Indeed
the 63 ordinary exponential columns together with those three repeated-
node columns form a confluent Vandermonde matrix with 66 columns.
The original 200 consecutive sample rows give it full column rank.
Complex independence implies the required real independence of the
three real-frequency derivatives. The reduced frequency Hessian is
therefore positive definite. This persists on a sufficiently small
fixed neighborhood of the shape, rotor and incidence witness.

Newton iteration on the reduced gradient of this normalized analytic
objective has a convergence neighborhood of positive size independent
of sufficiently small epsilon. Equation (13), with incidence and
epsilon sufficiently small, supplies a data-derived starting point
inside it. The proof uses this particular local minimizer, not an
unproved assertion that arbitrary initialization finds a global fit.

To quantify its bias, write the exact optical trace at its true rotors as

    z = V(N) c_3(epsilon,Theta) + r_4(epsilon,Theta).

Total tilt degree at most three is supported on the 63 lattice labels.
Uniform analyticity gives r_4=O(epsilon^4) in C1 with respect to the
scaled true parameters. Nonconstant modeled coefficients are O(epsilon).
At the true frequencies the reduced gradient is O(epsilon^5), and after
division by epsilon^2 it is O(epsilon^3). Its normalized Hessian has a
uniform inverse. The analytic implicit function theorem thus yields

    N_hat - N = O(epsilon^3) in C1.                         (14)

This C1 statement is essential. More explicitly, the analytic local
critical-point map has vanishing first and second epsilon coefficients
because the normalized gradient at the true N has no terms of those
orders. Its third-order Taylor remainder and its parameter derivatives
are uniformly bounded on a smaller compact chart. A pointwise optimizer
residual alone would not establish (14).

Refitting the complex coefficients at N_hat changes the degree-three
coefficients by O(epsilon^4) in C1: the omitted trace contributes that
order, and an O(epsilon^3) frequency perturbation acts on a nonconstant
trace of size O(epsilon).

### Step 3: the fundamental phase and finite native jet

For each real x-axis polynomial in cos(gamma_i), the coefficient at
lattice label m has the phase exp(i m dot phi) times a real number.
For the corresponding y-axis polynomial in sin(gamma_i), it gains the
factor (-i)^(sum m_i) times a real number. At m=e_i, multiplying the
y coefficient by i therefore makes it real with the same phase as x.
The complex fundamental coefficient of the cubic trace is exactly

    (real nonzero signed amplitude) exp(i phi_i).

Its amplitude is O(epsilon) with a nonzero leading coefficient near the
witness. The refit error O(epsilon^4) consequently gives

    phi_hat - phi = O(epsilon^3) in C1.                    (15)

Choose the locally continuous signed-amplitude phase branch, consistent
with the native phase interval. Neither normal incidence nor equality
of the two source offsets is needed for this phase identity.

Now form the two real degree-three monomial matrices at N_hat,phi_hat
and extract the twelve selected quadratic coefficients from the native
positions. Their left inverses remain smooth and bounded. The rotor
error contributes O(epsilon)*O(epsilon^3)=O(epsilon^4) to the scan;
the omitted optical orders also contribute O(epsilon^4). Dividing the
selected degree-zero, one and two rows by their epsilon powers gives

    G_hat = G(beta) + O(epsilon^2) in C1.                  (16)

The full twelve-coordinate inverse of section 6, evaluated by Newton
from the normal algebraic preseed, returns

    beta_hat - beta = O(epsilon^2) in C1.                 (17)

The preseed enters its fixed local basin after shrinking the incidence
neighborhood and epsilon threshold, exactly as in section 6.

### Step 4: exact full18 defect correction

For one fixed discrete chart let H be the entire observation-to-parameter
construction in steps 1-3. Equations (14)-(17) prove the joint identity

    H(F_epsilon(Theta)) = Theta + delta_epsilon(Theta),
    ||delta_epsilon|| + ||D delta_epsilon|| <= C epsilon^2 (18)

on a sufficiently small fixed scaled-parameter neighborhood. The same
continuous root, phase, ordering and local-fit branches are used in
every evaluation of H.

For exact target data y=F_epsilon(Theta_star), use the data-derived seed
and iteration

    Theta_0 = H(y),
    Theta_{r+1} = Theta_r + H(y) - H(F_epsilon(Theta_r)).    (19)

Substitution of (18) gives the exact formula

    Theta_{r+1} = Theta_star + delta_epsilon(Theta_star)
                                      - delta_epsilon(Theta_r).

Thus the true full18 parameter is an exact fixed point, and the
derivative of the update is -D delta_epsilon. For sufficiently small
epsilon its norm is below one half. The O(epsilon^2) seed error puts
Theta_0 inside a fixed ball contained in the physical chart; the same
mean-value argument as section 5 proves that this ball is invariant.
The iteration converges geometrically to Theta_star.

**Full18 conclusion.** There exists a nonempty open, nondegenerate
small-wedge and near-normal-incidence class on which a completely
data-initialized construction from the original 200 samples converges
to an exact full18 physical explanation. It uses only local, explicitly
initialized algebraic and least-squares solves plus exact model
evaluations at the original times. Enumerating the fixed physical-order
charts includes a convergent run without knowing the true order.

This theorem is not global uniqueness, does not cover collisions or
all source/wedge strata, and has no computed native wedge/noise/basin
threshold. It does not report successful optical recovery trials.
An actual finite-precision implementation needs interval bounds for
the stated neighborhoods and numerical errors, and every candidate
still needs independent physical and full-record compatibility checks.
Its new content is the constructive finite-native-record bridge on an
open full18 class, including an O(epsilon^2) C1 error cancellation
mechanism; it does not rely on an inaccessible frozen response.

Full rank of the native eighteen-parameter Jacobian is a consequence,
not an extra assumption here. Differentiating (18) gives
DH J_F=I+D delta_epsilon. Once ||D delta_epsilon||<1 the right side is
invertible, so J_F has column rank eighteen. This is a local statement
in the proved open class and says nothing about distant explanations.

## 8. Implementation boundaries

* Refuse branches with invalid square roots, zero denominators, violated
  index/wedge/geometry priors, or inconsistent signs. Do not clip an
  algebraically impossible coefficient tuple and call it an inverse.
* Candidate rotor errors change E_D and must be refined or included in
  the remainder accounting. The rank condition above does not recover
  unknown rotors.
* A polynomial synthetic control can verify (2)-(5) and exact recovery
  despite arbitrary degree-3 or degree-4 nuisance coefficients. Such a
  control establishes the readout algebra, not recovery from optical data.
* Accept a full18 explanation only after independent evaluation of the
  exact native observation map and deterministic physical margins.
* No global uniqueness assertion is required to try this construction.
  Conversely, a successful candidate does not establish global uniqueness
  or closeness to an unknown generating specification.

This is a concrete way to use the new physical readout on the moving
record while retaining the distinction between initialization, physical
compatibility, and parameter guarantees.

## 9. Implemented piece and reproducible controls

`risley_lattice/quadratic_init.py` implements the normal coefficient
inverse and a degree-three finite-grid proposal generator. It tries both
axes and all six physical orders, preserves signed wedge/phase conventions,
and returns only in-prior proposals. Its metadata explicitly states that
optical validity and parameter accuracy have not been checked. Its zero
beam settings are initial proposals; a full18 completion must release them.
The complete spectral, off-normal coefficient-Newton and outer-defect
algorithm of section 7 is not implemented by this helper.

Run `python experiments/quadratic_initializer_control.py` for exact rational
readout identities, invalid-chart controls, a 200-site degree-three polynomial
fixture, and a rational-circle 66-column confluent spectral minor. The
polynomial fixture includes an arbitrary cubic nuisance and is deliberately
not an optical observation. Its matching-order proposal differs from the
specified polynomial parameters by at most 1.87e-9. This number is not an
optical recovery result. The script also checks the 63 distinct DFT bins of
the orthogonal witness (2.4,0.7,0.2).

Run `python experiments/quadratic_jet_rank_control.py` for exact symbolic
Snell/intersection series and the rational rank12 shape witness. Saved
results are in `experiments/results/quadratic_physical_2026_09_22/`.
Independent reviews checked the inverse formulas, the sine/tangent beam
derivatives, spectral initialization and C1 estimates, fixed-chart
contraction, and proposal code. A separate polynomial control checked
permuted input rotors, negative phase wrapping, and use of the other axis
when one source offset vanishes.

## 10. Subsequent cubic extension and executable prototype

The later same-day note `CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md` strengthens
this construction. A source-independent normal cubic readout reduces8
hardware unknowns to a scalar quintic and explicit formulas; the full cubic
jet has rank12 even with centered sources. Degree4 spectral/physical
projection uses129 lattice labels within the same200 samples and retains
the O(epsilon^2) full18 correction argument on an open class.

The numerical rotor, unknown-beam jet inverse and full18 correction modules
are now implemented, with a polynomial full-record control and explicit
scope limits. The code uses all physical coefficient rows by default:
the selected12 quadratic chart has a documented wrong-root coefficient
control. No optical recovery result or useful finite physical threshold
has yet been established. The implementation status in section9 describes
the earlier stage of this same-day work; see the new note and latest DIARY
entry for the current state.
