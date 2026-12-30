> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHASE_FREE_RETURN_COVERAGE_V25_2026_09_27.md)

# Phase-free controlled-return coverage on the finite 200-sample clock

New v25 work, September 27, 2026. Frozen v1-v24 are unchanged. This is
an exact clock and physical-rank theorem, with free integer, polynomial
and rational-envelope controls. No optical state, rotor state, observation,
expression, derivative, forward call or inverse trial is evaluated.

The new conclusion is conditional four-affine-column rank for a finite
controlled-return design, uniformly in both unknown phases and native
seven-degree hardware. It is not full18 injectivity. The speed conditions
are essential: arbitrary unknown speeds do not necessarily provide the
required returns or target separation in 200 samples.

## 1. Prior work and the new clock question

September 17's `ATTACK_OBSERVATION_SEPARATORS` already uses finite rotor
returns for observation exclusion. The v11 sign-design theorem already
constructs finite-clock trigonometric designs, and the v16/v22 work already
uses paired-axis identities to remove phase from return costs. V24's
`HARDWARE_WEIGHTED_AFFINE_RANK` already proves source elimination and its
sum of squared two-edge minors. None of these identities is claimed anew.

The companion `NORMALIZED_GEOMETRY_EDGE_V25` supplies physical monotonicity
of normalized distance and gap responses under particular upstream
returns. This note answers a different question: when does the fixed
clock provide those returns, with nonzero downstream changes, independently
of phase? It gives an exact arithmetic characterization, an explicit
nonempty native family, and rational whole-cell near-return premises.
The approximate-return determinant penalty is a separate physical
estimate; an upstream return bound by itself does not prove its positivity.

No external Diophantine theorem is invoked unread. The finite pigeonhole
argument below is proved directly and is expressly insufficient to prove
target separation.

## 2. Original coordinates, clock and the paired-axis identity

Keep physical prism order. Let A_j=sin(ax_j), with signed native wedges,
and let theta_j(k)=phi_j+2*pi*N_j*k/20. The effective face sines are

    s_jx(k)=A_j*cos(theta_j(k)),
    s_jy(k)=A_j*sin(theta_j(k)),      k=0,...,199.       (1)

The phase phi_j is the original phase offset in radians. It remains
unknown. N_j is in Hz, and the exact mathematical clock is t_k=k/20.
For an integer lag ell in 1,...,199 and any admissible starting index k,

    Delta s_jx^2+Delta s_jy^2
      =4*A_j^2*sin^2(pi*N_j*ell/20).                    (2)

Indeed the difference of two unit vectors is a rotated copy of the
rotation increment minus the identity; its squared length is
2-2*cos(2*pi*N_j*ell/20). This proof uses a unit-circle identity, not a
sampled rotor evaluation. It retains both signs of N_j and A_j and every
phase. In particular at least one of the two axes satisfies

    |Delta s_ja| >= sqrt(2)*|A_j|*|sin(pi*N_j*ell/20)|. (3)

The useful axis can depend on the unknown candidate. Axes can be selected
separately for two different row pairs: distance and gap are shared, while
the two source coordinates are eliminated within their own axes.
One must not silently fix a single axis before applying (3).

If A_j=0 or N_j*ell/20 is an integer, (2) supplies zero change. Such
branches remain unresolved by this construction. A single-axis equality
can also occur through phase symmetry without a rotor return; the exact
classification below concerns simultaneous two-axis rotor returns only.

## 3. Complete arithmetic characterization of exact controlled returns

Put nu_j=N_j/20, in cycles per sample. Define its additive order q_j by
q_j=denominator(nu_j) in lowest terms when nu_j is rational, and q_j=infinity
otherwise. In particular q_j=1 at zero speed. Integer numerators and their
signs do not affect the order.

For a finite horizon H=199, a terminal controlled return is a lag ell with

    ell*nu_1, ell*nu_2 integers,  ell*nu_3 not an integer. (4)

A middle controlled return is a lag m with

    m*nu_1 integer,  m*nu_2 not an integer.                (5)

Both lags lie in 1,...,H. Exact target face changes additionally require
A_3 and A_2 nonzero, respectively. Both (4) and (5) exist if and only if

    q_1,q_2 are finite,
    L=lcm(q_1,q_2)<=H,
    q_2 does not divide q_1,
    q_3=infinity or q_3 does not divide L.                 (6)

When (6) holds, the smallest choices m=q_1 and ell=L suffice. To prove
necessity, every lag returning rotor1 is a multiple of q_1, and every lag
returning rotors1 and2 is a multiple of L. If q_2 divides q_1 then every
possible middle lag also returns rotor2. If q_3 divides L then every
possible terminal lag also returns rotor3. Conversely the minimal lags
have exactly the required properties under (6). No search through phases
or optical states enters the argument.

This is an iff statement about the controlled-return construction, not
about full optical rank. Failure of (6) does not prove rank deficiency.
Exact simultaneous returns of two unknown continuously varying speeds
are a special arithmetic set, not a universal finite-record property.
Nonzero irrational speeds may have no positive exact return. Equal
upstream orders can prevent the middle witness even when speeds differ.

## 4. An analytic native family and the physical two-edge minor

For any integer Q=6,...,99 and independent signs epsilon_j in {-1,1}, take

    N_1=epsilon_1*20/Q,
    N_2=epsilon_2*10/Q,
    N_3=epsilon_3*20/(3*Q).                              (7)

These are analytic formulas, not instantiated optical or rotor values.
Their absolute values lie strictly below the native 7/2-Hz speed cap.
The reduced orders are Q,2Q,3Q. Use the row pairs (0,Q) and (0,2Q),
which are in the original 200-sample record. At the middle lag Q, rotor1
returns and rotor2 advances a half turn. At terminal lag2Q, rotors1 and2
return and rotor3 advances plus or minus two thirds of a turn. Equations
(2)-(3), using sin^2(pi/2)=1 and sin^2(2*pi/3)=3/4, imply

    max_a |Delta_middle s_2a| >= sqrt(2)*|A_2|,
    max_a |Delta_terminal s_3a| >= sqrt(3/2)*|A_3|.        (8)

No condition on any phi_j is needed. A_1 may be zero; A_2,A_3 must be
nonzero for a positive lower bound. All three may of course be nonzero.
The family is compatible with all native glass, beam, geometry and source
priors on the entire wedge cube [-7,7]^3 degrees.

Write the original affine row as (D,J,K,0) or (D,J,0,K), and put
U=D/K,V=J/K for interpretation. The companion physical edge theorem gives

    terminal: Delta V=0, |Delta U|>(64/605)*|Delta s_3|,
    middle:   |Delta V|>(8/55)*|Delta s_2|,               (9)

with the indicated upstream returns. It also uses the frozen whole
seven-degree gain floor K>3/8. The unknown terminal state on the middle
edge does not enter V. Therefore two selected normalized geometry edges
have determinant magnitude greater than
(64/605)*(8/55)*|Delta_terminal s_3*Delta_middle s_2|.
The original source-eliminating edge

    v_ij=K_i*(D_j,J_j)-K_j*(D_i,J_i)

is K_i*K_j times the normalized edge. Hence some one of the four choices
of terminal and middle axes has

    |det(v_terminal,v_middle)|
      > (81*sqrt(3)/266200)*|A_2*A_3|.                  (10)

The squared-minor sum over those four axis choices is consequently at
least the square of the right-hand side. This finite sum avoids choosing
one common axis for an entire unknown-phase cell. With both original axis
weights positive, each axis source mass is positive and the v24 edge
identity then proves full rank of the four actual affine columns. Shared
rows or equal starting indices do not invalidate that edge identity.

This is a conditional original-model rank theorem throughout (7), not a
claim that glass, rotors or wedges have been recovered. It does not show
that an observed nonlinear candidate cell lies in this family. The physical
constants in (9) and their branch scope come from the companion theorem;
the clock control script does not recompute optics.

## 5. Whole-cell near-return bounds without phase evaluations

For a declared lag let dist(x,Z) be distance to the nearest integer.
Suppose a whole speed cell has

    dist(N_j*ell/20,Z)<=eps_j,       0<=eps_j<=1/2.

Then each axis change is bounded by

    |Delta s_ja| <= min(2*a_j_upper,
                       (44/7)*a_j_upper*eps_j),          (11)

where |A_j|<=a_j_upper. This follows from (2), |sin(pi*x)|<=pi*dist(x,Z),
and pi<22/7. If instead the whole cell has
dist(N_j*ell/20,Z)>=rho_j with 0<=rho_j<=1/2 and |A_j|>=a_j_lower, then

    max_a |Delta s_ja| >= (14/5)*a_j_lower*rho_j.          (12)

The chord inequality sin(pi*rho)>=2*rho on [0,1/2] and sqrt(2)>7/5 prove
this deliberately rational lower bound. Zero amplitude or rho gives
zero, never a fabricated positive floor.

The predicates can be checked using exact rational interval endpoints:
for a prescribed integer z, max(|lo-z|,|hi-z|)<=eps bounds the return;
an interval lies at distance at least rho>0 from every integer precisely
when it is contained in one gap [z+rho,z+1-rho]. Closed equality boundaries
are retained. An interval crossing an integer has target lower zero.
These are statements about whole cells, not midpoint rotor evaluations.

For perturbations |N_j-N_j^nominal|<=w_j around (7), the same lags give

    terminal upstream eps_1=Q*w_1/10, eps_2=Q*w_2/10,
    terminal target rho_3=1/3-Q*w_3/10,
    middle upstream eps_M=Q*w_1/20,
    middle target rho_2=1/2-Q*w_2/20.                    (13)

Only nonnegative target radii are useful. Signs of the nominal speeds do
not change (13). Native speed containment must also be retained. Phases
can vary through their entire native intervals; no phase-radius loss is
needed in these differences.

The separate `ROBUST_GEOMETRY_RETURNS_V25` physical theorem supplies the estimate

    P=alpha*t-Lu1*eps_face1-Lu2*eps_face2,
    Qgap=beta*u-Lv1*eps_faceM,
    E=Lv1*eps_face1+Lv2*eps_face2,
    |det(normalized terminal,middle)| >= P*Qgap-E*H,     (14)

provided P,Qgap>=0, with

    alpha=64/605, beta=8/55,
    (Lu1,Lu2)=(306,296), (Lv1,Lv2)=(14,10), H=145/12.

Equations(11)-(13)
supply the same-axis leakage caps and target lower bounds needed here:
the leakage bounds hold on both axes, and target axes may be selected
separately. Positive (14), not the near-return predicate alone, proves
nonparallelism. The Lipschitz constants and H in this display require
their companion actual-model proof; they are not inferred from an
abstract matrix.

If those physical constants are finite, any fixed positive lower bounds
on |A_2| and |A_3| make (14) positive in a sufficiently small open speed
neighborhood of (7): the target terms have positive limits while leakage
tends to zero. This includes irrational speeds and does not assume exact
returns persist off the arithmetic family.

Here is an explicit, deliberately thin neighborhood. For any Q=6,...,99
and any independent signs in(7), retain all native phases and hardware,
the full seven-degree wedge cube, and additionally require

    |A_2|,|A_3|>=1/10,
    |N_j-N_j^nominal|<=1/(200000*Q) Hz,
    |t_k-k/20|<=1/10^9 seconds.                         (15)

The last allowance is a supplied mathematical clock-error bound, not a
measurement of the stored NumPy clock. The candidate speeds remain
strictly native. The amplitude restriction is nonempty within seven
degrees: sin(7*pi/180)>sin(7/60)>7/60-(7/60)^3/6>1/10.
The first inequality uses pi>3 and sine monotonicity on this small
positive interval. Both signs of each wedge are allowed; A_1 has no
additional lower bound.

Put eT=1/2000000+7/10^9, eM=1/4000000+7/10^9. In(14) use

    eps_face1=eps_face2=(11/14)*eT,
    eps_faceM=(11/14)*eM,
    t=(7/25)*(1/3-eT), u=(7/25)*(1/2-eM).

All are exact rational quantities. Direct cross multiplication gives

    P>0, Qgap>0,
    P*Qgap-E*H
      =35210054589633129554927/436734375000000000000000000
      >1/12500.                                        (16)

The original gain-weighted minor for at least one axis combination is
therefore greater than (3/8)^4/12500 >1/650000. This is a uniform
physical sufficient condition over an open native region (and its stated
closed bounds), with no numerical rotor or optical evaluation. It does
not advertise practical conditioning, broad speed coverage or recovery.

The fixed row set can be only (0,Q,2Q) on each axis, with weight1/2 per
row. Keep all four terminal/middle axis combinations in the squared-minor
sum. They are distinct terms because Q and2Q differ. Let

    Kbar=1331/512, V2=116939225/8128512, Omega=1/650000.

The companion physical bounds give K<Kbar, D^2+J^2<V2. For these six rows,
S_a<=3*Kbar^2/2, each edge weight rho_e>=1/(6*Kbar^2), tr(H)<=3*V2,
and S_a>=27/128. V24's sum-of-squares Schur identity and the physical
source-elimination norm bound then give the raw four-column Gram floor

    G>=gamma I,
    gamma=min(Omega^2/(108*Kbar^4*V2),27/128)/256>0.       (17)

The first argument of the minimum is smaller here. Adding the other
original rows only adds a positive-semidefinite matrix. The clock and
row choice are fixed across phases; the proof does not select different
row weights for each candidate. The standard full-native affine column
radii are at least5, so the fully normalized Gram has floor25*gamma.
For narrowed singleton affine coordinates, use the appropriate free
columns instead of claiming full rank after a zero scaling.

The new selected-edge source carrier compiles a fixed oriented edge pair.
It does not yet compile this phase-uniform sum of four squared minors;
its fixed-pair symbolic program does not establish(17).
No numerical optical rank floor has been evaluated or certified by the
controls in this note. Formula(17) is an analytic theorem on(15).

## 6. What finite recurrence guarantees, and what it cannot

For any two real frequencies nu_1,nu_2, put the 197 points
k*(nu_1,nu_2) modulo1, k=0,...,196, into the 14-by-14 half-open grid of
196 squares. Two are in the same square. Their difference gives a lag
1<=ell<=196 with both return distances at most1/14. Likewise 200 scalar
points in 199 equal half-open bins give a lag1<=m<=199 with rotor1 return
distance at most1/199. This elementary pigeonhole statement is phase free.

It says nothing about the target rotor remaining separated from a return.
If nu_3=nu_1, every terminal near-return of rotor1 also nearly returns
rotor3. If nu_2=nu_1, the corresponding middle target has the same issue.
Arbitrarily close noncolliding speeds inherit this obstruction on a fixed
finite horizon by continuity. Rational independence alone therefore gives
no positive universal target-separation constant at horizon199. As a
particularly direct argument, arbitrarily small rationally independent
nonzero speeds make every lag1,...,199 a small return for every rotor.
The wedges can all be nonzero; this is a clock-coverage obstruction, not
an optical nonidentifiability theorem.

## 7. Clock error, noise and execution scope

The original symbolic reduced graph declares the exact rational step1/20.
The original NumPy implementation constructs times by floating arithmetic;
no equality of its stored array to the rational grid is assumed or tested.
If each actual sample time differs from k/20 by at most chi seconds, the
lag phase error in turns is at most 2*|N_j|*chi<=7*chi. Add7*chi to every
upstream eps in(13) and subtract7*chi from each target rho. Thus exact-return
conclusions require the exact clock; a perturbed clock needs the
approximate-edge gate, including a nonnegative remaining target radius.

No additional noise allowance is created by selecting row pairs or axes.
For data use the original per-axis RMS objective and sample count200, with
the v24 weighted Gram construction. Any explicit transformed residual
calculation must retain its incidence covariance/operator; independent
fresh noise balls for each selected edge would be unjustified.

The control file verifies free unit-circle polynomials, finite cyclic
order classification, analytic family integer reductions, exact radical
constants, rational interval boundary predicates and clock-error algebra.
It performs no trigonometric numerical call and imports no optical kernel.
No observed record, nonlinear inverse trial, full18 recovery, actual
optical exclusion or implemented whole-source rank enclosure is claimed.
