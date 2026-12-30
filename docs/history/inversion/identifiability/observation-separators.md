> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md)

# Finite-lag observation separators for collective rotor activity

September 17, 2026. Mathematical derivation and exact scalar/algebra controls
only. No optical evaluation, inverse run, archive input or new observation
fixture. This addresses parts of T5--T7; it does not begin deferred T10.

## 1. Result and scope

At a retained lag tau, a system whose three rotors nearly return to their
earlier orientations must nearly repeat its observed position. We give a
quantitative necessary inequality coupling the unknown speeds, wedges and
index envelopes. It holds through arbitrary speed collisions, retains all
four affine geometry/source coordinates, and excludes entire parameter
regions by a three-variable linear program. It requires no numerical fit,
hidden ray, known frequency basis, separation assumption or small parameter
cell.

The useful constants below apply to explicitly proved regular subfamilies.
For example, all original beam, glass, phase, speed, distance and source priors
remain free in the nonuniform wedge region

    sum_i |tan(ax_i)| <= 2/25.                              (1)

This permits one wedge approaching 4.57 degrees when the other two approach
zero; equal wedge magnitudes can approach 1.53 degrees. On this entire region,
if every rotor is within .001 turns of a return at a retained lag, either
coordinate changes by at most .322212 in model position units. An observed
increment exceeding that bound plus its deterministic observation allowances
excludes that whole speed/wedge region. The .001 here is a rotor return
distance, not the requested native parameter tolerance.

This is stronger than an excursion-only small-wedge test because it constrains
the speeds through the actual finite sample lags. It is still only a necessary
condition. It does not localize every compatible system or supply a practical
all-case inverse. In particular, large non-returning, near-critical regions
remain outside the useful guarantee supplied here.

## 2. A nonuniform regular envelope with full unknown nuisance parameters

Use either transverse axis. Let b be its unknown initial beam tangent and
p its source position. Choose bounds |b|<=b_*, |p|<=5 and |x_0|<=X_0, where
x_0=b/sqrt(1+b^2). Write r_i=|tan(ax_i)| and bound each unknown index by
13/10<=n_i<=nu_i<=181/100. The original wedge prior gives r_i<1/3.

Suppose throughout the region being excluded,

    X_0 + sum_i nu_i r_i < 3/5.                            (2)

This is a constraint on a region of unknown parameters, not calibration.
Individual bounds r_i<=rbar_i may be used separately when computing the
constants below; the enclosing rectangular rbar_i need not itself satisfy
(2) if a shared constraint such as (1) proves (2) for the actual region.

For incoming air direction (x,z), the glass root is B=sqrt(n^2-x^2). With
exit-face normal (s,c), slope m=s/c, and c>0, the exact optics give

    h=c*x+s*B, chi=sqrt(1-h^2),
    u=c*h-s*chi, t=s*h+c*chi, u-x=m*(B-t).                  (3)

Here |m|<=r_i and |s|<=r_i. Inductively |h| is at most X_0 plus the
successive sum nu_j r_j, and hence below 3/5. Thus chi>4/5. Moreover
t=c*(chi+m*h)>=c*(4/5-r_i*3/5)>0. The transmitted unit direction has
t<=1, so |B-t|<=nu_i and (3) closes |u|<=|x|+nu_i r_i. Consequently
every air horizontal component is below 3/5 in magnitude and every vertical
component exceeds 4/5, for every time and phase in this envelope.

The following uniform constants therefore hold at every prism:

    G=12/23, A=3/4, Lg=9/8, La=125/64,
    |g|=|x/B|<=G, |T|=|u/t|<=A,
    |g(x)-g(x')|<=Lg*|x-x'|,
    |T(u)-T(u')|<=La*|u-u'|,
    0<B-t<=mu_i:=nu_i-4/5.                               (4)

Indeed B>=sqrt(133)/10>23/20>1, and the scalar derivatives of g and T
give the displayed constants. The glass derivative bound uses a fixed
unknown n at both times; no index is changed or assumed known. All
intersection denominators obey 1-m*g>=1-rbar_i*G>0.

Two concrete regions satisfying (2) are:

* Full original beam prior: b_*=1/2, X_0=9/20 and sum r_i<=2/25.
  Since x_0^2<=1/5<(9/20)^2, the left side is at most .5948<.6.
* Beam tangents at most 1/10 in magnitude: b_*=X_0=1/10 and
  sum r_i<=27/100. The left side is at most .5887<.6. In particular
  both beam angles bounded by 5 degrees satisfy this beam condition.
  The wedge budget permits one wedge near 15.1 degrees, or three near
  5.14 degrees. All other original nuisance priors remain free.

## 3. An exact rotor slope modulus

For either axis, after a possible quarter-turn shift of phase, the face slope is

    m_a(theta)=a*cos(theta)/sqrt(1+a^2*sin(theta)^2),
    a=tan(ax), theta=2*pi*N*t+phase.                       (5)

Let d in [0,pi] be the circular distance between two phases. For |a|<=1/3,

    max_theta |m_a(theta+d)-m_a(theta)|
       = 2|a| sin(d/2)/sqrt(1+a^2*cos(d/2)^2)
       <= 2|a| sin(d/2).                                  (6)

For a>=0 the derivative magnitude on [0,pi] is
a*(1+a^2)*sin(theta)/(1+a^2*sin(theta)^2)^(3/2). As a function of
v=sin(theta) in [0,1], its derivative has the positive factor
1-2*a^2*v^2>=7/9. Hence this magnitude is symmetric and increases toward
pi/2. Among intervals of length d<=pi its integral is largest when centered
at pi/2; this also bounds intervals crossing a turning point by the triangle
inequality. At that centered interval the derivative has one sign and
integration attains the first expression in (6). Negative a follows by sign.

In particular, at any pair of times differing by tau,

    |Delta m_i| <= 2 r_i |sin(pi*N_i*tau)|.                (7)

There is no phase bound, speed separation or incommensurability assumption.
Equation (7) holds throughout the original wedge prior, independently of the
regular envelope needed for the response constants below.

## 4. Exact rational response weights for a pair of times

Choose individual caps rbar_i<=1/3 for a region satisfying (2), and put
H=(15,15,200), the full original upper bounds on the two gaps and workpiece
distance. Starting with Pbar_1=5+6*b_*, compute absolute position caps

    Ebar_i=(Pbar_i+3*G)/(1-rbar_i*G),
    Pbar_(i+1)=(1+rbar_i*A)*Ebar_i+H_i*A.                  (8)

The distance coordinates themselves remain the same unknown values at both
times. There is no added positive-path-length assumption. Define

    alpha_i=(1+rbar_i*G)/(1-rbar_i*A),
    beta_i=mu_i/(1-rbar_i*A).                             (9)

For arbitrary nonnegative slope differences v_i, start e_0=D_1=0 and set

    e_i=alpha_i*e_(i-1)+beta_i*v_i,
    J_i=[D_i+(3+rbar_i*Ebar_i)*Lg*e_(i-1)+G*Ebar_i*v_i]
                                                  /(1-rbar_i*G),
    D_(i+1)=(1+rbar_i*A)*J_i
             +(H_i+rbar_i*Ebar_i)*La*e_i+A*Ebar_i*v_i.  (10)

This recurrence is linear with nonnegative rational coefficients in v. Define
V_i as the value of D_4 when v_i=1 and the other two v's are zero. Then

    |F_a(t+tau)-F_a(t)| <= sum_i V_i |Delta m_i|
                        <= 2 sum_i V_i r_i |sin(pi*N_i*tau)|.  (11)

All eighteen coordinates are still unknown. Computing V uses only prior
caps and geometry upper bounds; it does not evaluate the optical forward map.

To prove (10), subtract the last identity in (3) at the two times. The fixed-n
scalar bounds |Delta B|<=G|Delta x| and |Delta t|<=A|Delta u| give

    (1-rbar_i*A)|Delta u|
      <=(1+rbar_i*G)|Delta x|+mu_i|Delta m|.

For the actual exit position E=(P+3g)/(1-mg), exact subtraction gives

    (1-mg)Delta E=Delta P+3 Delta g+(mg-m'g')E'.

The first position line in (10) follows. Finally
P_next=(1-mT)E+G_i T gives, by exact subtraction,

    Delta P_next=(1-mT)Delta E+(G_i-m E')Delta T
                                      -(Delta m)T'E'.

This proves the last line. Both comparisons share source and beam, so
Delta P_1=Delta x_0=0. The proof compares physical endpoints directly and
does not assume the interpolation between two optical states is physical.

## 5. Observation-dependent region exclusion by a three-variable LP

Let y_(k,a) be the actual data and eta_(k,a) a valid deterministic allowance
relative to the stated exact model. For every retained lag tau define

    D_a(tau)=max(0, max_(t_l-t_k=tau)
              [|y_(l,a)-y_(k,a)|-eta_(l,a)-eta_(k,a)]).   (12)

Every compatible member of the region obeys (11) with D_a(tau) on the left.
These are finite-data inequalities: exact sample differences, including their
data/model contract, are required. No new or interpolated observation is used.

For a speed interval I_i=[L_i,U_i], choose any integer ell_i and define

    q_i=min(1, (22/7)*max(|tau*L_i-ell_i|,
                         |tau*U_i-ell_i|)).              (13)

Then q_i bounds |sin(pi*N_i*tau)| throughout I_i. Choosing ell_i closest
to tau*(L_i+U_i)/2 gives the sharpest such integer-centered linear bound.
A sharper verified sine bound may replace (13). Thus every compatible system
with r in a supplied rational wedge polytope W satisfies

    D_a(tau) <= B(tau):=max_(r in W) 2 sum_i V_i q_i r_i.  (14)

If D_a(tau)>B(tau), the entire region is excluded. For
W={0<=r_i<=rbar_i, sum r_i<=R}, the maximum is exact fractional knapsack:
allocate the budget R to coordinates in descending order of 2V_i q_i.
There are three coordinates, at most six ordering comparisons, and no hidden
ray or nonlinear inverse evaluation. More general linear wedge/index-budget
constraints can instead use an exact three-variable LP.

The same statement supplies conditional individual exclusions. If the other
two terms have combined upper bound C and D_a(tau)>C, then
r_j |sin(pi*N_j*tau)| >= [D_a(tau)-C]/(2V_j). In general no particular
prism can be singled out without such a bound on the others.

For short lags, |sin(pi*N*tau)|<=pi*|N*tau| gives a collective lower bound
on sum V_i r_i |N_i|. At longer lags (14) can exclude neighborhoods of
simultaneous returns near different integer multiples of 1/tau. Collisions
do not invalidate either test. Multiple retained lags give intersecting
necessary constraints on the same three speeds and wedges.

## 6. Explicit scales; no observation fixture is used

All values in the accompanying report are exact fractions; these decimals
are explanatory upper bounds.

For the full-beam simplex (1), choose rbar_i=2/25 for all i when computing
V, while retaining sum r_i<=2/25 in W. Although that surrounding rectangle
does not satisfy (2), the actual simplex does, as required in Section 2.
The resulting weights are bounded by

    (V_1,V_2,V_3) < (640.762, 556.182, 480.084).

If |N_i*tau-ell_i|<=.001 for all i, then B(tau)<.322212.
At the exact grid lag tau=1/20, if |N_i|<=s for all i, then

    D_a(1/20) <= 16.110575*s.                             (15)

For example the symbolic condition D_a(1/20)>=1 excludes s<=.062; this
is an illustrative threshold on data, not a claim that such data were read.
With the narrower equal wedge caps rbar_i=2/75 and full beam prior,
V<(522.353,486.568,452.043), and the same .001-turn near-return condition
gives B(tau)<.244886.

For beam tangents <=1/10 and equal wedge caps rbar_i=9/100,
V<(659.191,564.777,480.942), and B(tau)<.964491 at .001-turn return
distance. Thus useful finite numerical thresholds are obtained on explicit
regions; no fourth-root cell-width constant or astronomical partition enters
these tests. These numbers do not measure runtime or coverage of an inverse.

## 7. Exact full-prior return obstruction and limits

Without any small-wedge or regularity envelope, the exact condition

    r_i*sin(pi*N_i*tau)=0 for every i                       (16)

forces identical face normals at the two times. The deterministic forward
relation, with the same unknown source and geometry, then gives identical
positions whenever both traces are on the original physical branch. Therefore
any positive D_a(tau) excludes (16) on the entire original prior. The regular
envelope above quantifies finite neighborhoods of that exact condition.

These tests cannot prove that every prism rotates or has a nonzero wedge.
ATTACK_EXACT_AMBIGUITY_2026_09_17.md supplies a stationary-first-prism family
with three nonzero wedges and a nonconstant scan, while changing first-prism
shape and index and compensating the unknown beam/source leaves the scan
identical. The weights in (11) correctly assign zero time-variation contribution
to that stationary prism. Calling scan motion proof of an individually active
prefix would contradict this exact family.

Nor can finite-lag upper bounds prove feasibility, uniqueness or an accuracy
obstruction when exclusion fails. Outside the proved regular envelope, later
critical exits can have the sharp fourth-root response already established in
ATTACK_STATE_CONTRACTION_2026_09_17.md. One must not extend the Lipschitz
weights through that boundary without a new argument. The ordinary non-returning
speed regions can also make (14) too large to constrain useful parameters.
Consequently T5 and T7 remain open: this supplies a cheap large-region
separator, not complete global confinement.

## 8. Source and control binding

The model identities are in risley_lattice/fmodel.py and
RAY_TRANSFER_ELIMINATION.md. The initial excursion argument and scalar slope
bounds are in SCAN_EXCURSION_BOUND.md. The present result adds the nonuniform
budget, exact rotor-return modulus, direct two-time response weights and finite
lag speed/wedge LP exclusions. It may also use an independently certified
tighter regular envelope; merely passing a numerical physical check is not a
replacement for Section 2's whole-region hypotheses.

Reproducible controls:
experiments/attack_observation_separators_control.py and
experiments/results/attack_observation_2026_09_17/separators_control.json.
They use only Fraction arithmetic, formal polynomial identities, and synthetic
linear recurrences/polytope vertices. They preserve source hashes, exact
fractions, check counts and failures. No source file from an earlier pass is
modified, and no optical trace, observation fixture or archive is loaded.

Independent review corrected the strict comparison in (15) to a weak one:
at s=0 both sides are zero. The exact positive-s threshold and all scalar
controls are unchanged. The original proof snapshot and its original
225-check report are preserved beside separators_review_v2.json, which binds
the corrected proof and records the review. No control was rerun for this
one-symbol correction.
