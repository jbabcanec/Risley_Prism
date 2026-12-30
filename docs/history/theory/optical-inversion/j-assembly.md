> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/J_assembly.md)

# J. Assembly: the explicit two-prism theorem

Updated 2026-09-29.

**Status: the longer-record P=2 theorem is proved, with full native
competitor coverage and native coordinate accuracy 1/1000.** Its record
length and positive noise allowance are explicit expressions. The truth
regime is proved nonempty. The proof is computer-assisted only in G3's
physical-order inequality.

The wedge range now includes every nonzero angle from -18 to +18
degrees, with constants depending explicitly on the declared wedge
scale. The finite speed-separation condition remains. Exactly zero
has a proved ambiguity in the original fourteen coordinates; see
[P_full_wedge_range.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/P_full_wedge_range.md), including its fixed-speed
nonvacuity proof and its obstruction to uniform positive noise near zero.

This is a theoretical result with extremely conservative constants. It
does not certify K=200 at the intended instrumental allowance. O5 proves
that such a claim is actually false on the original a=10, delta=10/L
regime, and proves a uniform short-record obstruction on the broader
native class. A useful K=200 theorem would require a different quantitative
regime and sharper estimates.

The complete statement and constant formulas are in
[N_native_accuracy.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/N_native_accuracy.md). This assembly replaces the
earlier list of missing interfaces. The older A--K notes are retained;
their conditional statements do not acquire stronger quantifiers merely
because the new route succeeds.

## 1. Precise theorem and quantifiers

Use the exact P=2 model and native prior of BRIEF.md. There are fourteen
unknowns in physical order:

    (N1,N2,ax1,ax2,ay1,ay2,n1,n2,d,g,beta_x,beta_y,p_x,p_y).

Samples are taken at t_k=k/20, k=0,...,K-1, with per-axis hard allowance
eta. Let A_i=sin(ax_i) and fix any integer a>=10. The declared truth
regime is the native prior, physical at every measured timestamp,
together with

    |A1|,|A2|>=1/a,
    dist(v.N,20 Z)>=delta for 0<|v|_1<=8q2^2.       (J1)

Here q2 and delta, and the sufficient K0 and eta0, are the explicit
constants specified below. This is a finite nonresonance test, not an
assumption of irrational speeds. The union over a covers every pair
of nonzero native wedge angles. Constants and the finite speed test
depend on a; this is not a uniform guarantee as the wedges vanish.

**Theorem J1.** For K>=K0 and 0<=eta<=eta0, if a truth in (J1) produces
the observations within eta, then every native physical specification
compatible with those observations within eta has the same physical
rotor order and satisfies

    max_j |theta_j'-theta_j|<=1/2000<1/1000.         (J2)

The coordinates in (J2) use the original degrees, Hz, indices and length
units. Competitors need only be physical at the measured timestamps.
They are not assumed to satisfy the truth's wedge floor, nonresonance,
whole-torus guards, monotonicity or any initialization condition.

For rational observations and rational allowance, a finite exact
procedure selects a compatible physical representative in (J1).
The truth's existence makes this restricted selection nonempty, while
the guarantee still covers all native competitors. Applying J1 to the
selected representative confines the entire compatible set within
1/2000 of it. Coordinate rounding within an additional 1/2000 gives
an enclosing radius 1/1000. The exact selected representative fits
within eta; residual feasibility of rounded coordinates is separate.

Proof: N, Theorem N2 and Proposition N3. The ingredients, including the
candidate-coverage argument, are described next.

## 2. Where the formerly missing interfaces are closed

**Global last-prism inverse: E4.**
[E4_global_algebraic_modulus.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/E4_global_algebraic_modulus.md) uses
the exact 33-value physical inverse, including Q=0, and a full algebraic
projection bound on the physical graph. It proves, for arbitrary
incidence and offset on both axes and every native competitor,

    ||Delta(A,n,d,sigma,Q)||_infinity
        <=600(4 C_a epsilon)^(1/E).                 (J3)

The integers E,C_a are given by 210 specified projection recurrences.
There is no local-entry hypothesis, nonzero-offset condition or fitted
unrestricted polynomial coefficient vector. The constants are very
large. E3 remains a separate, less conservative result when one true
axis is centered and normally incident.

**Every native competitor has a usable torus extension: L.**
[L_full_prior_extension.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/L_full_prior_extension.md) proves position
monotonicity throughout the native transmitted P=2 domain. It clamps
only a nontransmitted last-face angle to its critical limit, giving a
continuous auxiliary response that agrees with every physical sample.
This is not an assertion that rays transmit through TIR.

For its complex torus response Z the uniform bounds are

    ||Z||_infinity<=8000,
    |Z(gamma)-Z(gamma')|<=4000000 sqrt(dist(gamma,gamma')).

A fixed neighborhood of the flat state has positive tilt derivatives
for every native specification. This gives explicit generator
amplitudes and strict dominance over all nongenerator lines. Tensor
Fejer approximation supplies, for every candidate,

    tau(q)=40000000/sqrt(q+1), L_q=(2q+1)^2.

Thus a candidate does not need the whole-torus physical or analytic
premises of the older A/C/D route.

**The moving record forces the missing candidate hypotheses: M.**
[M_full_prior_finite_record.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/M_full_prior_finite_record.md) first
matches each truth generator to a candidate line. Integer relations
and the truth's finite nonresonance force the candidate lines to be
separated. Their amplitudes force a positive candidate wedge floor.
Matching in both directions gives inverse integer matrices; generator
dominance forces those matrices to be positive permutations.

For h=10^(-6), a0=1/a and C_A=20000000, define

    aT=h^2 a0/2, a_c=aT/(4 C_A),
    s0=h^2 min(a0,a_c)/2, mu0=h^4 min(a0,a_c)/40,
    r=delta/(32q2^2),
    e=3eta+2tau(q2)+20 L_q2*8000/(K r),
    alpha=sqrt(2e/s0).

When e<=min(mu0/4,s0/32), every compatible candidate has |Ai'|>=a_c,
the matched wedge signs agree, and

    |Delta Ni|<=20alpha/K,
    |Delta ay_i|_radians<=4alpha.                   (J4)

Three different Fourier degrees prevent a circular error budget:
q2 for rotor matching, q1 for coefficient comparison and q0 for
pointwise reconstruction. Equation M(11) bounds the intrinsic torus
distance, including the initial-phase correction. B's corrected
large-sieve bound is the matrix estimate used here.

**Physical order: G3.**
[G3_global_order_curvature.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/G3_global_order_curvature.md) proves
that the signed coefficient expression

    S=[(L1 C12-L2 C21)L1 L2-C11(L1^2 C02-L2^2 C20)]L1 L2

has the sign of physical order, with |S|>=2a0^8 for the truth.
All competing shapes and beam parameters are free. Its explicit
small-square response separation is

    mG(a0)=min(1,[a0^8/(24*204800^5*16384^3)]^2).

The one computer-assisted step encloses a specified rational curvature
function over a box containing the native parameter domain, proving
R>1/100000. The completed outward lower bound was
0.000015231554579386929. Its arithmetic contract and reproducer are
in G3. No optical records enter this proof.

**Entering ray and upstream recovery: E2 and F.**
[E2_entering_ray_readout.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/E2_entering_ray_readout.md) obtains
entering direction and position uniformly on |u1|<=1/100 once the
last hardware is confined. Its scalar derivative is >=111/33800.
[F_upstream_inverse.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/F_upstream_inverse.md) uses first and third
angular coefficients and the position's first coefficient. Its inverse
remains regular at normal incidence. N supplies explicit analytic
radii, four-value interpolation errors and every composed loss factor.

Together they give a native shape modulus Omega_a(epsilon). In
particular, with B_a=Omega_a(1), all explicitly defined,

    Omega_a(epsilon)<=B_a epsilon^(1/(4E)), 0<epsilon<=1. (J5)

No entry into a local contraction ball is needed. K's conditional
joint-fit result is an alternative, not a remaining premise of J1.

## 3. Explicit constants and a nonempty operating regime

Set t=1/1000 and fix any integer a>=10. Define

    eps=min(1/2,mG(1/a)/2,[t/(2B_a)]^(4E)).

Use these sequential choices, with M=8000:

1. Choose q0>=1 with tau(q0)<=eps/8.
2. Choose q1>=2q0 with tau(q1)<=eps/(128sqrt(L_q0)).
3. Set

       b=min(1/4,t/480,
             eps/[512sqrt(L_q0)q1 L_q1 M],
             eps/[32q0 L_q0 M]),
       d_e=min(s0 b^2/2,mu0/4).

4. Choose q2>=q1 with tau(q2)<=d_e/6.
5. Put

       Q=4q2^2, L=4Q^2+2Q+1, delta=10/L,
       r=delta/(32q2^2),
       eta0=(1/2)min(d_e/9,eps/[192sqrt(L_q0)]),
       K0=ceil max(2,40/delta,60 L_q2 M/(r d_e)).     (J6)

For any tail target z, the choice
q=max(q_min,ceil((40000000/z)^2)) suffices. Thus (J6) contains only
specified finite integer recurrences, arithmetic, radicals and ceilings.
It is a sufficient record length, not a claim to the shortest one.

Alternatively declare any rational 0<delta<=10 satisfying (J1) and
use it in r and K0. In particular P2 proves that the fixed speed pair
(sqrt(2),sqrt(3)) satisfies (J1) at every a when
delta=1/[2(18Q)^3]. The preceding cutoffs and eta0 are unchanged.

Nonvacuity is proved in N, Lemma N1. The speed pair

    N1=20/L+sqrt(2)/(100 Q L),
    N2=20(2Q+1)/L+sqrt(3)/(100 Q L)

has separation >499/(25L)>delta. An open neighborhood of this pair
retains (J1). An independent open domain with either sign and
1/a<|Ai|<min(.12,2/a), indices in
(1.35,1.45), small beam angles and offsets, g in (4,6) and d in
(90,110) is physical over its entire torus. This proves that the truth
regime has interior. All degrees are finite and eta0 is strictly
positive. The tail, rotor, order and inverse inequalities therefore
hold together on an actual nonempty class.

P3 further proves that every native wedge-angle pair, including
the +/-18-degree endpoints, admits whole-torus-physical hardware.
With P2's fixed speeds, this establishes nonvacuity at every nonzero
angle pair, rather than only in the small-wedge example above.

## 4. Exceptional fibers and genuine obstructions

[I_nonresonance_and_fibers.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/I_nonresonance_and_fibers.md) gives the
finite spectral test, both an upper bound and an exact finite area
formula for its failing speed strips, and explicit zero-wedge fibers.
Failure of spectral
separation alone does not imply physical nonidentifiability.

[O_exceptional_fibers.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/O_exceptional_fibers.md) gives a finite
complete invariant description of the physical scan germ, without a
speed assumption. It realizes each physical system as a polynomial
differential system on 69 variables of degree at most 196. A specified
finite ideal-stabilization bound gives a universal derivative order
Jstar. Equality of the two output jets through Jstar is equivalent
to equality of the physical analytic scan germ.

Consequently O(8) is an exact finite algebraic description of the full
fiber on each stratum qN1-pN2=0, including N1=+/-N2, with the common
speed unknown. Complete algebraic decomposition determines its
coordinate projections, discrete alternatives and continuous freedoms.
Removing the stratum constraint covers competitors in other strata.
This is an effective classification theorem; a short closed-form
catalog of every all-active resonant hardware fiber has not been
calculated. The finite-jet statement concerns a connected physical
time interval and is not a stable finite-noise derivative estimator.

O also gives direct stationary-first-prism fibers and an explicit
short-record obstruction. For every finite K and every eta>0 it
constructs two whole-torus-physical native systems, with nonzero
wedges and distinct nonzero rationally independent speeds, whose
records differ by less than eta but whose d values differ by one.
Thus uniform 0.001 recovery at positive allowance over that whole
class is impossible. On the original a=10, delta=10/L subcase of
(J1), O5 also disproves its K=200, eta=10^(-5) version. A stronger
speed regime could have a different conclusion.

P4 proves that exactly zero wedge leaves that prism's speed and
phase invisible, so even exact infinite data cannot confine all
fourteen coordinates to 1/1000. P5 gives a separate all-time
obstruction at arbitrarily small nonzero wedges: two phases two
degrees apart become arbitrarily indistinguishable while both
speeds stay fixed at sqrt(2),sqrt(3). Thus the dependence of eta0
on the lower wedge scale is necessary, not only a loss in this proof.

## 5. Verification and scope

The checks added in this work are exact symbolic/rational identities
or a validated inequality proof over a declared box:

- EG_global_symbolic.py: E3/G2 identities, G3 coordinate covariance,
  upstream curvature and analytic inequalities.
- E4_polynomial_bounds.py: physical graph degree <=6, integer
  coefficient norm <2^26, and the projection input count.
- L_native_monotonicity.py: the continuum bounds used in native
  monotonicity and the uniform continuity constants.
- MN_budget_symbolic.py: window, three-degree budget, interpolation
  and native-unit constants.
- O_graph_symbolic.py: the triangular optical graph and differential
  system dimension and degree bounds.
- P_wedge_scale_symbolic.py: the fixed-speed algebraic norm identity,
  wedge-scale substitution and full-angle physical-domain bounds.
- G_general_orientation_interval.py --bernstein --max-boxes 50000:
  the completed computer-assisted curvature inequality.

The earlier EF symbolic checks and A/B/D corrections remain applicable.
No optical solver, synthetic or archived record, statistical argument,
recovery count or manifest was used for these results.

The longer-record P=2 objective is closed in the sense of Theorem J1.
The constants establish a theorem, not a practical implementation or a
useful instrumental-noise allowance at K=200. A shorter-record theorem
on a stronger regime, a compact formula-by-formula classification of
every resonant fiber, and P=3 are separate work. The old fixed-200 T5
criterion must not be marked achieved from J1.

Subsequent implementation: [Q_uniform_hardware_guarantee.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Q_uniform_hardware_guarantee.md)
proves an additional uniform hardware/noise theorem and implements its
projected inverse. It gives executable 200-sample guarantees on explicitly
declared manufacturing/calibration boxes, including a box touching the
signed 18-degree endpoints. Those boxes must be independently justified;
Q does not replace J1's full-native-competitor quantifier or establish
the full-prior fixed-200 criterion.

Subsequent machine checking: Q Sections 7--8 and `formal/README.md`
record fully checked Lean recovery theorems for two declared P=2 boxes
(including the signed 18-degree endpoints) and one declared P=3 box.
They include exact optical arithmetic and checked rational executions.
These calibration-box results do not constitute a Lean formalization
of J1's full-native-competitor theorem; their exact scope and three-prism
protocol are recorded in `experiments/POC3_FORMAL.md`.

Broad P=3 extension, 2026-09-29:
[R_broad_three_prism_theorem.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/R_broad_three_prism_theorem.md) proves
a separate eighteen-unknown finite-record theorem on an explicit guarded,
tilt-monotone hardware class. Its broad product subfamily permits every
nonzero signed wedge angle up to 18 degrees, unknown indices in [1.3,1.4],
and the full native distance/gap ranges, without a nominal configuration.
It gives explicit conservative noise/record constants and exact algebraic
selection. Unlike J1, its competitors must also belong to the declared
guarded monotone class; extending coverage to all sample-physical native
P=3 competitors remains open. R is a mathematical proof with exact supporting
checks, not a Lean formalization or a practical 200-sample result.

Quantitative research follow-up, 2026-09-29:
[S_research_sharper_bounds.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/S_research_sharper_bounds.md) proves
exponential hard-cutoff tails on the same C_b classes, with an explicit
strip bound on R5; gives a fixed 15361-state algebraic determining design
for P=3 shapes and order; and substitutes a published positive-minimum
bound for R's repeated projection recurrence. The states are evaluations
of the normalized response supplied by the torus bridge, not timestamps.
Its alternative assembled constants remain impractical. A smaller
25-state design is proved constructible but has not been constructed.
No new Lean or K=200 guarantee is claimed.

Constructive broad-shape follow-up, 2026-09-30:
[T_scale_invariant_inverse.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/T_scale_invariant_inverse.md) proves a
global contraction inverse for the unknown-incidence, unknown-offset last
prism on a rectangle containing R5's flat and specified small-upstream
slices. Three exact coefficient invariants cancel wedge and distance;
the inverse is global on that rectangle, not local about nominal hardware.
[U_three_prism_order.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/U_three_prism_order.md) extends G3's corrected
curvature expression to every pair in P=3, retaining the third flat plate.
It gives the explicit order margin |S|>65000*a0^8 throughout R5.
[V_constructive_three_prism_shape.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/V_constructive_three_prism_shape.md)
composes these with F into a finite quantitative inverse for all twelve
normalized shape coordinates and physical order. A concrete sufficient
design has at most 35049 normalized states, pairwise response allowance
1e-45, and native error <.000573 when the truth's wedge sines have magnitude
at least .1. A terminating exact budget construction covers every positive
wedge floor. Both truth and competitors must lie in R5. These results
remove the generic algebraic-height estimate from this restricted shape
step; they do not yet give useful raw-record length/noise constants, a
200-sample guarantee, or new Lean proofs.

Moving-record follow-up, 2026-09-30:
[W_two_window_record.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/W_two_window_record.md) uses A's convolution
window at two centres to obtain speed/phase errors linear in the line
error, replaces the large phase-transport derivative bound by a uniform
optical bound, and composes V with the raw scan. Its explicit R5 theorem
confines all eighteen coordinates, with no nominal hardware. The sufficient
constants remain impractical: K approximately 3.57e58 and per-axis allowance
approximately 8.34e-69. They are not a claim about a practical implementation.
[X_short_record_obstruction.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/X_short_record_obstruction.md) proves an
actual obstruction to K=200 at allowance 1e-6 on this class. All three
speeds can be near 1 Hz, rationally independent, and satisfy W's finite
nonresonance guard; all wedges are nonzero and at least .1 in sine
magnitude. Two systems with d=100 and d=100.003 fit the same observations,
so no estimator can guarantee .001 distance accuracy. The proof uses an
exact 5628-cell enclosure of the whole coherent direction curve. A minimum
individual speed alone does not remove this near-coherent obstruction.

Coupled finite-jet follow-up, 2026-09-30:
[Y_global_quartic_shape.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Y_global_quartic_shape.md) gives an alternative
global R5 shape inverse from 30 coupled scalar coefficients through total
degree four. A corrected curvature of the two upstream responses replaces
the isolated last-prism fifth coefficient. Two three-variable maps have
certified global contraction factors 9/10 and 2/3; the latter is verified
on its whole seven-dimensional hardware/context box without subdivision.
This identifies all twelve shape coordinates and physical order, with
unknown incidence and source position. It changes the algebraic shape
step rather than improving W's raw-scan bound: a useful deterministic
readout of this information and the unknown rotors from 200 moving samples
remains open. Y does not transfer V's response-noise allowance to jet data,
and it does not invalidate X's obstruction.
