> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/W_two_window_record.md)

# W. Two-window rotor confinement and an explicit full-record P3 theorem

2026-09-30. Mathematical proof with exact rational budget checks. Uses
the convolution window already proved in A, the global generator-matching
argument of R, S's analytic majorants, B's large-sieve theorem, and V's
constructive shape inverse. The changes are a two-centre phase argument,
a smaller uniform optical derivative bound, and a new assembly of the
finite-record estimates. No optical solver or synthetic scan is run.
This is not a Lean formalization.

This note closes the explicit interface from noisy moving samples to V's
normalized shape input on R5. It does NOT close the practical 200-sample
problem. The calculated record bound is still about 3.57*10^58 samples;
the per-axis allowance is about 8.34*10^(-69). Reporting those numbers as
a practical recovery guarantee would be incorrect.

## 1. Whole-family derivative constants

Use R5 for both truth and competitor, and |A_i|>=a0>0 for the truth.
Only the truth will need a frequency-separation test. Let Z denote the
intrinsic complex torus response, and let P_q be its hard Fourier cutoff
to [-q,q]^3. From S,

    M=800, L_q=(2q+1)^3,
    tau(q)=169444800(20/21)^(q+1),
    |zeta_m|<=M, ||Z-P_q||_infinity<=tau(q).               (W1)

**Lemma W1.** Uniformly on R5 and the real phase torus,

    |partial H_axis/partial s_i| <25000,
    |partial Z/partial A_i| <50000,
    |partial Z/partial gamma_i| <15500.                  (W2)

Proof. S's Section 3 continues either axis to every independent complex
sine-tilt perturbation of modulus <=31/1900 about a real physical state,
with axis modulus <400. Its majorants apply on the entire enlarged real
tilt cube |s_i|<=.31, so boundary wedge values cause no problem. Cauchy's
derivative estimate gives 400/(31/1900)=760000/31<25000. The chain rule
on the two axes gives the second bound; |A_i|<=.31 gives the third.
These are continuum bounds from the positive optical branches, not
sampled derivatives. QED.

Setting A_i=0 removes every Fourier coefficient involving rotor i.
Integrating W2 along the R5 segment from 0 to A_i therefore gives

    |zeta_m|<=C_A |A_i|, C_A=50000, whenever m_i!=0.       (W3)

The R5 inclusion in C_2 also gives the generator lower bound and
generator-dominance gap in R4. Retain its conservative constants

    aT=a0/4, ac=aT/(4 C_A), s0=ac/4, mu0=ac/16.          (W4)

The same constants apply with no wedge floor initially imposed on the
competitor. The matching proof below forces its wedges to be >=ac.

## 2. A positive convolution window

Choose even p>=2 and integer n>=2. Convolve the normalized length-n
box p times. The resulting nonnegative weights sum to one and have
support {0,...,D}, D=p(n-1), with integer centre D/2. Their centred
frequency transform, with frequencies in Hz and sample rate 20 Hz, is

    H(f)=d_n(f)^p,
    d_n(f)=sin(pi n f/20)/(n sin(pi f/20)).               (W5)

This is the window of A, Section 3; no new window construction is claimed.
Even p makes H nonnegative, bounded by one, and 20-periodic. The usual
geometric-sum identity and |sin(pi x)|>=2|x| for |x|<=1/2 give

    H(f)<=min(1,[10/(n dist(f,20Z))]^p).                 (W6)

Use two copies on indices 0,...,D and D,...,2D. Their centres are D/2
and 3D/2, separated by D. The full record has K=2D+1 samples. Since the
weights are nonnegative and normalized, a pointwise hard error bound
is preserved without noise amplification. The windows may overlap at
their common endpoint; no probabilistic independence is needed.

**Lemma W2 (a main-lobe inequality).** For |f|<20/n,

    1-d_n(f) >= (2/3)(n^2-1)(f/20)^2.                   (W7)

Proof. Write d_n as the average of cos(2pi(j-(n-1)/2)f/20). Every
argument has modulus less than pi. Use 1-cos x>=2x^2/pi^2 on that
interval, and the exact variance (n^2-1)/12. QED.

## 3. Global rotor matching, including unrestricted competing speeds

Fix q>=2, 0<delta<=1 and assume on the truth alone

    dist(v.N,20Z)>=delta for every integer
                       0<|v|_1<=Q, Q=64q^3.             (W8)

Set r=delta/(256q^3), choose n>=20/r, and put

    e=3eta+2tau(q)+2L_q M 2^(-p).                       (W9)

Here both systems fit the same observations within eta in EACH axis.
Their complex record difference is at most 2sqrt(2)eta<3eta.

**Lemma W3 (global matching).** If

    e<=min(mu0/4,s0/32),                                (W10)

every compatible R5 competitor has wedges of magnitude >=ac. A positive
permutation matches its generators to the truth within r in ordinary Hz.
Both matched generator magnitudes are at least s0. At EACH window centre,
their complex centred coefficients c,d satisfy

    |c-H(Delta)d|<=e, |d-H(Delta)c|<=e,                  (W11)

where Delta is the matched speed difference.

Proof. The global proof R7 uses only a normalized averaging kernel,
leakage bounds, generator dominance and finite integer relations. W6
supplies leakage <=2^(-p) outside r. There are at most L_q terms from
each system, each bounded by M; the two remainders cost 2tau. Thus W9
is a valid replacement for every averaging error in that proof.

For completeness the integer steps are as follows. Every truth generator
must have a candidate line within r, since otherwise its magnitude is
at most e<aT. Write the matching as N=U N'+20z+epsilon, with rows of U
in [-q,q]^3 and |epsilon|_infinity<=r. A rank-deficient U has an integer
left-null relation of length <=6q^2, contradicting W8. For nonzero d in
[-2q,2q]^3 the vector v=d adj(U) is nonzero and has length <=36q^3;
|det U|<=6q^3. Hence candidate lines are separated by

    delta_c=delta/(24q^3)>4r:

otherwise the truth relation v would have alias distance at most
6q^3 delta_c+36q^3 r=25delta/64<delta. A matched candidate coefficient
has magnitude >=aT-e; W3 and a nonzero entry in every column of U force
each candidate wedge to be >=ac.

Repeat in the reverse direction, giving V. The row lengths of I-UV are
<=1+9q^2, and their alias errors are <=(3q+1)r<delta, so UV=I. If a row
i of U is not a positive unit vector, choose j with U_ij V_ji!=0.
Then row j of V is not e_i. The two generator-dominance gaps give
truth_i<=candidate_j-mu0+e and candidate_j<=truth_i-mu0+e, a contradiction.
Thus U,V are positive permutations. The native speed bound |N_i|<=3.5
turns the modulo-20 match into an ordinary match. All other lines are
outside r at either matched centre frequency, giving W11. QED.

## 4. Linear speed and phase confinement from two centres

**Theorem W4.** In addition to W10 suppose e/s0<=alpha and

    100p alpha<=1.                                      (W12)

Then corresponding wedge signs agree, and

    |Delta N_i| <=20alpha/D,
    |Delta ay_i|_radians <=2pi alpha,
    max_(0<=k<=2D) |Delta(ay_i+2pi N_i k/20)| <19alpha.   (W13)

Proof. W11 and 0<=H<=1 imply (1-H)|c|,(1-H)|d|<=e, hence H>=1-alpha>1/2.
W6 first gives |Delta|<20/n, so d_n is positive. Since

    1-H=(1-d_n) sum_(j=0)^(p-1) d_n^j
          >=(p/2)(1-d_n),

W7 gives D|Delta|/20<=sqrt(3p alpha)<1/4. This coarse bound fixes the
phase-wrap branch between the two centres.

At either centre W11 now gives |c-d|<=2e. For radii at least s0,
|r u-s v|>=s0|u-v|, so the principal phase difference at either centre
has modulus <=pi alpha. The difference between those two phases equals
2pi D Delta/20 modulo 2pi. Its true modulus is less than pi/2 by the
coarse bound, whereas the two small principal phase errors have difference
at most 2pi alpha. Thus the integer wrap is zero and
|Delta|<=20alpha/D. Transporting the first-centre phase to time zero adds
at most pi alpha, giving the second inequality in W13. The generator
coefficients are real with signs equal to their wedges. Opposite wedge
signs would require an initial phase discrepancy at least 4pi/5 under
the native phase intervals [-pi/10,pi/10]; the derived bound excludes it.
Finally transport to k=2D adds at most 4pi alpha, giving 6pi alpha<19alpha.
QED.

The square root is used only to exclude a wrap. The FINAL frequency and
phase bounds are linear in e/s0. R14's square-root loss is removed.

## 5. Torus comparison without frequency-cutoff derivative losses

**Lemma W5.** Under the preceding hypotheses and K>=40/delta,

    ||Z-Z'||_infinity
       <=2tau(q)+2sqrt(L_q)[3eta+10^6 alpha+2tau(q)].     (W14)

Proof. Align the candidate to the truth's phases and speeds along the
record. W2 and W13 bound the change in its full response by
3*15500*19alpha<10^6 alpha. This uses the optical derivative directly,
instead of summing q L_q separate coefficient derivative bounds. The
aligned records therefore differ by at most 3eta+10^6 alpha. Truncating
both costs 2tau. Their common frequency matrix has minimum singular value
at least sqrt(K/2) by B, since W8 separates its frequency differences and
K>=40/delta. The coefficient-vector discrepancy is at most sqrt(2) times
the bracket in W14. Cauchy--Schwarz over L_q coefficients, followed by
the two tails, proves the displayed weaker bound. Initial truth phases
multiply coefficient differences by unit complex numbers and cause no
additional loss. QED.

## 6. A complete exact budget and the full eighteen-coordinate theorem

For the concrete target native error .001 and a0=.1, take V's shape-input
allowance epsilon=10^(-45), and set C=1000001. Search increasing q>=2,
using B_q=(2q+1)^2>=sqrt(L_q), and define

    alpha=min(1/1000, .001/720, epsilon/(8 C B_q)),
    p=smallest even integer >=2 with 2^p>=6L_q M/(s0 alpha).

Stop when

    tau(q)<=s0 alpha/12,
    tau(q)<=epsilon/(16B_q), 100p alpha<=1.              (W15)

Exponential tail decay against polynomial/logarithmic factors makes this
a terminating exact rational search. Then set

    Q=64q^3, delta=1/(10000Q^3), r=delta/(256q^3),
    n=ceil(20/r), D=p(n-1), K=2D+1,
    eta=s0 alpha/9.                                     (W16)

The inequalities give e<=s0 alpha, W10, and K>=40/delta. W14 is less
than epsilon. Every normalized sine/cosine input needed by V is attained
on the phase torus, so both axis comparisons in V have this allowance
under the same rotor permutation. V fixes physical order and all twelve
shape coordinates within .000573. W13 fixes native phases within .0005
degrees and speeds within .0005 Hz (the actual bounds are much smaller).

**Theorem W6 (raw-record confinement).** Let the true hardware be anywhere
in R5, with |A_i|>=.1 and the finite truth speed test W8 using W16. From
the first K equally spaced samples at 20 Hz, with deterministic per-axis
noise <=eta, EVERY R5 hardware specification compatible within eta has
the same matched physical order and differs from the truth by less than
.000573 in each of its eighteen native coordinates.

An exact algebraic selector can choose a compatible R5 specification.
Use the algebraic clock and angle representation of R, Section 7: the
unknown clocks exp(2pi i N_i/20) lie on their injective native arcs,
integer sample powers are polynomial, and every positive Snell branch
is included in the lifted semialgebraic graph. R5 endpoints are rational
or algebraic. No competitor speed test or competitor wedge floor is
needed in this selector. The unknown truth guarantees nonemptiness.
For rational observations/allowance, complete real-algebraic decision and
selection returns a feasible point; computable inverse trigonometric
functions give native coordinates. Rounding them within .0004 leaves
error <.000973<.001. A rounded point is an accuracy output, not a promise
that its forward residual remains inside eta. QED.

The only machine-run part here is the exact symbolic/rational budget
checker. The selector, the enormous record, and a recovery experiment
were NOT executed. No practical runtime is asserted.

## 7. Evaluated constants and their meaning

The rational search returns

    q=3607, p=274, Q=3003436130752,
    K=35673370897500905885175133646872498637890643961472614399453.

Rounded for readability,

    delta approximately 3.6910e-42 Hz,
    eta approximately 8.3377e-69 per axis,
    normalized torus discrepancy <2.5e-46,
    phase error <8.645e-58 degrees,
    speed error <2.693e-117 Hz.

The exact rational constants, not these rounded displays, define the
theorem and are saved in the report. The speed condition has nonempty
and broad coverage: R9's deterministic volume estimate gives rejected
fraction <33delta Q^3=.0033 of the native speed cube. This is a statement
about the volume of an explicitly excluded set, not a probability of
recovery or a statistical guarantee. It supplies a family of speeds
satisfying a condition, not one nominated speed triple.

With the SAME line-match radius and error target, R13's rectangular-window
sufficient record budget is over 4*10^79 times larger. This compares two
proved sufficient budgets; it is not a lower bound on any optimal method.
The convolution window has changed the leakage requirement from
K proportional to 1/e to a support proportional to log(1/e), at fixed
line-separation radius. Linear phase confinement also improves the noise
dependence relative to R14.

However, W's remaining K is still unusable: at 20 Hz it corresponds to
roughly 5.65*10^49 years. The main remaining loss is the global spectral
matching and dense torus reconstruction, with integer relations of norm
up to about 3*10^12, not merely the old rectangular window. A proof of a
practical short-record inverse must exploit the finite-dimensional
nonlinear optical family more directly.

In particular, B's full-coefficient strategy cannot certify a cube with
L_q>K: the K-by-L_q sampling matrix then has a nontrivial nullspace.
At K=200 that strategy requires q<=2 since 7^3=343>200. The present
q=3607 is far outside this range. This is an obstruction to the dense
Fourier-coefficient proof strategy, NOT an impossibility theorem for
recovering eighteen nonlinear physical parameters from 200 measurements.

## 8. Reproduction and remaining work

    python experiments/p2_theory_2026_09_28/W_two_window_record.py

Report: experiments/results/p3_broad_2026_09_30/two_window_record.json.
The script checks the exact window variance, derivative constants,
matching allocations, both phase/record budgets, the large-sieve
condition, the torus allowance and native rounding margin. The proof
dependencies are A, B, R, S, T, U and V, with the changed steps proved
above. There is no uncomputed separation constant in W16.

Closed here: a concrete full eighteen-coordinate, deterministic,
finite-moving-record theorem on the broad R5 product family with no
nominal hardware and no initial estimate supplied.

Open: useful record length and noise allowance at K=200; efficient global
selection; extending the competitor class beyond R5; and Lean checking
of these new continuum and window proofs. The numerical values above
must remain attached to any claim about this theorem's sample/noise
requirements.

Subsequent necessary-condition result:
[X_short_record_obstruction.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/X_short_record_obstruction.md) constructs
fast, active, rationally independent systems satisfying W8 that defeat
.001 accuracy at K=200 and per-axis allowance 1e-6. Thus simply reusing
W's speed regime with a shorter record and larger allowance is impossible.
The positive theorem above retains its actual stated constants.
