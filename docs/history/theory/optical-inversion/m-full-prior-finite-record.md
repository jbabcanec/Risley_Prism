> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/M_full_prior_finite_record.md)

# M. Finite-record confinement against the full native prior

2026-09-29. Theorems with explicit constants. This is a new route using
L's uniformly continuous extensions and tensor Fejer polynomials. It
does not assume that a compatible candidate has a physical whole torus,
separated speeds, nonzero wedges, or a derivative floor. Those candidate
properties needed below are either unnecessary or proved from the record.

The conclusions are for arbitrarily long but explicitly bounded finite
records. N_native_accuracy.md chooses all constants for native accuracy
1/1000 and proves the truth regime is nonempty.

## 1. Constants and hypotheses

Use L's constants

    h=10^(-6), M=8000, C_A=20000000,
    tau(q)=40000000/sqrt(q+1), L_q=(2q+1)^2,
    f_s=20.

Fix a truth with |Ai|>=a0>0. Define

    aT=h^2 a0/2,
    a_c=aT/(4 C_A),
    s0=h^2 min(a0,a_c)/2,
    mu0=h^4 min(a0,a_c)/40.                         (M1)

For integer q>=2 assume only on the truth that

    dist(v.N,20 Z)>=delta
       for 0<|v|_1<=8q^2.                         (M2)

Set r=delta/(32q^2). Suppose truth and candidate are native and
physical at k/20, k=0,...,K-1, and each fits both observed axes within
eta. Their complex sample discrepancy is <=2sqrt(2)eta<3eta. Put

    e=3eta+2tau(q)+20 L_q M/(K r).                  (M3)

**Theorem M1.** If K>=2 and

    e<=min(mu0/4,s0/32),                           (M4)

then a permutation matches the candidate rotors to the truth, with

    |Ai'|>=a_c,
    sign(Ai')=sign(Ai),
    |Ni'-Ni|<=20 alpha/K,
    |ay_i'-ay_i|_radians<=4alpha,
    alpha=sqrt(2e/s0)<=1/4.                        (M5)

The matching is a matching of rotor labels, not yet physical chain
positions. G3 decides their chain positions after the torus comparison.

## 2. Proof of candidate separation and rotor matching

Center the time window at t_c=(K-1)/40. Its normalized exponential
kernel W_K(f) is real and obeys

    |W_K(f)|<=min(1,20/[2K dist(f,20Z)]).           (M6)

Replace each native response by its own degree-q Fejer polynomial.
L proves this changes each sample by at most tau(q), for the truth
and for every competitor. Each polynomial has L_q coefficients of
modulus at most M. Centering multiplies coefficients by phases but
does not change their absolute values.

First each truth generator Ni has a candidate line within r modulo
20. Otherwise average the difference of the polynomials against
that generator. Its coefficient is at least aT, whereas all other
lines contribute at most the leakage term in (M3), and the discrepancy
at most 3eta+2tau(q). This would give aT<=e, contrary to (M4).
The candidate line cannot be its zero line because dist(Ni,20Z)>=delta.
Choose integer rows m1,m2 in [-q,q]^2 with

    Ni=mi.N'+20zi+epsilon_i, |epsilon_i|<=r.         (M7)

The matrix U with rows mi is nonsingular. If its rows were dependent,
there would be a nonzero integer v, |v|_1<=2q, annihilating U.
Equation (M7) would give dist(v.N,20Z)<=2qr<delta, contradicting (M2).

The candidate lines themselves are now separated. In fact for every
nonzero d in [-2q,2q]^2,

    dist(d.N',20Z)>=delta_c=delta/(8q^2)=4r.        (M8)

If not, multiply (M7) by v=d adj(U). This is a nonzero integer vector
with |v|_1<=8q^2, and |det(U)|<=2q^2. Its truth frequency would have
distance at most 2q^2 delta_c+8q^2 r=delta/2, a contradiction.

Thus the line within r of each truth generator is unique. Averaging
again leaves just this matched coefficient times W_K, plus an error
<=e: the other candidate lines are at least 3r away, and the other
truth lines at least delta away. Its modulus is therefore at least
aT-e>=aT/4. Each column of U has a nonzero entry. L(10), which applies
to the filtered coefficients too, gives |Aj'|>=aT/(4C_A)=a_c for
both candidate wedges. This step gives a wedge floor independent of
the number of retained Fourier lines.

Now both sets of filtered generators have amplitude at least s0 and
each has the dominance gap at least mu0. The same averaging argument
in the reverse direction gives an integer matrix V, with rows in
[-q,q]^2, for which N'=V N modulo 20 with errors at most r. Compose
with (M7). Each row of I-UV has integer length at most 1+4q^2<=8q^2,
and its frequency is within (2q+1)r<delta of 20Z. Consequently

    UV=I.                                         (M9)

It remains to exclude nontrivial integer changes of generators.
Let row i of U be m and suppose it is not a positive unit vector.
Since (UV)_ii=1, choose j with U_ij V_ji!=0. Row j of V cannot equal
e_i, since that would give e_i U=e_j and force m=e_j. Write A_i for
the modulus of truth generator i and B_j for that of candidate
generator j in this paragraph only. Dominance and the two matched
line comparisons give

    A_i<=B_j-mu0+e,
    B_j<=A_i-mu0+e.

Their sum is impossible under (M4). This also excludes negative unit
rows, since L's gap includes -e_i. Thus U is a positive permutation
matrix and so is V. Relabel the candidate accordingly. Native speeds
are in [-3.5,3.5], so the remaining matched differences within r modulo
20 are ordinary differences. (M2) implies delta<=10 and hence r<1.

## 3. Refined speeds and phases

Let c,d be the two centered coefficients of matched generators and
Delta=N_i'-N_i. The two averaging equations give

    |c-W_K(Delta)d|<=e, |d-W_K(Delta)c|<=e.          (M10)

Writing a=|c|, b=|d| and w=|W_K(Delta)|, combine
a<=wb+e and b<=wa+e to obtain
(1-w)a<=e and (1-w)b<=e. Since a,b>=s0 and e<=s0/32,
w>1/2. Equation (M6) implies |Delta|<20/K; on that interval the
centered kernel is nonnegative. Averaging 1-cos over the centered
samples and using 1-cos(x)>=2x^2/pi^2 for |x|<=pi gives

    1-W_K(Delta)>=(2/3)(K^2-1)(Delta/20)^2.

This proves |Delta|<=20 sqrt(2e/s0)/K. Also (M10) gives |c-d|<=2e.
The centered arguments differ on the circle by at most 4e/s0.
Removing the time-center phases adds at most pi alpha, giving a
total initial argument error <=2alpha^2+pi alpha<4alpha.

By L the intrinsic generator coefficient is real with sign Ai.
Changing that sign would add pi to its phase. The native phase
interval [-pi/10,pi/10] is too short to permit opposite signs with
argument error <=1: the possible arcs are separated by 4pi/5.
Thus wedge signs agree, and the circular phase error is the ordinary
native phase error. This proves Theorem M1.

## 4. Uniform torus comparison without a tail-error loop

Fix integers 1<=q0<=q1/2<=q2/2. The three degrees have different
roles: q2 identifies rotors, q1 bounds coefficient differences, and
q0 reconstructs the whole function. Impose (M2) with q=q2 and
assume M1 applies at q2, with alpha<=b<=1/4.

**Theorem M2.** If K>=40/delta, after the matching of M1 the intrinsic
torus extensions obey

    ||Z-Z'||_infinity <= eps_T,
    eps_T=2tau(q0)
       +8 sqrt(L_q0)[3eta+2tau(q1)+16 q1 L_q1 M b]
       +8 q0 L_q0 M b.                            (M11)

Proof. At cutoff q1 compare the two polynomial records using the
truth frequencies. A candidate frequency m.N' differs by at most
|m|_1 20b/K; its exponential changes by at most 2pi |m|_1 b
over the sample window. Summing coefficient bounds gives the term
16 q1 L_q1 M b. The sample discrepancy is therefore at most
3eta+2tau(q1)+16 q1 L_q1 M b.

The truth frequency matrix has minimum singular value at least
sqrt(K-20/delta)>=sqrt(K/2), by B's large-sieve theorem. Its q1
frequency differences satisfy (M2), since 4q1<=8q2^2. The two
vectors of coefficients including initial phases hence differ in
Euclidean norm by at most twice that sample discrepancy.

For |m|_infinity<=q0, the q1 Fejer weight is at least 1/4. Convert
the coefficients to q0 weights and use Cauchy-Schwarz, which costs
4sqrt(L_q0). Removing the matched initial phases costs at most
8q0 L_q0 M b, by |ay_i-ay_i'|<=4b. Finally each discarded q0
tail is at most tau(q0). This proves (M11). QED.

In particular this controls both real axis functions on the full
normalized tilt square. Around the flat state these extensions equal
the ordinary physical analytic functions of every native candidate.

## 5. A fully explicit budget for any desired torus accuracy

Let eps>0 and 0<t<=1 be prescribed. The following finite choices ensure
eps_T<=eps, phase errors in degrees <=t, and speed errors <=t:

1. Choose q0>=1 with tau(q0)<=eps/8.
2. Choose q1>=2q0 with tau(q1)<=eps/(128sqrt(L_q0)).
3. Set

       b=min(1/4,t/240,
             eps/[512sqrt(L_q0) q1 L_q1 M],
             eps/[32 q0 L_q0 M]),
       d_e=min(s0 b^2/2,mu0/4).

4. Choose q2>=q1 with tau(q2)<=d_e/6.
5. Declare the truth separation (M2) at q2, put r=delta/(32q2^2),
   and set

       eta0=(1/2)min(d_e/9,eps/[192sqrt(L_q0)]),
       K0=ceil max(2,40/delta,60 L_q2 M/(r d_e)).     (M12)

Every K>=K0 and 0<=eta<=eta0 satisfies (M3)<=d_e, so alpha<=b.
The five contributions in (M11) are bounded respectively by
eps/4, eps/8, eps/8, eps/4, eps/4. The extra factor 1/2 in eta0
leaves room at the noise endpoints. For a specified tail target z,
one may choose q=max(q_min,ceil((40000000/z)^2)); this makes every
degree above explicit without an existence search over frequencies.

These choices are acyclic: q0, then q1, then b and d_e, then q2,
then a declared nonresonance delta, then K0 and eta0. The very fine
rotor polynomial is never used in the torus norm conversion. Thus its
number of lines does not multiply its own approximation error there.
All cutoffs and thresholds are finite and strictly positive when
a0,eps,t,delta are positive.
