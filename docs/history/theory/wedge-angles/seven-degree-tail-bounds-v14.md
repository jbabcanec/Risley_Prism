> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_TAIL_BOUNDS_V14_2026_09_27.md)

# Seven-degree spectral energy and a finite-record low-order obstruction

September 27, 2026. New v14 work; frozen v1-v13, the paper and living
logs remain unchanged. Only free symbolic identities, exact scalar
coefficient/envelope arithmetic and explicitly nonoptical controls are
used. No optical point, observation, record, derivative box, expression
evaluation, forward call or contractor is instantiated or executed.

There are two results. First, actual seven-degree derivative positivity
gives a joint spectral-energy bound conditioned on the three generator
magnitudes. Second, a symbolic native subfamily proves that a uniform
total-order-four approximation error below 1e-5 is IMPOSSIBLE, including
on the exact 200-sample record. The second result changes the proposed
remainder target: tightening an upper bound cannot establish that false
uniform approximation claim. It does not obstruct higher-order,
amplitude-adaptive, nonpolynomial or alias-adapted models, nor establish an
inverse ambiguity.

## 1. What is already known

GLOBAL_HARDWARE_TAIL_2026_09_22 proves useful uniform physical Taylor
remainders over full hardware ranges for small wedge sines1/80 and1/40.
That optical Taylor routine is not run here. TARGETED_FINITE_SCAN_READOUT
_2026_09_22, Sections4a and12, already proves the joint shifted-torus
Parseval ellipsoid/kernel and a local physical complex domain. The v13
SEVEN_DEGREE_COMPLEX_STRIP extends explicit holomorphy to the complete
seven-degree torus, but its rho1/128,M2000 tail majorant is enormous.
Simply replacing its coefficient sum by a square sum would reuse the old
Parseval argument, not supply the addition below.

The frozen original-model response bounds used here are

    m=3*d/400 < partial_j H_X, partial_j H_Y < L_j=d*U_j,
    U=(49,44,56),                                         (1)

on the entire independent effective-sine cube |s_j|<=1/8. All real native
glass, beam, geometry and source ranges remain in (1). The v13 generator
gap already uses linear subtraction and monotonicity to compare individual
coefficients. The new energy inequality retains a common generator in
Parseval before bounding the remaining modes.

## 2. A generator-conditioned joint Sobolev constraint

Let A_j=sin(ax_j), a_j=|A_j|, and use the original paired torus response

    Z(gamma)=H_X(A*cos(gamma))+i*H_Y(A*sin(gamma)).

Write zeta_l for its exponential Fourier coefficients under normalized
three-torus measure. Let g_j=|zeta_(+e_j)|. Native phase offsets multiply
coefficients by unit complex factors and do not change the following
quantities. The frozen first-mode identity gives

    m*a_j <= g_j <= L_j*a_j.

For every j,

    sum_(l != +e_j) l_j^2*|zeta_l|^2
      <= (g_j-m*a_j)*(L_j*a_j-g_j) = V_j.                 (2)

Proof: at each real torus point, put f_X=partial_j H_X and
f_Y=partial_j H_Y at their respective original cosine/sine arguments.
Their reality makes the paired derivative norm exactly

    |partial_gamma_j Z|^2
       =A_j^2*(sin^2(gamma_j)*f_X^2+cos^2(gamma_j)*f_Y^2).

The scalar sector identity

    (m+L_j)*f-m*L_j-f^2=(f-m)*(L_j-f)>=0

applies to BOTH terms. Integration by parts gives

    g_j/a_j = <sin^2(gamma_j)*f_X+cos^2(gamma_j)*f_Y>

when a_j>0; the sign of the unshifted generator is the sign of A_j.
The two weights have total mean one. Thus Parseval bounds the total
j-derivative energy by (m+L_j)*a_j*g_j-m*L_j*a_j^2. Subtract the exact
generator contribution g_j^2 and factor the result to obtain (2).
If A_j=0, the response is independent of gamma_j and every term in (2)
is zero; no division is needed. QED.

Summing (2) gives

    sum_(l not in {0,e1,e2,e3}) |l|_2^2*|zeta_l|^2
      <= V1+V2+V3.                                      (3)

This is one coupled constraint, not a collection of independent magnitude
intervals. A certified enclosure of the generator magnitudes may improve
it, but an FFT peak is not thereby certified as a generator. Without such
information, maximizing the concave right side gives the coarser bound

    V1+V2+V3 <= (d^2/4)*sum_j a_j^2*(U_j-3/400)^2
               <= 1195322427/1024.                       (4)

The last number uses only d<=200 and a_j<=1/8. Generic unequal linear
axis slopes at the sector endpoints attain the scalar variance identity,
so improving its algebraic form requires more than that sector premise.
This sharpness example is not an optical system.

For total-order-K Fourier truncation, K>=1, set N=K+1=3q+r,
0<=r<3, and nu_K=(3-r)q^2+r(q+1)^2. The integer-square balancing
argument gives |l|_2^2>=nu_K whenever |l|_1>K. Consequently

    ||R_K||_(L2(torus)) <= sqrt((V1+V2+V3)/nu_K).          (5)

At K3 and K6 the coarse bounds in (4) give respectively442 and263 as
strict upper bounds. For an odd projection, the first omitted order after
K3 is5, so nu=9 and the corresponding cap is361. These are already far
smaller than the v13 coefficient-sum bound, but they are NOT finite-record
error allowances and are not claimed useful small-noise bounds.

Point evaluation is not bounded on H1 of the three-torus. For example,
the generic trigonometric polynomial

    Q_t(theta)=t^(-5)*sum_(m in {t^2,...,2*t^2-1}^3) exp(i*m.theta)

has squared torus L2 norm t^(-4), derivative energy at most12, and
Q_t(0)=t. Thus even energy tending to zero does not give a sampled-value
bound. This family is not optical and does not have one uniform complex
strip norm. Its role is only to forbid silently using (5) as record RMS.
Additional pointwise information, a verified sampling inequality or the
already known joint strip constraint is required for that transfer.

## 3. An exact original-model subfamily

To disprove a uniform approximation claim for the full native seven-degree
class, it suffices to exhibit a native subfamily. Here the first two wedges
are zero and the last wedge has magnitude7 degrees. Both beams are normal.
All three glass indices, both source positions, the common gap and final
distance remain free throughout their native ranges. Zero wedges and speed
collisions are permitted by the full18 target. These are hypotheses of a
counterexample FAMILY, not assumptions imposed on a solver or on all data.

Write n=n3, d=d_W and s for the last effective face sine. The first two
flat prisms leave the entering sine zero and position p unchanged. In the
last prism the original positive branch gives exactly

    c=sqrt(1-s^2), R=sqrt(1-n^2*s^2),
    b=s*(n*c-R), v=n*s^2+R*c,
    M(s)=R/(c*v),
    F(s;p)=p*M(s)+d*T_n(s),
    T_n(s)=b/v=tan(arcsin(n*s)-arcsin(s)).                (6)

Every quantity in (6) remains symbolic. M is even and T_n is odd. At
|s|<=sin7<1/8 and n<29/16, n|s|<29/128<1/2. The positive branches and
the displayed series therefore agree with the original trace; the arcsine
difference at the positive endpoint is less than pi/6, inside the tangent
series' radius. No optical value or observation is evaluated.

Write T_n(s)=sum_(r odd>=1) c_r(n)*s^r. All c_r(n)>0 for n>1.
Indeed arcsin(n*s)-arcsin(s) has positive odd coefficients, and the
tangent series has positive odd coefficients, as also follows inductively
from tan'=1+tan^2. Their convergent composition has positive coefficients.
The needed coefficients are

    a1=n-1, a3=(n^3-1)/6,
    a5=3*(n^5-1)/40, a7=5*(n^7-1)/112,
    c5=a5+a1^2*a3+(2/15)*a1^5,
    c7=a7+a1^2*a5+a1*a3^2+(2/3)*a1^4*a3+(17/315)*a1^7. (7)

Each expression increases with n>=1. At the rational lower native bound,
c5(13/10)=177399/800000. Elementary sine inequalities using3<pi<22/7
give

    A=sin7 >7/60-(11/90)^3/6 >1/9.                       (8)

Sources have not been set to zero: their even term in (6) will cancel in
the odd dual functional below.

The circular paired odd response has a +5e3 Fourier coefficient at least
d*c5*A^5/16 and a -7e3 coefficient at least d*c7*A^7/64. The signs are
important: its selection rule is sum(l)=1 mod4. The real cosine
coefficients at orders5 and7 have those same lower bounds. All higher odd
powers contribute nonnegatively to the selected coefficients, so there
is no unproved cancellation assumption. Arbitrary source-even terms do
not enter either coefficient.

## 4. A finite-grid dual that forbids uniformly tiny low-order tails

Let q be an odd positive integer and choose the native collision tuple
N1=N2=N3=10/q Hz with zero phases. For q=5 and7 these speeds are inside
the native range. On the exact clock t_k=k/20,

    gamma_j(k)=pi*k/q.

Let L be a multiple of2q with L<=200 and define the ANALYTICAL functional
on a symbolic sequence f by

    Lambda_q(f)=(1/L)*sum_(k=0..L-1) (-1)^k*f_k.         (9)

No optical entries f_k are generated. The roots-of-unity sum proves

    Lambda_q(exp(i*r*pi*k/q)) = 1 if r=q mod2q, else0.   (10)

Any three-torus trigonometric polynomial of TOTAL order<=q-1 restricts
at this same generator tuple to frequencies r=sum(l_j) with |r|<=q-1.
It is therefore annihilated by (9), regardless of its coefficients.
Every even source term in (6) is also annihilated by pairing k withk+q.
Binomial expansion gives

    Lambda_q(cos^p(pi*k/q))
      =2^(-p)*sum_(h: p-2h=q mod2q) choose(p,h)>=0,
    Lambda_q(cos^q)=2^(1-q).                            (11)

Uniform convergence and positivity of (7) now give, for the original
symbolic X response in the native subfamily,

    |Lambda_q(F_X)| >= B_q=d*c_q(n)*A^q/2^(q-1).        (12)

For negative last wedge the sign reverses and the absolute inequality is
unchanged. Since the weights have l1 norm1 and squared l2 norm1/L, EVERY
such low-order approximant P satisfies

    ||F_X-P||_(sup over200) >= B_q,
    ||F_X-P||_(RMS over200) >= sqrt(L/200)*B_q.           (13)

The unused samples when L<200 are retained in the RMS norm. This is a
finite-record theorem proved through free root-of-unity and coefficient
identities, not a sampled optical experiment.

For q=5 choose N=(2,2,2) Hz and L=200. All native n3 and d satisfy

    B5 > 50*(177399/800000)*(1/9)^5/16
       =19711/1679616000 >1/100000.                     (14)

Thus a uniform error<=1e-5 for total-order3 or4 is impossible in BOTH
per-axis RMS and sup norms on the actual200 clock, even when arbitrary
approximating coefficients are allowed. This applies a fortiori to the
corresponding Fourier truncation or polynomial surrogate at the true
physical generators.

This does NOT exclude a finite exponential model with DIFFERENT free
nodes/generators, an alias-adapted support, or another physical tuple.
Higher harmonics in this collision family alias on the finite grid; a
method allowed to change its approximation class can exploit that fact.
The theorem invalidates the proposed uniform LOW-ORDER REMAINDER premise,
not blind recovery, the full18 model, or all finite spectral methods.

## 5. Degree six: a smaller obstruction, not a rejection of1e-5 accuracy

For q=7 use the native tuple N=(10/7,10/7,10/7) Hz and L=196. The source
and omitted last four sample contributions are handled exactly as above.
Consider the nonempty native subfamily

    1799/1000 <= n3 <= native_binary_1.8, 199<=d<=200.

All other unused glass, gap and source ranges remain unrestricted. A
short exact Machin inequality certifies A>609/5000: the identity
pi=16*atan(1/5)-4*atan(1/239) and t-t^3/3<atan(t)<t give

    pi>281476/89625,
    sin7>7*(281476/89625)/180-(11/90)^3/6
         =636797023/5226930000 >609/5000.

The Machin identity itself follows by the rational tangent addition law
with the angle in(0,pi/2); no numerical trigonometric evaluation is used.
Substituting only rational LOWER ENVELOPE endpoints into (7),(12) proves

    B7 >199*c7(1799/1000)*(609/5000)^7/64 >1/190000,
    sqrt(49/50)*B7 >1/200000.                            (15)

Hence total-order<=6 cannot have a uniform per-axis RMS error<=5e-6 on
the full native seven-degree class. Equation(15) does not rule out1e-5
accuracy for degree six. In particular the73-label circular degree-six
strategy remains possible if its OTHER premises and a suitable upper
remainder bound can be proved. The +5/-7 orientation and finite sampling
aliases are retained; no amplitude floor for arbitrary weak wedges is
asserted.

## 6. Consequence for the proposed necessary tests

The new source-conditioned energy constraints (2)-(5) can restrict a
certified coefficient/catalog family, but do not by themselves supply
pointwise or finite-record errors. The exact finite200 lower bounds
(14)-(15) explain why a globally tiny order3/4 upper remainder is the
wrong target at seven degrees. Larger or adaptive support, higher-order
physical approximations, direct source constraints, or a rigorously
different approximation class remain legitimate options.

No optical tail upper bound of useful small-noise size, actual observed
exclusion, catalog extraction, inverse ambiguity or full18 recovery has
been established by this note. The restrictions used in the lower-bound
families are counterexample witnesses only; they do not narrow the
original full18 objective or delete any prior branch.

Control: `experiments/seven_degree_tail_bounds_v14_2026_09_27.py`.
Report: `experiments/results/universal_attack_2026_09_27/seven_degree_tail_bounds_v14.json`.
