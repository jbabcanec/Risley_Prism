> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/K_joint_rotor_coefficients.md)

# K. A conditional joint rotor/coefficient refinement with explicit constants

2026-09-29. This proves a local refinement theorem. It removes the
separate finite-window leakage term from the **local error formula**,
leaving measurement error and the true Fourier truncation tail. It does
not prove that A/B enter its contraction ball at K=200. Its constants
are deliberately coarse and may be unusably small.

## 1. A confluent sampling-matrix bound

Let L distinct frequencies f_j modulo f_s have circular separation
delta>0. Put z_j=exp(2 pi i f_j/f_s) and

    E_kj=z_j^k, t_k=k/f_s,
    H=[E, diag(t_k)E], k=0,...,K-1.

Require K>=2L. Define

    s=2 sin(pi delta/f_s),
    B_H^2=2 L^2 + L(2L-1)(2L)(4L-1)/(6 f_s^2),
    gamma=f_s^(-L) s^[2L(L-1)] / B_H^(2L-1).           (K1)

### Lemma K1

    sigma_min(H)>=gamma>0.

Proof. Take the first 2L rows. In the ordinary Vandermonde determinant
put pairs of nodes z_j,z_j+epsilon_j, subtract each first column from
its companion, divide by epsilon_j, and let epsilon_j tend to zero.
The resulting columns are z_j^k,k z_j^(k-1), and their determinant
has modulus product_{i<j}|z_i-z_j|^4. Multiplying the derivative columns
by z_j/f_s gives exactly the two columns of H for that frequency.
Thus the square submatrix has determinant modulus

    f_s^(-L) product_{i<j}|z_i-z_j|^4
       >= f_s^(-L) s^[2L(L-1)].

Its squared Frobenius norm is B_H^2. Every singular value is at most
B_H, so the product formula bounds its smallest singular value below
by (K1). Adding rows only adds a positive semidefinite Gram matrix.
This proves the claim for K rows. QED.

For an entirely rational lower bound use s>=4delta/f_s, by concavity
of sine on [0,pi/2]. The number gamma need not be evaluated in ordinary
floating point. No conjectural confluent large-sieve inequality is used.

## 2. The actual lattice parameterization

Let Lambda={m in Z^P:|m|_1<=q}, L=|Lambda|, and consider

    G(N,c)_k=sum_{m in Lambda} c_m exp(2 pi i (m.N)t_k).

Coefficients c are complex and frequencies N real. Use the real parameter
norm ||(delta N,delta c)||^2=|delta N|_2^2+|delta c|_2^2, identifying
complex coefficients with their real and imaginary components. Samples
use the usual complex Euclidean norm, also identified with a real norm.

At a given center x0=(N0,c0), suppose its L line frequencies are
delta-separated and its generator coefficients satisfy

    |c0_ei|>=a0>0 for i=1,...,P.

Its real Jacobian J0 has smallest singular value at least

    sigma0=gamma min(1,2 pi a0)>0.                      (K2)

Proof. For any parameter increment (h,v),

    DG[h,v]=E v+diag(t)E b,
    b_m=2 pi i c_m(m.h).

The generator terms alone give |b|_2>=2 pi a0 |h|_2. Apply Lemma K1
to the complex vector (v,b); this is also a bound on the restricted
real Jacobian. QED.

This is a derivative bound for joint frequencies and coefficients,
not just a singular-value bound at fixed frequencies.

## 3. Explicit second derivative and contraction radius

Put T=(K-1)/f_s, C0=|c0|_2, and

    M2=sqrt(KL)[4 pi T q+(2 pi T q)^2(C0+1)],
    rho=min(1,sigma0/(2M2)).                            (K3)

For q>=1 and K>=2L, M2>0. In the radius-one ball about x0 the real
second derivative of G has operator norm at most M2.

Proof. At each row, a mixed second derivative in directions (h,v),(k,w)
is the sum over m of

    E_km{2 pi i t_k[(m.h)w_m+(m.k)v_m]
                -(2 pi t_k)^2 c_m(m.h)(m.k)}.

Use |m.h|<=q|h|_2, sum|v_m|<=sqrt(L)|v|_2 and |c|_2<=C0+1, then
take the row Euclidean norm. The coefficient 4 pi T q is a conservative
bound for the two mixed terms. This proves (K3). QED.

Let P0 be the real left pseudoinverse J0^dagger, so P0 J0=I and
||P0||<=1/sigma0. On the closed ball B_rho(x0),

    ||I-P0 DG(x)|| <= ||P0|| M2 rho <=1/2.             (K4)

The ball is a real convex parameter ball; no physical optical branch is
being assumed for arbitrary trigonometric coefficient vectors in it.

### Theorem K2 (finite-error joint refinement)

Suppose some true truncated parameter x*=(N*,c*) belongs to B_rho(x0),
and y=G(x*)+r+e with

    |r+e|_2 <= epsilon=sqrt(K)[tau(q)+sqrt(2)eta].

The projected fixed-Jacobian iteration

    x_(j+1)=projection_Brho[x_j+P0(y-G(x_j))]             (K5)

is a contraction with constant at most 1/2. Its limit xhat obeys

    |xhat-x*|_2 <= 2epsilon/sigma0.                      (K6)

A finite iterate has an additional error at most 2rho*2^(-j).
The conclusion holds simultaneously for every compatible truncated
parameter in that same ball.

Proof. Integrate (K4) along line segments in the ball. Euclidean
projection onto a closed ball is nonexpansive, so (K5) has the claimed
contraction factor and maps the ball to itself. For the noise-free
data G(x*) the point x* is fixed. Perturbing the data changes one
iteration by at most epsilon/sigma0. The fixed-point error therefore
satisfies d<=d/2+epsilon/sigma0, giving (K6). The contraction bound
also proves the finite-iteration remainder. QED.

This does not assert that the returned coefficients are those of a
physical optical system. Their role is to estimate the true spectrum.
It is not a statistical least-squares argument and makes no assertion
of global convergence.

## 4. Phases, torus error, and the unresolved entry condition

Let e_joint=2epsilon/sigma0 plus any finite-iteration error. If the
true generator magnitude is at least a_min and e_joint<a_min, its
coefficient phase is recovered to

    dphi=arcsin(e_joint/a_min),

using A's matched wedge sign. The coefficients here are referred to
time zero, so this readout has no additional window-center speed term.
The reconstructed torus function has error at most

    sqrt(L)e_joint+tau(q)+S_1 dphi.                     (K7)

This follows by comparing the fitted coefficients in the phase-referred
Fourier sum and charging the phase shift with S_1. All speed coordinates
also have error at most e_joint. The tail tau is still present at zero
measurement allowance; no claim of a zero tail is made.

To apply this theorem to all compatible optical systems one must prove
from A/B and common class constants that **all** their matched truncated
parameters lie in the same B_rho(x0). A computable sufficient entry
condition is sqrt(P r_N^2+e_c^2)<=rho, where r_N and e_c are simultaneous
speed and coefficient bounds about the chosen center. Such an entry
inequality has not been proved for the intended record.

There is also a sample-count restriction: this particular confluent
bound uses K>=2L. At P=2,K=200 it allows q<=6, not q=9. The actual
lattice Jacobian has fewer columns than the unconstrained confluent
matrix and may admit better bounds, but that requires another proof.
The determinant bound can be extremely small. It establishes a finite,
explicit conditional route, not a useful noise tolerance or completion
of the full-prior assembly.
