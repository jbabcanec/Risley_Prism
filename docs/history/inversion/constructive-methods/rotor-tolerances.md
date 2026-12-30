> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ROTOR_TOLERANCES_2026_09_22.md)

# Explicit finite-record rotor and projection bounds

These are deterministic bounds for the ideal native schedule
\(t_k=k/20\), \(0\leq k<200\), at the quartic frequency witness
\(N_*=(3.1,1.2,0.1)\) Hz. They quantify the spectral/projection part of
the constructive moving-scan argument. They do not prove that the Prony
initializer reaches the stated neighborhood, bound the optical Taylor tail,
or certify a finite-wedge optical recovery.

The implementation is
`risley_lattice/constructive_rotor_tolerances.py`; the bounded control is
`experiments/constructive_rotor_tolerances_control.py`. The certificate uses
exact Python integer/rational arithmetic, including trigonometric
enclosures. Floating-point SVD/eigenvalue calculations in the control are
separate consistency checks and contribute no premises to the bounds.

## 1. A speed box with a bounded sampling condition number

Let \(\mathcal L_4=\{m\in\mathbb Z^3:\lVert m\rVert_1\leq4\}\),
\(K=200\), and \(\tau_k=t_k-199/40\). Define

\[
 V(N)_{km}=K^{-1/2}\exp(2\pi i\tau_k m\cdot N).
\]

Exact integer enumeration gives

\[
 |\mathcal L_4|=129,\qquad
 \sum_{m\in\mathcal L_4}mm^T=276I_3.
\]

The 129 integers \(31m_1+12m_2+m_3\) are distinct modulo 200.
Thus \(V(N_*)^*V(N_*)=I\). This is exact DFT orthogonality, with no
numerical rank test. Also

\[
 K^{-1}\sum_k\tau_k^2=\frac{39999}{4800},\qquad
 K^{-1}\sum_k\tau_k^4=
 \frac{39999\,119993}{240\,160000}.
\]

For \(\delta N=N-N_*\), the global inequality
\(|e^{ix}-e^{iy}|\leq|x-y|\) gives

\[
 \begin{aligned}
 \lVert V(N)-V(N_*)\rVert_2^2
 &\leq\lVert V(N)-V(N_*)\rVert_F^2\\
 &\leq(2\pi)^2\frac{39999}{4800}\,276\lVert\delta N\rVert_2^2.
 \end{aligned}
\]

Consequently, for \(\lVert\delta N\rVert_\infty\leq r\),

\[
 \lVert V(N)-V(N_*)\rVert_2\leq522r=:b.
\]

The strict inequality needed for the rounded constant 522 is verified by
an exact rational upper bound on \(\pi\). Singular-value perturbation now
gives, whenever \(b<1\),

\[
 1-b\leq\sigma_{\min}(V(N))\leq\sigma_{\max}(V(N))\leq1+b,
 \qquad \kappa_2(V(N))\leq\frac{1+b}{1-b}.
\]

In particular, throughout the componentwise speed box of radius
\(r=1/2000=0.0005\) Hz,

\[
 \sigma_{\min}\geq\frac{739}{1000},\qquad
 \sigma_{\max}\leq\frac{1261}{1000},\qquad
 \kappa_2\leq\frac{1261}{739}<1.707.
\]

The radius \(1/1566\) Hz gives the slightly larger box with
\(\kappa_2\leq2\). These are sufficient radii from an operator bound,
not maximal admissible speed errors.

## 2. The same bound covers the 35-column polynomial projection

Let \(a\in\mathbb N^3\), \(|a|\leq4\), and let \(s(a)\) count its
nonzero entries. For either axis, use the normalized tensor-Chebyshev
columns

\[
 E(N,\phi)_{ka}=K^{-1/2}2^{s(a)/2}
       \prod_{j=1}^3 T_{a_j}(u_j(t_k)),
\]

where \(u_j=\cos(2\pi N_jt+\phi_j)\) on the first axis and
\(u_j=\sin(2\pi N_jt+\phi_j)\) on the second. The sine case is a phase
shift of the cosine case.

Each column has exactly \(2^{s(a)}\) Fourier coefficients of magnitude
\(2^{-s(a)/2}\). Different \(a\)'s have disjoint signed-label supports.
Therefore

\[
 E(N,\phi)=V(N)B(\psi),\qquad B(\psi)^*B(\psi)=I_{35},
 \qquad\psi=\phi+2\pi(199/40)N.
\]

It follows that all the singular-value bounds in section 1 also hold for
\(E\), for arbitrary phases. For this comparison, hold the *current*
\(B(\psi)\) fixed and compare \(V(N)B(\psi)\) with
\(V(N_*)B(\psi)\); the latter is orthonormal for every \(\psi\).
No bound on phase error is needed for this rank/conditioning conclusion.

## 3. Bounded native noise, optical remainder, and rotor mismatch

Here use the unnormalized design \(\sqrt K E\), and write the true
per-axis trace as

\[
 y=\sqrt K E(N,\phi)d+R+e,
 \qquad\lVert R\rVert_\infty\leq\rho,
 \qquad\lVert e\rVert_\infty\leq\eta.
\]

The entries of \(d\) multiply the normalized Chebyshev functions
\(2^{s(a)/2}\prod T_{a_j}\). Fit all 35 columns by ordinary unregularized
least squares at estimated rotors \((\widehat N,\widehat\phi)\).
Suppose their distance to the witness is at most \(\widehat r\), and put
\(\gamma=1-522\widehat r>0\).

Let \(\delta\psi\) denote phase error at the midpoint of the scan.
The same exact label-moment calculation, using \(\sum_k\tau_k=0\), gives
the global mismatch bound

\[
 \lVert E(N,\phi)-E(\widehat N,\widehat\phi)\rVert_2^2
 \leq276\left(\lVert\delta\psi\rVert_2^2
 +(2\pi)^2\frac{39999}{4800}\lVert\delta N\rVert_2^2\right)=:h^2.
\]

The constant column does not change. If
\(D\geq\lVert d_{\mathrm{nonconstant}}\rVert_2\), then

\[
 \boxed{\quad
 \lVert\widehat d-d\rVert_2
 \leq\frac{\eta+\rho+hD}{\gamma}.
 \quad}
\]

This is a finite deterministic inequality, not a derivative approximation.
For componentwise speed and midpoint phase error bounds \(r_e,p_e\),
one may use

\[
 h\leq\sqrt{828\left(p_e^2+(2\pi)^2\frac{39999}{4800}r_e^2\right)}.
\]

An origin-phase error bound \(p_0\) in radians converts to
\(p_e\leq p_0+2\pi(199/40)r_e\). Keeping this midpoint conversion is
necessary; a phase error at time zero cannot simply be reused as a midpoint
phase error when frequencies differ.

There is also a data-derived bound for \(D\). If \(Q\) removes the sample
mean and the *true* speed box has lower singular bound \(\gamma_*\), then

\[
 D\leq\frac{\lVert Qy\rVert_2/\sqrt K+\eta+\rho}{\gamma_*}.
\]

To see this, minimize over the constant design coefficient; the full-design
singular bound implies \(\lVert QE_{\rm nonconstant}v\rVert_2
\geq\gamma_*\lVert v\rVert_2\).

For conversion to ordinary monomial coefficients in \(u\), the exact
squared row norms are: constant 25; each linear term 28; each pure
quadratic 168; each mixed quadratic 84; each pure cubic 32; each
\(u_i^2u_j\), \(i\ne j\), 16; and \(u_1u_2u_3\), 8. Thus the
corresponding coefficient error is at most the square root of that integer
times \((\eta+\rho+hD)/\gamma\).

For example, with matched rotors inside the \(0.0005\) Hz box, a total
per-axis trace discrepancy of \(10^{-6}\) gives pure-cubic coefficient
error below \(7.655\times10^{-6}\), and pure-quadratic coefficient error
below \(1.754\times10^{-5}\). These are coefficient errors, not hardware
parameter errors; the physical inverse introduces additional amplification.

All \(\eta,\rho,r_e,p_e,D\) are supplied/proved obligations. In particular,
a small fitted residual does not establish \(r_e\) or a valid optical-tail
bound. Clock quantization, forward-model evaluation error, and coefficient
solve error must enter a total hard discrepancy allowance if this result is
used outside exact real arithmetic. The code does not silently set those
contributions to zero.

## 4. A positive projected frequency Gram with all 129 nuisance lines

Consider the three leading unit-mainline derivative columns

\[
 W_i=(I-P_V)\frac{2\pi i\tau_k}{\sqrt K}
       e^{2\pi iN_it_k},\qquad G=W^*W,
\]

where \(P_V\) projects onto the full 129-column lattice. These are the
leading normal-beam frequency columns in the small-wedge expansion.
They are not the complete finite-wedge frequency Jacobian for arbitrary
unspecified harmonic amplitudes.

At the witness, the DFT projector makes \(G\) a finite sum over the 71
unused bins \(b\). For a fundamental bin \(f_i\in\{31,12,1\}\),

\[
 d_{bi}= -\frac{2\pi i/20}{1-e^{2\pi i(f_i-b)/200}}
       =\frac\pi{20}\cot\frac{\pi(f_i-b)}{200}-i\frac\pi{20},
 \qquad G_{ij}=\sum_{b\notin\mathcal B}\overline{d_{bi}}d_{bj}.
\]

This formula follows from
\(\sum_{k=0}^{K-1}kz^k=-K/(1-z)\) when \(z^K=1\) and \(z\ne1\).
The implementation encloses \(\pi\) using Machin's identity
\(\pi=16\arctan(1/5)-4\arctan(1/239)\), rational alternating series,
and sine/cosine Taylor polynomials with Lagrange remainders. All arithmetic
rounds outwards on a rational dyadic grid using exact integer division.
No floating-point trigonometric error assumption is required.

The three leading principal minors of \(G-(83/125)I\) are strictly
positive by exact interval evaluation. Their approximate values are
12.89685, 113.14066, and 0.12588618; the saved rational endpoints, rather
than these rounded values, are the certificate. Sylvester's criterion gives

\[
 \boxed{G>0.664 I_3.}
\]

For arbitrary nonzero complex leading amplitudes \(a_i\), including their
phases, the corresponding real frequency Gram obeys

\[
 \operatorname{Re}\!\left[\operatorname{diag}(\overline a)
 G\operatorname{diag}(a)\right]
 \geq0.664\min_i|a_i|^2I_3.
\]

This is the Hessian of the normalized half squared residual at a zero
residual pure-three-line fit after eliminating the nuisance coefficients.
The normalization is \(\lVert r\rVert_2^2/(2K)\).

## 5. A finite neighborhood for the leading frequency information

Use the centered-time gauge for the comparison:
\(e^{2\pi iN_i\tau_k}\). It differs from the columns in section 4 only
by unit column phases, so subspaces and singular values agree. Let
\(D_i=2\pi i\tau_ke^{2\pi iN_i\tau_k}/\sqrt K\). Exact rational
upper bounds on \(\pi\), the time moments, and Frobenius norms give

\[
 \lVert D(N)-D(N_*)\rVert_2\leq765r,\qquad
 \lVert D(N_*)\rVert_2\leq32.
\]

The equal-rank projector gap is bounded by
\(\lVert P_V-P_{V_*}\rVert_2\leq b/(1-b)\), where \(b=522r<1\).
Therefore

\[
 \lVert W(N)-W(N_*)\rVert_2
 \leq765r+\frac{32b}{1-b}.
\]

Since \(0.814^2<0.664\), it follows that

\[
 \lambda_{\min}(G(N))\geq
 \left(0.814-765r-\frac{32\,522r}{1-522r}\right)^2
\]

whenever the expression inside parentheses is positive. At
\(r=10^{-5}\) Hz, the exact lower bound is

\[
 \frac{403353093481327609}{989587248400000000}
 >0.40759>0.4.
\]

Thus a finite speed box, not just the witness point, preserves positive
leading frequency information after fitting every quartic nuisance line.

For orientation only, the normal cubic physical witness
\(\alpha=(0.1,0.125,-1/12)\), \(n=(1.4,1.5,1.6)\), \(d=100\),
\(g=6\) has leading amplitudes under \(A=\varepsilon\alpha\)

\[
 a/\varepsilon=(4.635,6.7421875,-5).
\]

Its leading normalized frequency Gram is therefore at least
\(14.2648614\,\varepsilon^2I\) at the witness and
\(8.59329\,\varepsilon^2I\) throughout the smaller speed box, using
the rounded 0.4 bound. At the witness the resulting *linearized* frequency
error bound under per-axis point errors \(\eta\) is
\(\lVert\delta N\rVert_2<(3/8)\eta/\varepsilon\).
This last statement is tangent sensitivity, not a finite-noise recovery
theorem: controlling nonlinear frequency curvature, physical harmonic
corrections, and entry into the local fit basin remains necessary.

## 6. Verification and remaining obligations

The rational structural, Gram, and neighborhood certificates pass. Bounded
matrix controls check all eight corners of the stated boxes, arbitrary
polynomial phases, and a noisy synthetic polynomial trace. Negative
controls refuse an unsupported Gram lower bound, a radius beyond the rank
bound, missing coefficient energy for a rotor-mismatch claim, and negative
noise. The numerical Gram eigenvalue near 0.664861 corroborates the exact
0.664 lower bound; it is not used as a certificate.

Independent audits checked the phase-independent Chebyshev factorization,
DFT derivative sign/normalization, interval trigonometric remainders,
Hermitian Sylvester calculation, and neighborhood projector estimate.

These results supply finite constants for one part of the constructive
route. They leave four separate tasks: a physical tail and derivative bound
on a useful box; a data-only rotor initializer/fit basin at finite wedges;
a finite physical inverse/correction basin; and a total native arithmetic
and measurement-error budget. No global uniqueness statement or optical
solver success count follows from these matrix certificates.
