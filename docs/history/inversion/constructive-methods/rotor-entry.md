> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ROTOR_ENTRY_2026_09_22.md)

# Finite data-only rotor entry and quartic refinement

This supplies finite constants for the rotor stage of the constructive
moving-scan inverse. The estimator receives the observed record and a
declared local prior, not the true rotors or a truth-derived starting
estimate. It uses the original 200 ideal timestamps and needs no extra
measurement. Exact arithmetic error allowances are stated separately.

The prior is deliberately narrow in speed:

\[
 |N_i-N_{*,i}|\leq5\times10^{-6}\ {
m Hz},\qquad
 N_*=(31/10,6/5,1/10),\qquad |\phi_i|\leq17^\circ.
\]

The speed windows resolve discrete aliases in a subsampled Prony problem.
All six rotor coordinates vary. This is a local family, not broad-prior
blind recovery. In particular, the speed prior is already narrower than a
native-coordinate accuracy target of 0.001; no broader speed search is
claimed here. Phase variation is much larger than that target.

Code: `risley_lattice/constructive_rotor_entry.py`. Control:
`experiments/constructive_rotor_entry_control.py`. The latter evaluates
physical coefficient/interval envelopes and two explicitly nonoptical
multitone/polynomial records. It does not generate, read or fit optical
observation arrays.

## 1. The leading-record perturbation

Write \(A=\varepsilon\alpha\), where \(A\) is wedge sine, and form the
complex record \(z=X+iY\). The first-degree physical coefficients on the
two axes are real numbers \(L_{xi},L_{yi}\). Therefore

\[
 L_{xi}\cos\gamma_i+iL_{yi}\sin\gamma_i
 =a_i e^{i\gamma_i}+b_i e^{-i\gamma_i},\quad
 a_i=(L_{xi}+L_{yi})/2,\quad b_i=(L_{xi}-L_{yi})/2.
\]

At normal incidence the two linear coefficients agree for every source
position and shared hardware. On a box with beam centers zero and positive
beam radii, integrate only the beam-sine derivative from zero to bound
\(|L_{xi}-L_{yi}|\). This avoids losing the shared hardware cancellation
by subtracting independently widened coefficient intervals.

Let \(\ell\) bound \(\sum_i|b_i|\). Let \(M_{2x},M_{2y}\) bound the
second Taylor coefficient in wedge scale uniformly over the scale interval
\([0,\varepsilon]\), all shape parameters in their box, and independent
rotor states in \([-1,1]^3\). Taylor's theorem then gives

\[
 z(t)=c+\varepsilon\sum_{i=1}^3a_i e^{i(2\pi N_it+\phi_i)}+e_0(t),
 \qquad |e_0(t)|\leq\varepsilon\delta_0,
\]

where a sufficient normalized bound, for per-axis measurement error
\(\eta\), is

\[
 \delta_0=\ell+\varepsilon(M_{2x}+M_{2y})+2\eta/\varepsilon.
\]

The sum of the two real-axis absolute errors bounds the complex magnitude;
no statistical independence is used. The formal Taylor coefficients already
include factorial denominators, so no extra factor of two belongs here.

## 2. Seven-sample Prony with explicit root discs

Use native indices \(0,24,48,72,96,120,144\), spaced by \(h=6/5\) seconds.
Define six first differences \(d_j=z_{24(j+1)}-z_{24j}\). Ignoring the
bounded perturbation for the moment,

\[
 d_j=\varepsilon\sum_i q_i\lambda_i^j,\quad
 \lambda_i=e^{2\pi ihN_i},\quad
 q_i=a_i e^{i\phi_i}(\lambda_i-1).
\]

For the entire declared speed box, exact rational trigonometric enclosures
prove

\[
 |\lambda_i-\lambda_j|>3/2,\qquad |\lambda_i-1|>7/10,
 \qquad V_3^*V_3>(7/4)I,
\]

where \((V_3)_{ji}=\lambda_i^j\), \(0\leq j<3\). The last inequality
uses Gershgorin and
\(|1+e^{i\theta}+e^{2i\theta}|=|1+2\cos\theta|\).
Machin's identity, rational sine/cosine Taylor bounds and outward integer
division certify all constants.

Assume \(\min_i|a_i|\geq4\). The noiseless Hankel matrix
\(H_{jk}=d_{j+k}=\varepsilon V_3\operatorname{diag}(q)V_3^T\) satisfies

\[
 \lVert H^{-1}\rVert_2\leq\frac{10}{49\varepsilon}.
\]

First-difference perturbations have magnitude at most
\(2\varepsilon\delta_0\), hence the Hankel perturbation norm is at most
\(6\varepsilon\delta_0\). For \(\delta_0\leq10^{-3}\), Neumann's
inequality gives \(\lVert\widehat H^{-1}\rVert_2<0.21/\varepsilon\).

Solve, using the data alone,

\[
 \widehat H\widehat p=-(d_3,d_4,d_5)^T,
 \qquad \widehat f(w)=w^3+\widehat p_2w^2+\widehat p_1w+\widehat p_0.
\]

The true monic polynomial has unit-modulus roots, so
\(\lVert p\rVert_2\leq\sqrt{19}<4.4\). The perturbed right-hand-side
norm is at most \(3.5\varepsilon\delta_0\). Consequently

\[
 \lVert\widehat p-p\rVert_2<7\delta_0.
\]

On a circle of radius \(\rho=8\delta_0\leq0.1\) about any true root,
the true polynomial has magnitude at least
\(\rho(1.5-0.1)^2=1.96\rho\). The polynomial perturbation is below
\(2\lVert\widehat p-p\rVert_2<14\delta_0\). Rouché's theorem therefore
puts exactly one estimated root in each of the three disjoint discs.
The zero-error case is immediate without a contour argument.

For these discs, argument error is at most twice root error.
Since \((\pi h)^2>12\), the resulting frequency error obeys

\[
 \boxed{\lVert N^{(0)}-N\rVert_2\leq4\delta_0.}
\]

The fixed prior windows select the appropriate \(1/h\)-period aliases
and physical labels. This is a finite data-derived estimate; the window
centers are not substituted as estimates.

## 3. Quantitative quartic refinement

Let \(V(N)\) be the normalized 200-by-129 complex lattice matrix with
centered times \(\tau_k=(k-99.5)/20\), labels \(|m|_1\leq4\), and let
\(P_N=V(N)V(N)^\dagger\). Use the normalized, exactly demeaned record
\(y=(z-\operatorname{mean}z)/(\varepsilon\sqrt{200})\).
Demeaning is exact here: the constant column belongs to \(V(N)\) for
every \(N\), so both \((I-P_N)1\) and \(D P_N[\cdot]1\) vanish.

Write the true normalized quartic polynomial as \(V(N)c\). Its three
leading first-degree mainline coefficients have magnitudes at least four.
Suppose the Euclidean norm of the residual nonconstant coefficient vector
after subtracting these three leading terms is at most 0.001; this residual
may include nonlinear corrections at the same fundamental labels. Suppose
the total nonconstant coefficient norm is at most 20, and
\(\lVert y\rVert_2\leq20\). Suppose the arbitrary additional normalized
record perturbation has norm at most \(\delta\leq10^{-9}\).

For a physical record, sufficient bounds are

\[
 \begin{aligned}
 \delta&=\varepsilon^4(M_{5x}+M_{5y})+2\eta/\varepsilon,\\
 \lVert c_{\rm other}\rVert_2
 &\leq\ell+\varepsilon(M_{2x}+M_{2y})
             +\varepsilon^4(M_{5x}+M_{5y}).
 \end{aligned}
\]

The second inequality follows by subtracting the leading polynomial from
the fourth-order Taylor polynomial and applying Parseval on the rotor
torus. The fourth-order polynomial remainder is the difference between
the full leading remainder and the fifth-order tail; their absolute bounds
add. The arbitrary zero-frequency term is excluded and exact demeaning
cannot increase an error norm.

Inside the larger speed box \(\lVert N-N_*\rVert_\infty\leq10^{-5}\),
the earlier exact matrix bounds give

\[
 \sigma_{\min}(V)\geq\gamma=0.99478,
 \quad\lVert V\rVert_2\leq1.00522,
 \quad G_{\rm leading}>0.4I.
\]

For Euclidean unit frequency directions, direct multiplication by the
bounded centered time and lattice labels yields

\[
 \lVert DV\rVert\leq126,\quad \lVert D^2V\rVert\leq15800,
 \quad\lVert DP\rVert<254,
 \quad\lVert D^2P\rVert<200000.
\]

For the projector inequalities, use
\(DP=Q(DV)V^\dagger+[Q(DV)V^\dagger]^*\) and
\(\lVert D V^\dagger\rVert\leq2\lVert DV\rVert/\gamma^2\).
In particular,
\(\lVert D^2P\rVert\leq8\cdot126^2/\gamma^2+2\cdot15800/\gamma\).

Define \(r(N)=(I-P_N)y\) and its full real-frequency Jacobian \(J(N)\).
At the true frequency the leading singular value lower bound is above 2.5.
Other polynomial harmonics change it by at most \(126\cdot0.001\), and
record perturbation by at most \(254\delta\). Throughout the Euclidean
ball of radius

\[
 R=10^{-7}\ {
m Hz}
\]

about truth, \(\lVert D^2r\rVert\leq4\times10^6\), so the Jacobian
changes by at most 0.4. Therefore
\(\sigma_{\min}(J)>1\) on the whole ball. This ball stays inside the
larger certified speed box.

An exact undamped Gauss–Newton update, using the complete projector
derivative, now obeys

\[
 e_{k+1}\leq\delta+2\times10^6e_k^2
          \leq\delta+e_k/5\qquad(e_k\leq R).
\]

The first inequality is the integral Taylor identity at the true frequency
multiplied by \(J(N_k)^\dagger\); no least-squares optimizer basin is
assumed. Prony enters this ball whenever \(\delta_0\leq2\times10^{-8}\),
even allowing an additional Prony arithmetic frequency error of \(R/10\).

For a per-update arithmetic error bounded by \(a\), the finite formula is

\[
 e_n\leq5^{-n}e_0+\frac54(1-5^{-n})(\delta+a).
\]

The ball is invariant if \(e_0\leq R\) and \(\delta+a\leq4R/5\).
Thus the result requires only a finite specified number of updates, not an
unquantified convergence limit. The code exposes this formula through
`refinement_transfer`.

## 4. Phases, finite stopping, and arbitrary corrected records

After refinement, fit all 129 complex coefficients. A normalized coefficient
arithmetic error allowance \(a_c\) gives

\[
 E_c\leq\frac{\delta+2520e_n}{\gamma}+a_c.
\]

The factor 2520 is \(126\times20\). The exact quartic fundamental
coefficient has its physical phase times a real signed amplitude, for
arbitrary beam incidence in this family. This follows from real polynomial
coefficients and the separate cosine/sine parity of the two axes. Its
normalized magnitude is at least \(4-0.001=3.999\).

If phase-evaluation arithmetic contributes at most \(a_\phi\) radians,
midpoint phase error is therefore at most

\[
 E_\psi\leq\frac{2E_c}{3.999}+a_\phi.
\]

Undoing the centered-time phase adds at most
\(2\pi(199/40)e_n\) to the origin phase bound. This gauge correction is
included; a centered coefficient phase cannot be reported as an origin
phase directly. The signed branch is fixed by the declared phase range
and wedge-sign chart.

For \(a\leq\delta/100\), \(a_c\leq\delta\),
\(a_\phi\leq\delta\), and a finite count satisfying
\(R5^{-n}\leq\delta/5\), convenient rounded bounds are

\[
 \lVert\widehat N-N\rVert_2\leq1.5\delta,
 \qquad E_\phi\leq2000\delta,
 \qquad E_\psi\leq2048\delta.
\]

In particular, with \(b=E_\psi+40\lVert\widehat N-N\rVert_\infty\),
one may use \(b\leq2112\delta\). For a general finite count, a separate
additive bound is

\[
 b\leq1700\delta+1700a+1400R5^{-n}+0.501a_c+a_\phi.
\]

These results apply to **any bounded perturbation of the same quartic
polynomial**. In particular, subtracting a tail computed from the current
shape/rotor estimate leaves the residual
\(R_4(\theta_*)-R_4(\widehat\theta)+e\), which can be bounded by its
uniform derivatives and the current error bounds. A cached frequency
estimate inside the ball can be reused; Prony need not run again. This
permits a joint correction that removes the systematic fifth-order bias
instead of permanently freezing the first rotor estimate.

## 5. Finite physical-envelope examples

The examples use the exact saved binary center and inner radii in
`preseed_entry.json`: hardware and source radii are one thirty-second of
the broader shape box, and each beam sine varies by \(10^{-7}\).
For example, distance varies by \(\pm0.003125\), each source position by
approximately \(\pm0.000125774\), and no source or beam variable is fixed.

At \(\varepsilon=2^{-24}\) and per-axis measurement error bounded by
the exact rational \(10^{-40}\), the interval coefficient calculation gives

\[
 \delta_0<8.348275\times10^{-12},\qquad
 \delta<5.024884\times10^{-31}.
\]

Prony error is below \(3.33931\times10^{-11}\) Hz in Euclidean norm.
With the stated arithmetic allowances, 35 refinement steps give frequency
error below \(7.537325\times10^{-31}\) Hz and midpoint phase error below
\(1.029097\times10^{-27}\) radians.

At \(\varepsilon=2^{-20}\), the same envelope conditions still hold;
28 steps give frequency error below \(4.906677\times10^{-26}\) Hz and
midpoint phase error below \(6.699249\times10^{-23}\) radians. These are
finite mathematical bounds under the stated assumptions, not binary64
execution accuracy. The larger-scale phase bias may exceed the physical
preseed's admissible error budget even though the rotor stage itself passes.

The controls verify rational structural margins, the physical envelopes,
finite iteration formulas, arbitrary corrected-record perturbations, and
failure refusals. Polynomial numerical controls verify the signs, aliases,
full projector derivative and phase undo. Independent audit confirmed the
main/conjugate decomposition and the physical-envelope normalization.

The arithmetic allowances must be certified by a separate implementation
or exact-arithmetic evaluation before promoting this to an executable
finite-precision guarantee. The example's very small wedges, narrow speed
prior and very severe noise allowance must remain explicit. No claim of
practical broad-prior optical reconstruction follows from this result alone.
