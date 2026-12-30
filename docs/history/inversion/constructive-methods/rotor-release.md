> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ROTOR_RELEASE_2026_09_22.md)

# Structured rotor projection at useful wedge size

This note proves stronger **local rotor refit** bounds and data-derived
entry on a declared narrow speed prior, using only spectral design algebra
and physical coefficient intervals. It does not prove entry over the broad
speed prior, an execution arithmetic budget, or recovery from an optical
observation. No optical observation was evaluated.

Implementation: `risley_lattice/constructive_rotor_release.py`.
Recomputation: `experiments/constructive_rotor_release_control.py`.

## 1. Keep the phase structure of the nuisance polynomial

Use the ideal native clock `t_k=k/20`, `0<=k<200`, and reference speeds
`N*=(3.1,1.2,.1)` Hz. Write `tau=t-199/40` and parameterize rotors by
`q=(psi_1,psi_2,psi_3,20N_1,20N_2,20N_3)`, where `psi` is the phase at the
scan midpoint. The six coordinates retain fixed physical order and local
unwrapped phase branches.

For X fit a real polynomial in `cos(gamma_i)`, and for Y fit a real
polynomial in `sin(gamma_i)`, each of total degree at most four. These are
35 nuisance coefficients per axis. Normalized tensor-Chebyshev columns are

`E[k,a]=2^(support(a)/2) product_j T_aj(u_j(t_k))/sqrt(200)`.

All 129 signed Fourier labels of degree at most four have distinct DFT
bins at `N*`. Consequently each real design has orthonormal columns for
**every phase**. This preserves more information than projecting out 129
unrestricted complex lines.

The combined trace norm below is `sqrt(mean(X^2+Y^2))`. If the observations
are divided by epsilon, all amplitude and residual bounds are in these
normalized units. Source DC is harmless: the constant column belongs to
every nuisance space, and all projector derivatives annihilate it.

## 2. All-phase six-rotor Gram

For the unit leading trace `X=sum cos(gamma_i), Y=sum sin(gamma_i)`, let J be
its six-coordinate derivative after the two real polynomial projections.
At the reference speeds the phase block of `J^T J` is exactly I. Phase
derivatives are orthogonal to the nuisance columns: only the matching
fundamental Fourier orbit can overlap, and its cosine/sine quadrature
product is zero.

The remaining Gram entries are finite Laurent polynomials in the phases.
The exact centered DFT moments for `d!=0 mod200`, with `h=1/20`, are

`mean(tau exp(2pi i d k/200)) = -h(1+i cot(pi d/200))/2`,

`mean(tau^2 exp(2pi i d k/200)) = h^2(cot^2(pi d/200)-i cot(pi d/200))/2`.

At d=0 they are zero and `39999/4800`. The implementation combines the
complete X and Y Laurent coefficient sums **before** taking absolute
values. Exact integer/dyadic interval trigonometry and rational square-root
upper bounds give the following phase-independent bounds:

- Scaled-frequency Gram Gershgorin lower bound: greater than `.2236823`.
- Phase/frequency cross-block operator norm: less than `.0723921`.
- Schur margin after subtracting `.2 I` from the full Gram: greater than
  `.0171316`.

Thus `J^T J >= (1/5) I` for every real phase triple. With signed leading
amplitudes a_i the derivative is multiplied on the right by
`diag(a_1,a_2,a_3,a_1,a_2,a_3)`. The Gram lower bound therefore becomes
`min|a_i|^2/5`. No positivity of the signed wedge amplitudes is required.

The same coefficient calculation bounds the unprojected unit leading
Jacobian norm by 1.1.

## 3. A sharper finite speed neighborhood

For componentwise speed perturbation `|deltaN_i|<=r`, work in the centered
gauge and keep the current midpoint phases fixed in the comparison. The
normalized reference Fourier matrix V* is an isometry. Expanding the
perturbed exponentials in powers of tau gives

`||V(N)-V*|| <= exp(2pi*4*max|tau|*r)-1 <= 126r/(1-126r)=beta`.

The last inequality uses `exp(x)<=1/(1-x)` for `0<=x<1`. This improves the
earlier Frobenius estimate 522r. The Fourier-to-real-Chebyshev combiner is
an isometry for every midpoint phase, so the same bound holds for both
real designs. Their singular values lie in `[1-beta,1+beta]`, and the
projector gap is at most `beta/(1-beta)`.

The leading six-column Jacobian changes by at most 50r. This follows from
the exact second and fourth centered time moments, bounding its phase
columns by `2pi sqrt(3 mean(tau^2)) r` and its scaled-frequency columns by
`(2pi)^2 sqrt(3 mean(tau^4)/400) r`, then combining their Frobenius squares.

Since `.447^2<.2`, the projected unit singular value is bounded below by

`sigma(r)=.447-50r-1.1 beta/(1-beta)`.

At `r=.001 Hz`, this is greater than `.2117058`; design singular values lie
in `[.8558352,1.1441648]`. This is phase-uniform. For leading amplitudes at
least four, the frequency part of the pseudoinverse has norm at most
`1/(80 sigma)<.0590442`, in normalized record units. These are leading
Jacobian bounds, not by themselves a finite-wedge recovery theorem.

## 4. Full quartic residual and a finite GN refit

The following sufficient hypotheses include the half-width physical box
at epsilon=1/16 described below:

- True speeds are within `.001 Hz` of N*, with arbitrary phases.
- Signed common leading amplitudes satisfy `4.6<=|a_i|<=7`.
- The remaining nonconstant combined-axis Fourier coefficient l2 norm is at most
  `.011`. This includes conjugate leakage and corrections at fundamentals.
  Zero-wedge DC is excluded and annihilated by every projector derivative.
- An arbitrary added normalized combined-axis RMS record error has norm
  `delta<=1e-5`.

Let `r(q)=(I-P(q))y` be the full real-quartic variable-projection residual,
stacked over both axes. On the Euclidean q-ball of radius `.001` about the
true rotor, trial speeds lie within `.0011 Hz` of N*. Exact bounds give

`||E'||<8.7, ||E''||<65, ||P'||<21, ||P''||<1020`.

The projector bound is
`||P''|| <= 8||E'||^2/sigma(E)^2 + 2||E''||/sigma(E)`; it includes both
terms of the pseudoinverse derivative. The true residual Jacobian obeys

`sigma_min(r'(q*)) >= 4.6 sigma(.001)-8.7*.011-21 delta >7/8`.

For the polynomial f(q) with the true fixed coefficients,
`||f'||<8.2`, `||f''||<25`. Differentiate `P(q)f(q)=f(q)` twice to retain the
leading cancellation:

`P'' f = (I-P) f'' - P'[h] f'[k] - P'[k] f'[h]`.

Therefore throughout the local ball,

`||r''|| <=25+2*21*8.2+1020*(8.2*.001+delta)<380`.

This explicitly retains the nonzero-residual term `P''(y-f(q))`.

An exact Gauss-Newton update uses the complete six-column residual
Jacobian. On a supplied ball `0<R<=.001`, put

`s=7/8-380R`, `rho=190R/s`, `b=delta/s+update_arithmetic_error`.

Taylor's theorem gives `e_next<=rho e+b`. If `b<=(1-rho)R`, the ball is
invariant, and after n updates

`e_n<=rho^n R+(1-rho^n)b/(1-rho)`.

Here e is the Euclidean q-error; frequency error is at most e/20 and
midpoint-phase error at most e. The bound is valid for arbitrary supplied
record perturbations, including a remainder-subtracted refit. Arithmetic
error is an explicit obligation, not assumed to vanish in floating code.

At R=.001, rho=.383838... . At the cached R=.0001, rho<.022701 and the
limiting frequency error gain is less than `.0611247 delta`. This is much
smaller than the earlier unrestricted-lattice gain. The local starting
ball is still an input: this result **does not prove blind entry**.

The physical interval control uses the binary center in
`physical_jet_tolerance.json`, `startup_boxes[-1].certificate`, with every
one of its twelve radii halved. At epsilon=1/16 it proves leading absolute
amplitudes in `[4.62409,6.75410]`, other Fourier norm below `.01042956`, and
normalized quartic-tail error below `6.08498e-7`. No observation array is
constructed. Using `delta=6.1e-7`, twelve local startup updates bound the
q-error by `2.0103e-6`; the cached radius then applies.

## 5. Data-derived entry from a declared speed window

The new local refit can be initialized without an unknown true rotor when
the declared speed prior is `N* +/-1/40000 Hz`. Initialize the three speeds
at N*. Compute the three centered DFT coefficients of the observed complex
trace X+iY at the nominal fundamental bins31,12,1. Correct their known
wedge signs `(+, +, -)` and unwrap around the declared midpoint phase
centers `2pi N*_i (199/40)`. The original phase prior is `+/-17 degrees`.

The positive-fundamental coefficient of a physical quartic polynomial is
exactly a real signed amplitude times `exp(i psi_i)`, including nonlinear
and unknown-beam corrections. This follows because X is a real polynomial
of cosines and Y a real polynomial of sines; multiplication of Y by i
makes its fundamental Fourier coefficient real in the same phase gauge.

Let `S(f)=mean exp(2pi i f tau)`. At a nonzero DFT-bin separation d,

`S(d/10)=0`, `|S'(d/10)|=pi*dt/|sin(pi d/200)|`,

and `|S''(f)|<=(2pi)^2 mean(tau^2)` uniformly. A mainline mismatch of at
most r therefore leaks at most

`r*pi*dt/|sin(pi d/200)| +2pi^2 mean(tau^2) r^2`

per unit amplitude into another nominal fundamental. The own-mainline
factor is real and at least `1-2pi^2 mean(tau^2)r^2`; it does not create a
phase error. The remaining Fourier coefficient norm is at most .011, so
the sharp design bound controls its entire nonconstant mismatch by `.011 beta(r)`.
Add the supplied normalized record error and DFT arithmetic disk radius.

If the total off-phase disk radius is l_i, the aligned real amplitude is
at least `a0=4.6 S_lower-.011`. Its angle error is at most
`l_i/(a0-l_i)`, plus the supplied phase-evaluation arithmetic error. This
also verifies that the fixed sign and unwrapping branch cannot switch.

At `r=1/40000 Hz` and normalized record error `6.1e-7`, exact rational
interval trigonometry proves

- midpoint-phase l2 error below `9.41882e-5 radians`;
- combined q-seed error below `.000871133`, inside the `.001` GN ball.

The numerical initializer uses the declared centers and observed DFT
coefficients, never unknown true frequencies or phases. Polynomial-only
controls exercise the formula; they do not use optical observations.
The speed prior remains narrow and is not the `.001 Hz` refit's whole
neighborhood. It is five times wider than the earlier tiny-wedge theorem's
speed prior. Arithmetic allowances are explicit parameters and still need
an execution certificate in any composed implementation.

## 6. Why an unrestricted degree-six polynomial is not the cure

Degree six has 84 real nuisance columns per axis. At zero original phases,
exact rational LDL proves both normalized design Grams between `.01 I`
and `2.5 I`; hence their smallest singular value exceeds .1.

This cannot be extended over the original phase box `[-17,17]` degrees.
At the exact interior triple `(15,-15,7.5)` degrees, write
`u_i=sin(2pi N_i t+phi_i)`. The nonzero degree-six polynomial

`-T4(u2)-T6(u2)-4 T2(u1) T1(u2) T2(u3)+T4(u1)+2 T4(u1) T2(u2)`

vanishes at **every native sample**. Its Fourier coefficients cancel
exactly in `Q(zeta_48)`, verified by integer reduction modulo
`Phi_48(x)=x^16-x^8+1`. Therefore the Y design has rank at most83 there.
This is a degeneracy of the unrestricted polynomial nuisance space;
it does not prove a physical-parameter nonidentifiability claim.

The next constructive step must retain additional physical structure or
use the well-conditioned quartic refit. Shrinking the phase prior and
calling the degree-six matrix uniformly invertible would miss this exact
counterexample.
