> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md)

# A uniform generator gap and a conditional finite-catalog readout

September 27, 2026. This advances the existing ideal-record dominance
lemma using the actual seven-degree derivative bounds. It keeps all native
glasses, geometry, beam angles and source positions unknown. There is no
optical numerical evaluation, observation or frequency-recovery trial.
Frozen v1-v12 are unchanged.

The generator-identification rule and qualitative dominance are already
proved in IDENTIFIABILITY_THEORY_2026_09_18, Lemma D and Proposition2.4.
This note does not claim those results again. The new step subtracts a
uniform linear response before applying monotonicity. It produces a
stronger explicit absolute gap and a uniform relative gap on the complete
seven-degree domain. A finite-catalog certificate then tolerates amplitude
intervals, tied generator amplitudes and bounded frequency errors. Its
required catalog and alias-separation premises remain unproved for an
actual200-sample optical input.

## 1. Linear subtraction preserves the useful sign structure

Write the two torus responses as

    X(gamma)=H_X(A1 cos gamma1,A2 cos gamma2,A3 cos gamma3),
    Y(gamma)=H_Y(A1 sin gamma1,A2 sin gamma2,A3 sin gamma3),
    Z=X+iY, A_j=sin(ax_j).

Let zeta_l be the COMPLEX exponential Fourier coefficient of Z at index
l in Z^3, using normalized torus measure. Hardware and sources can differ
between H_X and H_Y exactly as in the canonical model. For all effective
states on the seven-degree cube, the frozen response proofs give

    m=3d/400 < partial_j H_X, partial_j H_Y < d U_j,
    U=(49,44,56).                                          (1)

Fix j and subtract m*s_j from BOTH H_X and H_Y. The resulting maps still
have nonnegative partial derivative in s_j; no condition on their other
partials is needed. The subtracted complex torus response is exactly

    m A_j[cos gamma_j+i sin gamma_j]=m A_j exp(i gamma_j).

It changes only the POSITIVE index e_j, even when N_j or A_j is negative.
It does not change the coefficient at -e_j. The signed frequency of e_j
is N_j; this is not a claim that the generator has positive temporal speed.

For completeness, if a scalar response is nondecreasing in s_j, integrating
by parts in gamma_j and using |sin(k gamma)|<=|k sin gamma| gives

    |c_l| <= |c_ej|  whenever l_j!=0,

for its cosine-phase exponential coefficients; the sign of c_ej is that
of A_j, allowing zero. Apply this separately to both subtracted responses.
Their first coefficients have the same sign; the complex e_j coefficient
is their sum. The triangle inequality bounds every other complex line,
including -e_j, by this sum. Therefore for A_j!=0 and l_j!=0, l!=e_j,

    |zeta_l| <= |zeta_ej|-m|A_j|.                         (2)

The residual derivative is only nonnegative, which is sufficient for the
nonstrict inequality. No unjustified strict monotonicity is required.
The positive subtracted term provides the strict gap in the original map.
This improves the older kappa*(g_X+g_Y)|A_j| margin by retaining the exact
single Fourier mode of the linear term before taking absolute values.

The fundamental coefficient itself satisfies

    m|A_j| <= |zeta_ej| <= d U_j |A_j|.                   (3)

Indeed each axis's real e_j coefficient is the torus average of
A_j*(partial_j H)*sin^2(gamma_j), with sin^2 average1/2. Thus (2)-(3)
give the hardware-independent relative dominance bound

    |zeta_l| <= (1-lambda_j)|zeta_ej|,
    lambda_j=3/(400 U_j), lambda_*=3/22400.               (4)

The common lambda_* applies for every prism order and every allowed
hardware/source choice, but does not declare prism permutations a physical
symmetry. At A_j=0 that generator vanishes and no recovery assertion is
made for its speed/phase. A relative gap does not remove absolute noise
limitations for a very weak nonzero generator.
Unknown initial phases multiply the temporal coefficient at l by
exp(i*l.phi), a unit-modulus factor. All magnitude inequalities above
therefore survive arbitrary native initial phases without estimating them.

## 2. What a finite spectral catalog must certify

Fix an integer K>=1. A catalog must contain exactly the nonzero Fourier
coefficients with ||l||_1<=K, possibly including DC, in an unknown order.
All three wedges are nonzero, so (3) ensures all three generators occur.
Catalog estimates may be permuted; the labels l are NOT supplied to the
readout. Require simultaneously:

1. A proved bijection between catalog entries and those nonzero modes.
2. Frequency error at most epsilon in circular distance modulo the sample
   rate f_s, and a nonnegative interval [L_i,U_i] enclosing each magnitude.
3. Separation delta>2(K+1)epsilon between the sampled frequencies of EVERY
   distinct pair of indices in the complete order-K lattice ball, including
   zero-coefficient modes and DC.

The last condition is stronger than separating only detected peaks. It
allows correct bounded integer-lattice pruning. It is the finite-order
sampled alias condition already highlighted by the v12 research. It need
not follow from distinct fundamental speed magnitudes. Degenerate or
uncertified branches remain unresolved rather than being discarded.

The catalog might eventually be certified using finite-sum perturbation
theorems with an explicit physical tail and numerical-error budget. This
note supplies none of those missing bounds for actual data and does not
use unverified FFT peaks as certified coefficients.

## 3. Selection without separating the generator amplitudes

Remove DC: an estimate within epsilon of zero modulo f_s is DC under
the separation premise, and no other catalog estimate passes that test.
Suppose r<3 generators have been certified. Remove a catalog line if its
estimated frequency is within (K+1)epsilon of an integer combination of
the selected estimates with sum of absolute integer coefficients <=K.

This pruning is exact under premise3. A true matching combination has
estimated distance <=(K+1)epsilon. A false combination is another point
of the order-K lattice ball; its true distance is at least delta and its
estimated distance is at least delta-(K+1)epsilon>(K+1)epsilon.

Among remaining lines, put Umax=max_i U_i. Select any entry satisfying

    L_i > (1-lambda_*) Umax.                              (5)

It must be a previously unselected physical generator. If it were another
mode, it would involve an unselected j, whose generator is also present.
Equation (4) would bound its true magnitude by (1-lambda_*) times that
generator's magnitude, which is at most Umax, contradicting (5).

Repeat until three generators are selected. Equal amplitudes between
different generators cause no problem. Failure of (5) returns unresolved,
not a false harmonic classification. In exact nonzero catalogs some
maximum-amplitude remaining line always passes. If all magnitude estimates
have error <=e and the remaining true maximum is M, symmetric intervals
guarantee progress when

    lambda_* M > (4-2lambda_*) e.                        (6)

This condition can be severe; no practical tolerance is claimed. The
actual interval test (5) may be better than a uniform error bound.

The result is an UNORDERED set of signed generator frequencies modulo f_s.
For f_s=20Hz the native speed range [-3.5,3.5] removes the fundamental
sampling-rate ambiguity when the frequency enclosures are intersected
with that range. Assignment to physical prism positions still requires
the original model. Phase recovery also needs complex coefficient
enclosures; magnitude intervals alone do not determine it.

## 4. Exact generic certificate and limits

`risley_lattice/finite_generator_catalog_2026_09_27.py` implements this
selection/pruning logic with exact rational inputs and circular distances.
Its replay binds the full caller-owned catalog and all scalar premises.
It always leaves source_binding_verified=False: the kernel cannot prove
that a supplied catalog comes from the optical model, has all modes, or
has the stated separation/errors. A conditional complete result means
three selections followed under those premises, never executed full18
recovery. A resource refusal or failed margin retains unresolved status.

Controls use explicitly nonoptical rational lattices and abstract magnitude
intervals. They check negative generator frequencies, equal generator
amplitudes, harmonics louder than a weak generator, DC, noisy node estimates,
strict thresholds and corrupted replay. No optical state, coefficient,
observation or spectral evaluation is instantiated. The new theorem
improves one missing step of the finite spectral bridge while preserving
all tail, alias, branch, physical-order and global recovery obligations.
