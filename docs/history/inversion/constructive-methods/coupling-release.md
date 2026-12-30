> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_COUPLING_RELEASE_2026_09_22.md)

# Removing a spurious linear phase-error penalty

The previous coupled certificate sent every rotor error through a generic
record-noise bound. This loses a structural cancellation: the hardware
coefficient readout can be made insensitive to phase errors to first order.
This note gives a finite replacement lemma. It does not close practical
full18 recovery, and no optical observation record was evaluated.

## Complete Fourier fit, then symmetric coefficient readout

Use all 129 signed frequency labels m with |m|_1 <= 4. Let V(N) be their
normalized complex Fourier design on the 200 native timestamps. The known
singular-value bound is gamma >= 1 - 522*r when each estimated frequency is
within r of the witness. Fit these Fourier coefficients first. Then average
the signed-label orbits back into the 35 normalized real Chebyshev columns.
This is a new readout; projecting only onto the original real35 polynomial
space does not automatically give the following identity away from the DFT
witness.

A normalized Chebyshev column indexed by a has equal-modulus Fourier
coefficients on |m|=a. Its physical phase is exp(i*m.phi). Those orbits are
disjoint, and their coefficient embeddings E(phi) are isometries. Therefore

    E(phi_hat)^* E(phi_true)
       = diag_a product_i cos(a_i * delta_phi_i).

A constant pi/2 phase change gives the same statement for sine rotors.
The identity holds for every full-rank V(N), not only orthogonal DFT bins:
V(N)^dagger V(N)=I is sufficient. Taking the real coefficient readout is
understood when the input has errors.

For true and estimated speeds equal, the readout error satisfies, for each
axis with nonconstant normalized Chebyshev coefficient norm at most D,

    coefficient_error <= 8 * D * max|delta_phi_i|^2.

There is **no linear phase term**. The inequality is finite and global in
the phase difference: |1-product cos(a_i*p_i)| <= sum a_i^2*p_i^2/2 <= 8*p^2.
It is not an infinitesimal approximation.

If componentwise frequency error is f, comparison first at the true phases
and then at the estimated phases gives the conservative finite bound

    coefficient_error <= (522/gamma)*D*f + 8*D*p^2.

Noise, optical remainders and arithmetic must be added separately. The
constant coefficient is unchanged. The original shape contraction and its
tail bounds must be linked to this revised readout before using a new joint
recovery claim. Polynomial reproduction remains exact, and its base noise
operator has norm <=1/gamma, the same singular-value factor already used in
the original coefficient caps.

At phase error 1e-5 radians, unit D and r=0.0005 Hz, the previous generic
design-perturbation bound exceeds 0.000389, whereas this phase contribution
is exactly bounded by 8e-10: an improvement of more than 480,000 in this
one transfer bound. This is not a 480,000-fold improvement of the complete
solver tolerance. Frequency error and all other proof obligations remain.

## Optional leading-frequency tangent removal

There is also a bounded oblique projection that removes the three leading
positive-frequency speed tangents in the complex x+i*y trace. With

    Q = I - V V^dagger,
    W_i = 2*pi*i*tau*exp(2*pi*i*N_i*tau)/sqrt(200),
    B = V^dagger - V^dagger W (QW)^dagger Q,

one has BV=I and BW=0 exactly. This works independently of the unknown
fundamental amplitudes and phases. The existing exact projected-Gram
certificate proves rank, with witness Gram lower bound 0.664. On the
certified finite neighborhood, if gamma bounds V and s bounds QW,

    ||B|| <= gamma^(-1) * sqrt(1 + (32/s)^2).

The resulting conservative noise amplification is material, about 51 or
less on the displayed neighborhood. Negative-frequency beam leakage and
higher harmonics remain. This optional projection is recorded separately;
it is not assumed to improve the entire shape map automatically.

## Evidence and next composition

`constructive_coupling_release.py` checks the sign-orbit first and second
moments exactly with rational arithmetic. All 105 first derivatives vanish;
all 315 second-moment entries have the stated diagonal form, and the 35
orbits partition all 129 Fourier labels. Its optional tangent certificate
uses the existing rational interval Gram proof, not a numerical SVD.

Run `python experiments/constructive_coupling_release_control.py` to save
`experiments/results/constructive_tolerances_2026_09_22/coupling_release.json`.

For composition, phase and frequency errors should remain separate. The
old combined rotor error gain 2112 is dominated by its phase estimate,
whereas the frequency transfer is roughly 1.25--1.5 times normalized record
perturbation. The new readout moves the large phase gain into a quadratic
term. Its finite invariant neighborhood still has to be established; a
vanishing derivative alone is not that proof.

## Validated finite-box oblique shape channel

The extension in `constructive_coupling_release_box.py` now certifies the
modified readout over the original broad twelve-shape box, at epsilon=1/16
(largest nominal wedge about0.45 degrees). The estimated frequency box is
the witness plus/minus6e-6 Hz. The phase box is plus/minus17.05 degrees in
the **fixed witness gauge**

    psi_i = native_phase_i + 2*pi*(N_i-N0_i)*MID_TIME.

This distinction matters: the phase box is not silently a native-phase
box when the frequencies change. Phase errors between true and estimated
psi equal their midpoint phase errors. The true phase/frequency family
and the iteration must subsequently be shown to remain inside this box.

The generic factor50 bound is replaced by the actual preconditioned row
covariance. If h is a row of the Fourier-to-shape coefficient map, then at
the witness the oblique row has squared norm

    ||h||^2 + h*DV*(D^*D)^(-1)*DV^*h^*,

where DV=V^*W and D=(I-VV^*)W. The binary64 Cholesky matrix L proposed for
(D^*D)^(-1) is only a proposal: exact rational interval arithmetic verifies
the entire residual L^*(D^*D)L-I. No unverified inverse or SVD enters the
certificate. The signed sums h*DV*L are retained before taking absolute
values. Rational trigonometry and4096 phase cells bound these sums for
every phase in the declared box, including the finite within-cell error.

For the frequency neighborhood, use the fixed invertible column change

    T = [[I, -DV0*L], [0,L]].

The witness augmented design [V0,W0]T is almost an isometry. The known
522 and765 derivative bounds give a finite perturbation estimate

    ||[V(N),W(N)]T - [V0,W0]T||
      <= r*(522*sqrt(1+||DV0*L||^2) + 765*||L||).

The implementation rigorously upper-bounds the two matrix norms by their
Frobenius norms. This gives augmented singular value at least0.921102,
while preserving the preconditioned row correlations. Per-axis point
noise has normalized complex record norm at most sqrt(2)*eta.

The resulting validated constants, rounded upward here, are

    a_next <= 0.945414503*a
              + 3512765.095*f + 1.630809933e12*f^2
              + 15658.426572*p^2
              + 439.095690*(p + 40*f)
              + 4.590203918e9*eta + arithmetic.

Here a is the broad-box weighted shape error, f bounds each frequency error
in Hz, and p bounds each midpoint phase error in radians. These are finite
inequalities, not just derivatives at a single example.

The fixed-current-rotor contraction factor includes the exact physical
fourth-order remainder through the existing uniform derivative enclosure.
For frequency mismatch, the positive fundamental first derivatives vanish
exactly under the oblique readout. Their finite remaining error is
quadratic in f. The other cubic Fourier coefficients use a signed
coefficient enclosure and the weighted Fourier norm

    sqrt(sum_m |m|_1^2 * |c_m|^2).

This is much smaller than treating every harmonic as independent point
noise. The conjugate linear contribution caused by the unknown beam is
included using the previously proved zero-beam identity and interval beam
derivatives. The fourth homogeneous polynomial uses its own interval
rotor-derivative enclosure. These give complex normalized record mismatch
at most0.0011*f plus the separately reported quadratic term before the
preconditioned readout is applied.

For the phase quadratic term, multiply the preconditioner through the
Chebyshev-to-monomial conversion first, then bound the true coefficient
box. The resulting cubic coefficient contribution is below15656*p^2;
the independently bounded fourth homogeneous part is then added. This
retains the cancellation lost by applying a generic record-noise gain to
the entire phase mismatch. Finally, the exact optical remainder contributes
the explicitly retained linear term439.095690*(p+40*f).

Run `python experiments/constructive_coupling_release_box_control.py` for
the complete rowwise constants in
`experiments/results/constructive_tolerances_2026_09_22/coupling_release_box.json`.
The proof uses the saved broad coefficient certificate and existing
uniform physical-tail certificate as inputs. It does not alter them.

**This is a finite shape-channel release, not yet a complete recovery
theorem.** A compatible rotor update, a joint invariant neighborhood,
data-derived entry, rounding/stopping, and actual optical execution still
need to be composed. The result does remove the former enormous linear
frequency and phase penalties without reducing the wedges to2^-24.

## Stronger covariance preconditioner on the same finite box

The covariance-weighted coefficient preconditioner from the noise-release
calculation materially improves this oblique map, even though its maximum
ordinary coefficient-noise bound changes little. The oblique map's most
sensitive row is different, so the direct covariance calculation matters.

The `--covariance` control independently recertifies that binary12x40
preconditioner on the full broad shape box, then repeats the finite phase,
frequency, Fourier and physical-tail calculations. It gives

    a_next <= 0.484542526*a
              + 1125457.462*f + 5.224964261e11*f^2
              + 17714.969183*p^2
              + 140.682200*(p + 40*f)
              + 1.470658900e9*eta + arithmetic.

The finite parameter domain and normalization are unchanged. The fresh
coefficient-only contraction bound is0.250633; the complete shape-map
bound above includes the physical Taylor remainder. All480 independent
Laurent/binomial reproduction checks pass for this new preconditioner too.

Run `python experiments/constructive_coupling_release_box_control.py
--covariance`. The report `coupling_release_covariance_box.json` retains
the actual preconditioner, freshly verified coefficient row bounds, every
rowwise mismatch/noise constant and source hashes. The original-C report
is kept separately. Initializer and numerical-execution obligations are
not closed merely by this stronger local bound.
