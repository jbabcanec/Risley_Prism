> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_PRESEED_RELEASE_2026_09_22.md)

# Larger-wedge polynomial-centered entry and higher remainder bounds

This note proves a limited but useful improvement at the existing physical
reference, without optical observations or recovery trials. The degree-four
reference was too inaccurate for the preseed's inverse amplification. A
degree-six or degree-eight reference gives certified entry at wedge scale
`epsilon=1/16` (largest nominal wedge about 0.45 degrees). Degree eight also
gives entry at `epsilon=1/8` (about 0.90 degrees).

The result retains an explicit local hardware prior. It does **not** prove
blind entry from the original full prior, recover the rotors, or establish a
useful-wedge full18 theorem. The six rotor quantities enter through a supplied
record-discrepancy budget. All twelve physical quantities vary. The improvement
from the earlier full18 example is not achieved by decreasing epsilon.

## 1. Declared reference and prior

Use the saved, independently recertified broad cubic coefficient box in
`experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json`,
last `startup_boxes` entry. Its twelve-coordinate order is

`alpha1,alpha2,alpha3,n1,n2,n3,d,g,px,py,sigma_x,sigma_y`.

The reference is the exact binary vector represented by

`(.1,.125,-1/12,1.4,1.5,1.6,100,6,0,0,0,0)`.

In particular, `-1/12` here names the saved binary approximation, not a
replacement exact rational. Actual wedge sines are `epsilon*alpha`.

Let `r` be the broad saved radius vector and declare the true physical
parameter to lie in `reference +/- r/2`. This is a prior supplied to the
algorithm, not a secretly assigned true parameter. Its distance radius is
0.05; gap radius is about 0.0287683; both source radii are about 0.00201238;
both beam-sine radii are about 1.61929e-5. This enlarges the old hardware and
source family by sixteen times and the old beam family by about 162 times.
Several remaining native parameter widths were already below 0.001 under
this prior. Distance and gap still require substantive contraction; these
results do not remove the narrow prior on the other hardware.

The fixed estimated speeds may lie within 5e-6 Hz of `(3.1,1.2,.1)`, in their
declared physical order. All fixed phases are allowed in the theorem. Error
from the unknown true rotors must be counted in the record budget below.

## 2. Uniform higher-order remainder

For fixed physical shape `beta` and independent rotor states `u in[-1,1]^3`,
write the exact analytic optical map as `f(tau,beta,u)` with wedge sines
`tau*alpha_i`. The existing audited rationalized Snell recurrence is evaluated
in the formal Taylor algebra at every `tau in[0,epsilon]`. If `a_(m+1)` denotes
its coefficient of degree `m+1`, it equals

`partial_tau^(m+1) f / (m+1)!`.

Consequently the degree-m Taylor polynomial at zero satisfies

`|f(epsilon)-T_m(epsilon)| <= epsilon^(m+1) sup |a_(m+1)|`.

The same formula applies after differentiation with respect to each shape
coordinate or rotor state. The map is analytic on the enclosing domain;
the code checks positive TIR, forward-transmission, vertical-component and
intersection-denominator margins throughout the interval. Formal Taylor
extraction and these parameter derivatives therefore commute. This is a
finite Taylor theorem, not an assumption that the remainder is its leading
term. Products of epsilon and the interval upper bounds are stored as exact
fractions. The interval recurrence retains the existing `ivx` A-fp contract.

On the entire broad box at epsilon1/16 the verified bounds are:

- Degree6: per-axis remainder <3.921759e-12; the sum over both axes of
  `sum_j |partial_beta_j R6| r_j` is <8.863050e-14; the corresponding sum of
  rotor-state derivatives is <5.502986e-11.
- Degree8: per-axis remainder <8.749295e-16; the weighted shape-derivative
  sum is <2.421517e-17; the rotor-state derivative sum is <1.579353e-14.

At the declared reference point, the respective errors are <3.877695e-12
and <8.629068e-16. The degree4 reference error bound is <1.893247e-8. These
new derivative bounds are available for a separate analysis of coupled
shape/rotor correction; this note does not claim that coupling is closed.

## 3. The observed-data affine preseed

Let `P` mean the original native200, real degree4 polynomial least-squares
projector followed by selection of the forty constant-through-cubic monomial
coefficients. Let `D` multiply each degree-j coefficient by `epsilon^j`, and
let `C` be the saved 12-by-40 physical preconditioner. Form

`beta_seed = beta_ref + C D^-1 [P y - P T_m(beta_ref)]`.

Every quantity on the right is supplied, observed, or computed. In
particular, no unknown true shape or true optical reference record is used.
The finite reference polynomial is calculated exactly from the declared
reference. Source and beam coordinates of the reference are zero only in
this proposal; all twelve coordinates are free in the true family and the
subsequent correction.

The high-degree reference must be projected on the **same native design**
as the observation. Dropping its degree>3 terms or using infinite-torus
orthogonality is incorrect. For example, at the DFT witness and zero phases,
`5*31=155=-45 modulo200` and `45=31+12+2`. The native x-axis projection of
`u1^5` contributes `-1/16` to the selected `u1*u2` monomial coefficient.
The y-axis contribution to that coefficient is zero at these phases.

`normal_reference_polynomial` generates all70 exact rational coefficients
through degree8. `project_reference_dft_zero_phase` merges their Gaussian
rational Fourier coefficients modulo200 before taking Chebyshev inner
products, so this concrete coefficient-only projector retains these aliases.
For general phases or perturbed speeds, the theorem requires the matching
native polynomial projector. Its numerical evaluation error is budgeted
below; the zero-phase fixture does not certify a general numerical executor.

## 4. Entry inequality and finite allowances

Define `Q(beta)=D^-1 P F(beta)` at the fixed estimated rotors. The correlated
sample-projector bound of `constructive_noise_release.py` gives, throughout
the broad box,

`|(I-C DQ) v|_i <= q_i r_i ||v||_r`.

It also supplies per-axis gains `g_ia` satisfying

`|C D^-1 P e|_i <= sum_a g_ia ||e_a||_infinity`.

These gains multiply C and the Chebyshev-to-monomial transformation before
taking absolute norms; they do not destroy the shared coefficient channels.

Suppose the unknown true shape is within `h*r` of the declared reference,
with `h=1/2`. Integrating the derivative bound along the segment from the
truth to the reference gives

`|beta_ref + C(Q(beta_true)-Q(beta_ref)) - beta_true|_i <= q_i h r_i`.

Let `eta` bound the combined per-axis observation error, rotor mismatch,
projection error and evaluation error of the finite reference polynomial.
Let `rho_a` bound its separately proved Taylor remainder. If the final
affine arithmetic has weighted error at most `a`, then

`|beta_seed-beta_true|_i/r_i <= q_i h + sum_a g_ia(eta+rho_a)/r_i + a`.

Adding h bounds its distance from the declared reference. A strict result
below1 proves entry into the outer correction box. The truth appears only
in this proof comparison, not in the estimator.

For the entire halfbox, all phases, estimated-speed radius5e-6 Hz, hard
combined record budget `eta=1e-10`, and weighted final arithmetic budget
`a=1e-6`, the checked seed fractions of the outer box are:

- epsilon1/16, degree6 reference: <0.765667.
- epsilon1/16, degree8 reference: <0.761288.
- epsilon1/8, degree8 reference: <0.953315.

For comparison the degree4 reference bounds exceed22 and87 respectively;
the control explicitly records these failures. At epsilon1/8 the degree6
reference also fails the chosen budget (fraction>1.025). Increasing the
reference degree, rather than shrinking the wedge, is what closes entry.

The 1e-10 allowance concerns entry, not final0.001 accuracy. It may be divided
among measurement, clock, rotor and numerical errors, but this note does not
establish those components. The final arithmetic budget is an explicit
condition, not an already validated implementation claim. Once a seed is
inside the broad box, a separate self-map/convergence argument is needed;
mere entry does not prove global or joint18 convergence.

## 5. Reproducible scope

Run `python experiments/constructive_preseed_release_control.py`. It:

- Recertifies the saved coefficient preconditioner and its broad box.
- Checks the exact reference's thirteen linear/cubic coefficients against
  the independently derived cubic recurrence, and checks odd parity.
- Checks native finite-grid projection and the explicit alias above.
- Bounds degree4/6/8/10 reference remainders and broad degree6/8 derivatives.
- Composes the finite entry inequalities with exact rational arithmetic.

Results and source hashes are saved in
`experiments/results/constructive_release_2026_09_22/preseed.json`. No optical
record was generated, loaded or fitted. No full-prior, blind-rotor or
full18 release claim is made, and the older frozen certificate files remain
unchanged.
