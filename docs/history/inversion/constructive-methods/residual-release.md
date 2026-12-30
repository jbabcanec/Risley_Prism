> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_RESIDUAL_RELEASE_2026_09_22.md)

# Finite scan compatibility at attainable input noise

The new compatibility construction accepts hard per-axis input discrepancy
**1e-5**, on the stated local hardware/frequency prior, and guarantees a
physical output scan residual below **1.624645e-5**. The declared output
tolerance is **1.7e-5**. Input and output tolerances are deliberately
different; this does not prove residual at most1e-5 for every allowed input.

The construction uses an observed DFT phase readout followed by **one
constrained linear program**. It does not require the earlier tiny-noise
parameter inverse, an invertible physical Jacobian, or true-parameter
accuracy. It seeks one physical explanation compatible with the scan.

This remains a mathematical guarantee with explicit execution allowances.
No optical record was generated, read, fitted or validated, and no optical
linear program was run. A separate affine-program implementation has been
checked on nonoptical rational controls. The full original hardware/frequency prior is not
covered. The1e-5 noise level is the current provisional research benchmark,
not a supplied detector specification.

## 1. Domain and construction

Use the exact physical model on the200 native times t=k/20, two axes. The
wedge scale is epsilon=1/16, with largest nominal wedge about0.45 degrees.
True shape parameters lie in the inner half of the existing broad box.
In particular, distance may vary by0.05 and gap by about0.02877; the other
hardware and beam priors remain narrow. Rotation speeds lie within5e-6 Hz
of the declared ordered witness(3.1,1.2,0.1). Native phases lie in[-17,17]
degrees, and the wedge signs/order are declared.

Initialize shape at the declared prior center and frequencies at the
declared witness. Read the three signed centered DFT fundamental phases
from the observations. Their exact finite leakage bounds include unknown
hardware/beam contributions, the optical quartic remainder, measurement
error, and the stated coefficient/phase arithmetic allowances. The signed
fundamental disks exclude zero, and the phase unwrapping branches are
certified. No local Gauss-Newton noise gate is needed for this readout.

At input error1e-5, the largest midpoint phase-error radius is below
8.154464e-5 radians. These three data-derived phase-error radii, the known
speed-error radii5e-6 Hz and the half-box shape radii form a box of18
allowable corrections around the reference. The unknown true system lies
inside that correction box.

The returned ideal candidate also stays inside the original native prior.
The control explicitly checks every glass, distance, gap, source, beam,
wedge and speed bound. Its native phase is bounded by17 degrees plus twice
the DFT midpoint-phase error and twice the frequency-to-origin phase shift;
the resulting bound is below18 degrees. Output rounding must preserve
these certified margins.

Form an affine approximation to the exact physical record at the reference.
Then minimize its maximum absolute discrepancy from the observations,
subject to the correction box. This is a convex problem with19 variables:
18 corrections and one residual bound. There are800 sample inequalities,
plus the36 coordinate bounds. No rank or inverse-Jacobian assumption is
needed. A rational affine surrogate and a rational input record give an
ordinary rational linear program.

## 2. Compatibility lemma

Let x0 be any physical reference, B its allowed correction box, and suppose
the true generating system is x0+d_true with d_true in B. Let

    A(d) = F(x0) + DF(x0)*d,
    |F(x0+d)-A(d)|_infinity <= R  for every d in B.

Let a computable affine surrogate A_hat satisfy
|A_hat(d)-A(d)|_infinity<=a uniformly on B. Suppose an LP solution d_hat is
box-feasible and its objective is within g of the minimum affine objective.
The true correction is feasible with objective at most eta+R+a. Therefore

    |y-F(x0+d_hat)|_infinity <= eta + 2*(R+a) + g.

An additional hard forward error o from output representation gives

    output_residual <= eta + 2*(R+a) + g + o.

The proof does not estimate d_hat-d_true. It continues to hold when hardware
directions are poorly observed or not locally identifiable. This is why
the finite-noise parameter ambiguity does not obstruct this construction.

For strict compatibility with a chosen target, a posteriori validation can
use the actual returned step. If its validated affine residual is rho and
its direction-specific Taylor remainder is R_step, then

    rho + R_step + a + o <= target

certifies that target. In particular, a target equal to the input noise eta
requires this actual slack. Failure of the inequality is inconclusive; it
is not a proof that no compatible physical system exists. LP optimality is
unnecessary for this a posteriori check.

## 3. Exact physical Hessian bound

`physical_second_order_box` evaluates second-order interval AD of the
exact rationalized Snell/propagation formulas. Its15 variables are the
twelve shape coordinates and three independent rotor states u_i in[-1,1].
The enclosure covers every phase and timestamp, without producing an
optical observation record. TIR, forward branches and every propagation
denominator have strictly positive certified margins.

Let d_j bound a shape correction, p_i a midpoint-phase correction and f_i a
frequency correction. Define b_i=p_i+2*pi_upper*(199/40)*f_i, and
D=(d_1,...,d_12,b_1,b_2,b_3). On each axis the remainder bound is

    R_axis <= (1/2)*sum_ij sup|F_ij|*D_i*D_j
               + (1/2)*sum_i sup|F_u_i|*b_i^2.

The first term is the physical Taylor remainder in shape/rotor-state
coordinates. The second explicitly includes the trigonometric chain
remainder |u(theta+h)-u(theta)-u'(theta)h|<=h^2/2. Thus the affine map is
the true18-coordinate phase/frequency affine approximation; rotor-state
linearity has not been assumed.

For the direct correction box above, R is below3.103221e-6. The control
accepts the following separate hard execution allowances:

- DFT coefficient error at most1e-8 in the normalized coefficient units;
- phase readout error at most1e-8 radians;
- affine-surrogate error a<=1e-8 uniformly on the correction box;
- LP objective gap g<=1e-8;
- output-representation forward error o<=1e-8, preserving the physical domain.

Together with eta=1e-5, these give output residual below1.624645e-5.
The allowances are **premises**, not claims that a solver has already been
executed or that ordinary floating optical-model parity meets them. The
affine allowance can be checked using an interval reference value and
Jacobian: value error plus the sum of Jacobian-entry errors times step
radii must stay below a. The implemented
[`affine_compatibility_lp.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/affine_compatibility_lp.py)
checks the LP gap with exact rational arithmetic: it clips the proposed
step to the exact box, computes its residual, normalizes a proposed dual
vector to l1 norm at most1, and subtracts the exact box support function
from the dual objective. Their difference bounds the optimality gap
without trusting optimizer status, rank, or feasibility tolerances.
The proposed dual may come from HiGHS, but its certificate is independent
of HiGHS. A failed gap check is inconclusive. This supplies a callable
certificate for g, not a guaranteed execution time or a guarantee that
every numerical proposal passes. The output forward allowance likewise
requires validation.

## 4. Stronger residual after the earlier parameter-recovery theorem

There is a separate post-correction result. The initialized joint14
parameter theorem already encloses the error of its returned state.
Use that error box as B, retaining all eighteen individual radii. The
physical Hessian then gives R<=5.602613e-10. With exact affine/LP/output
operations, one constrained affine correction gives scan residual below
**1.128153e-9**, instead of the older4.454121e-5 coordinatewise derivative
bound. This post-correction still inherits the joint14 input-noise premise
7.629586e-12; the direct1e-5 construction above does not use it.

The post-correction can change the hardware within its allowed step box.
Its conservative native parameter errors may therefore be **twice** the
original bounds; distance error may reach0.0018. The new1.128153e-9 scan
bound must not be combined with the old0.0009 distance guarantee as though
both had been proved for the same returned candidate. The post-corrected
system remains inside the original native parameter prior.

## 5. Reproducible evidence and limits

Run `python experiments/constructive_residual_release_control.py`.
The report is `experiments/results/constructive_release_2026_09_22/residual.json`.
It contains the interval gradient/Hessian enclosure, branch margins,
DFT disks, both correction boxes, both residual bounds, arithmetic
allowances, successful/inconclusive strict-target controls and source hashes.

Eighteen independent flat-interface controls check exact beam gradients
and mixed geometry/glass derivatives. For zero wedge and zero beam sine,
the exact beam derivative is6+2g+d+sum(3/n_i), its distance/gap mixed
derivatives are1 and2, and its mixed glass derivative is-3/n_i^2. The
interval implementation encloses every identity.

The independent
[`affine_compatibility_lp_control.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/affine_compatibility_lp_control.py)
checks singular examples and a400-row,18-column rational affine fixture.
The fixture's certified objective gap is below4.16e-16. These are
nonoptical controls; they do not certify an optical surrogate or replace
the per-input arithmetic and output checks.

The remaining restriction is prior localization, plus actual validated
execution. This proof neither expands the hardware family to the original
full prior nor overcomes the demonstrated finite-noise obstacle to
recovering the true distance to0.001. It shows that scan compatibility can
be obtained without paying that parameter-recovery precision cost.
