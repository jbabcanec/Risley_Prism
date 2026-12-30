> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_FULL18_TOLERANCES_2026_09_22.md)

# A finite tolerance chain for a restricted full18 family

September 22, 2026. All the previously missing tolerance links now compose
for one explicitly declared local family: data-derived rotor entry,
physical preseed entry, correction of all eighteen coordinates, arithmetic,
finite stopping, native output conversion, and a final full-record residual
bound. Global uniqueness remains deferred.

**The constants are not practical operating specifications.** The complete
example uses wedges around 0.00000043 degrees, a strong local hardware and
frequency prior, and total input position discrepancy at most 1e-40 per
axis. These are sufficient bounds from this proof, not necessary precision
requirements for the inverse problem. No optical observation record was
generated, read, fitted or validated, and execution time on such a record
has not been benchmarked.

The [previous tolerance note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_TOLERANCES_2026_09_22.md) proves
a substantially larger-wedge result with fixed rotors. The present result
closes the finite all-coordinate chain by accepting a much smaller family.
It does not extend the 0.45-degree result to blind full18 recovery.

## 1. Exact scope and numerical conclusion

Use the original 200 ideal timestamps t_k=k/20 and both observed axes. The
exact guarded mathematical forward model has the same ordered prisms,
thickness 3 and initial source distance 6 as the construction. The binary64
center and full-precision radii in the saved coefficient certificate define
the parameter family; displayed decimals are descriptive.

The shape coordinates are beta=(alpha1..3,n1..3,d,g,px,py,sigma_x,sigma_y),
with physical wedge sines A=epsilon*alpha and beam sines sigma. Choose
epsilon=2^-24. The reference values are

```
alpha=(0.1,0.125,-1/12), n=(1.4,1.5,1.6), d=100, g=6,
px=py=sigma_x=sigma_y=0.
```

Hardware and source coordinates range over 1/32 of the previously certified
outer box, whose distance radius is 0.1. Both beam sines range over an
outward enclosure of [-1e-7,1e-7]. In particular, true d varies by 0.003125
and g by about 0.001798. All twelve shape coordinates vary independently.

The true frequencies range over (3.1,1.2,0.1) plus/minus 5e-6 Hz in each
coordinate, with their physical labels fixed. Each native phase ranges
over [-17,17] degrees. The frequency prior is already narrower than the
0.001 native accuracy target. This is a restricted prior with eighteen
varying coordinates, not localization from the original full18 prior.

The input hypothesis is

    |y_k,axis - F(theta_true)(k/20)_axis| <= 1e-40.

It includes measurement, timestamp, model and input-representation errors.
It is not a statistical standard deviation. The existing floating optical
generator or a binary64 observation array cannot be assumed to satisfy it.

Under these hypotheses, the composed finite construction has the following
certified bounds:

- Seven selected native samples give a data-derived Prony initialization.
  Thirty-five quartic frequency updates reach the required rotor accuracy.
- The physical preseed, including numerical execution error, lies within
  0.868 of the outer shape box. Its distance from the unknown true shape in
  the radius-weighted norm is below 0.899.
- Forty simultaneous shape/rotor correction steps, each using eighty
  finite frequency updates, give every native-coordinate error below
  **2.574e-9**, including final angle conversion.
- The final physical record differs from the supplied record by less than
  **2.074e-10 per coordinate**, so it satisfies an explicitly declared
  output compatibility tolerance of **1e-9**.

The last two tolerances are distinct. The proof does **not** claim that the
returned noisy-data candidate has residual at most the input noise 1e-40.
All error bounds refer to the unknown generating member of the declared
family; distant compatible explanations remain outside this local result.

## 2. Finite data-derived entry

The [rotor entry proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ROTOR_ENTRY_2026_09_22.md) uses samples
0,24,48,72,96,120,144. First differences remove the unknown constant source
term. A three-by-three Prony recurrence and three certified cubic roots
identify the frequency branches using fixed declared windows. No true
frequency is supplied to the estimator. Exact root-separation and
Vandermonde bounds certify its initial error.

The full 129-column quartic frequency fit then has an explicit local
Gauss-Newton error recursion. On this family's coefficient envelopes,
leading amplitudes, nuisance harmonics, sampling singular values and the
frequency Jacobian all satisfy its hypotheses. The supplied record is the
only fitting input; true parameters appear solely in the uniform proof.
Signed phase extraction uses the native phase sector, with the negative
third wedge handled by its signed branch.

The [physical preseed proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_PRESEED_ENTRY_2026_09_22.md)
then applies the normal cubic quintic and explicit hardware formulas to
the observed projected coefficients. Unknown beam incidence, source
positions, optical remainder, rotor mismatch and coefficient arithmetic
are all included. A continuation argument bounds departure from the
matching normal inverse, without assigning the true hardware as a seed.
The actual initializer isolates a unique observed root in [1.599,1.601].

Its accepted effective record budget is epsilon^3*2.5e-11, apart from
the separately bounded optical Taylor remainder. The aggregate control
checks that measurement error, certified rotor mismatch and coefficient
arithmetic fit inside this allowance. Sixty-four exact root bisections
and 192-bit explicit-formula evaluation meet the separate readout budget.
The two source proposals are projected constants; zero beam is only an
initial proposal, with both beam variables subsequently updated.

The scale epsilon is a fixed analysis/chart scale for this family, not a
true wedge supplied to the initializer. The unscaled cubic formulas return
the same n,d,g and the physical A values; the correction represents those
unknown A values in normalized alpha coordinates.

## 3. Removing rotor bias by subtracting the optical remainder

Permanently freezing the first rotor estimate would retain its fifth-order
optical bias. Instead let F4 be the exact degree-four Taylor polynomial in
wedge scale and R4=F-F4. At each outer iteration, perform both operations
from the previous state:

1. Update shape using the exact physical residual and the preconditioned
   degree-four projection at the current fixed rotor estimate.
2. Refit the rotors to y-R4(current shape,current rotors), starting from
   the previous rotor estimate and using its cached frequency neighborhood.

The second record equals the true quartic record plus measurement error
and the difference between the true and estimated optical remainders.
That remainder difference shrinks with the parameter error. It is not
treated as an irreducible observation noise floor.

The mathematical proof uses exact maps; the next section budgets their
actual finite arithmetic. Fourier rotor fits use the zero column-phase
gauge with centered time. Any nonzero column-phase gauge must be restored
when reading the physical phases. Physical polynomial projection uses the
current estimated phases and retains exact polynomial reproduction.

This is a certified variant of the construction. Its validated arithmetic
kernels and proof controls are implemented; the earlier binary64
`constructive_inverse.py` driver does not yet execute this complete variant,
and `solve18` has not been changed or certified by this work.

## 4. The coupled error inequalities

Let r be the outer twelve-shape radii, and define

    a = ||beta-beta_true||_r,
    b = max_i |delta midpoint phase_i| + 40 max_i |delta N_i|.

Since 2*pi*(199/40)<40, each rotor-angle error at any native timestamp is
at most b. Put w=epsilon^2*1e-12 and use the joint error norm max(a,b/w).

Let G be the largest preconditioned shape-noise gain divided by its
parameter radius, and L bound the sum of the three rotor-state derivatives
of the physical output per axis. The fixed-current-rotor shape theorem
gives

    a_next <= q_shape*a + G*L*b + G*eta + arithmetic_shape.

This comparison uses the same fixed projection on both shapes. Changes
in the projection between outer iterations are therefore accounted for
through the current rotor error; no derivative of a changing projection
has been silently discarded.

Uniform fifth-order interval AD supplies

    S = sum_axis,j sup|partial R4/partial beta_j| * r_j,
    U = sum_axis,i sup|partial R4/partial u_i|.

Thus the complex record perturbation after remainder subtraction is at
most 2*eta+S*a+U*b+2*arithmetic_tail. The finite rotor-refit theorem yields

    b_next <= (2112/epsilon)*(2*eta+S*a+U*b+2*arithmetic_tail)
              + arithmetic_and_finite_rotor_steps.

The conservative additive rotor execution bound is

    1700*a_step + 1400*(1e-7)*5^(-n) + .501*a_coefficient + a_phase.

Here a_step bounds each frequency update's Euclidean error, a_coefficient
bounds coefficient error normalized by epsilon, and a_phase is in radians.
The exact rational implementation sets n=80 for every outer refit.

In coordinates (a,b/w), the nonnegative error matrix is

    M = [[q_shape, G*L*w],
         [2112*S/(epsilon*w), 2112*U/epsilon]].

Its row sums are less than 0.177684 and 0.002610 respectively. Consequently
the joint error contracts by a factor below 0.178, up to the explicit
noise/arithmetic forcing. The proof is an error-to-truth recursion; it
does not claim a pairwise Lipschitz bound or global injectivity for the
whole implemented algorithm.

The initial joint error is at most 0.898271. A target-centered joint ball
of radius 0.95 remains inside the outer shape box because the true shape
has center-relative radius at most 1/32. The aggregate control checks its
invariance with forcing included. It also checks every cached frequency
start in the **Euclidean** 1e-7 Hz refinement ball, using sqrt(3)<2, and
checks the record perturbation and energy hypotheses at every subsequent
refit. The true quartic record is unchanged by the remainder subtraction.

For finite stopping, the exact rational two-component recurrence

    e_(k+1) <= M e_k + forcing

is evaluated forty times. The two forcing channels are retained separately;
replacing both by their maximum would lose useful cancellation in the
parameter-to-output bounds. Forty is a sufficient stopping count for this
certificate, not a measured runtime or an optimal count.

## 5. Numerical execution and native output

The [arithmetic proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ARITHMETIC_2026_09_22.md) uses exact
Python integers/rationals and dyadic interval endpoints. Square roots use
integer square root; pi uses Machin's formula with rational alternating-
series bounds; sine, cosine and arctangent use enclosed finite series.
No unverified libm or floating matrix-solve error is assumed away.

The complete case uses:

- 384 fractional bits for Prony, Fourier designs, full frequency
  Gauss-Newton and phase readout; matrix operations and solves are rational.
- 256 fractional bits for physical correction and remainder subtraction.
  Whole-domain operation-width bounds certify their error without generating
  any observation record. The error of the subtracted remainder is charged
  as a perturbation of the subsequent fitting record.
- 192 fractional bits and 64 exact bisections for the physical preseed's
  explicit readout and last-index root.
- A validated monotone inverse-sine conversion with native angle error
  at most 1e-20 degrees for final wedge and beam angles.

The output conversion uses a monotone turn interval [-1/8,1/8] on which
the sine derivative exceeds 4. If a sine enclosure straddles the desired
value, that derivative gives a smaller inverse enclosure; the algorithm
does not guess the sign. Exact controls at sine values 0 and plus/minus1/2
verify inclusion of 0 and plus/minus30 degrees. Its coordinate and
full-record effects are included in the final bounds.

The exact rational linear solves have finite integer sizes, but their
execution cost on a complete optical inversion has not been benchmarked.
This certificate does not validate the older NumPy/Torch solver or claim
that its binary64 outputs meet these arithmetic budgets.

## 6. Compatibility, clock and practical interpretation

The final full-record bound is obtained from the uniform physical
derivatives and the two separate final error bounds, plus the input
discrepancy and output conversion. It covers every original sample and
axis, not only the projected equations. Physical branch margins hold on
the entire containing shape/rotor domain.

The input noise hypothesis and returned-output compatibility allowance
must remain distinct: here they are 1e-40 and 1e-9 respectively. The
computed sufficient residual bound is below 2.074e-10. Nothing here
asserts that an arbitrary noisy record can be fit to zero residual.

The clock-to-position transfer is also explicit. Assigning the entire
1e-40 input budget to timestamp error gives the clock-only allowance saved
in `end_to_end.json`. Other measurement/model errors consume the same
budget. This extremely restrictive sufficient allowance is not a lower
bound on the timing accuracy needed by every possible inverse method.
Accurate nonideal timestamps require recertifying their sampling geometry.

The complete tolerance chain is therefore a finite mathematical result
on a nonempty local family, with all eighteen coordinates varying. Its
strong prior, tiny wedges and severe noise requirement prevent calling it
a practical solution of the original full-prior research problem. The
remaining practical work is to enlarge the certified family, preserve
more correlation in the bounds, reduce error amplification and establish
usable computation on actual observations. Global uniqueness remains later
work, as requested; no finish-line T5 closure is inferred from this result.

## 7. Reproduction and audit

New bounded controls, run from the repository root:

```
python experiments/constructive_rotor_entry_control.py
python experiments/constructive_preseed_entry_control.py
python experiments/constructive_arithmetic_control.py
python experiments/constructive_error_budget_control.py
python experiments/constructive_end_to_end_tolerances_control.py
```

The aggregate report is
`experiments/results/constructive_tolerances_2026_09_22/end_to_end.json`.
It records the precise family, error allowances, arithmetic certificates,
initial entry, joint recurrence, native output bounds, compatibility bound,
and source hashes. The complete-chain control recomputes its physical,
rotor and arithmetic envelopes; it does not promote an unverified numerical
fit into a certificate. Independent reviews checked the Prony/GN constants,
physical preseed continuation, arithmetic propagation, joint recurrence,
and final composition. All controls are algebraic, polynomial or interval
envelopes. No optical records, archived recovery campaign, manuscript edit
or commit was used.
