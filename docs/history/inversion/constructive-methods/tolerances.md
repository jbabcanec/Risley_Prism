> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_TOLERANCES_2026_09_22.md)

# First finite tolerances for the constructive inverse

Subsequent update: the [full18 finite tolerance chain](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_FULL18_TOLERANCES_2026_09_22.md)
now closes the listed initialization, rotor, arithmetic, stopping and output
links on a much smaller declared family. Its extreme wedge/noise requirements
do not upgrade this note's 0.45-degree fixed-rotor case to blind full18 recovery.

September 22, 2026. This extends the [cubic construction](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md)
with explicit deterministic bounds. Global uniqueness remains deferred.
The strongest new result is a **local, twelve-parameter physical-record
recovery guarantee with the six rotor coordinates fixed exactly**. It is
not yet a tolerance theorem for blind full18 recovery.

For one declared family with largest nominal wedge about 0.45 degrees,
position errors bounded by exactly 1/10^12 imply errors below 0.000394 in
each of the twelve native shape coordinates. The correction contracts by
at most 0.503 in a specified weighted norm. This is a rigorous finite
example, but the precision allowance is very restrictive. No optical
observation records were generated, read, fitted or validated in this work.

## 1. Contract and coordinates

The physical model is the ordered, guarded mathematical ray map used in
the construction. A prism has thickness 3; the initial propagation length
is 6. The record contains both position coordinates at the original 200
ideal timestamps t_k=k/20. No statistical error assumption is used.

Write A_i=epsilon*alpha_i, where A is wedge sine. The twelve internal
coordinates are

```
beta = [alpha1, alpha2, alpha3, n1, n2, n3,
        d, gap, px, py, sigma_x, sigma_y].
```

Here sigma is beam-angle sine. Native wedge and beam angles are measured
in degrees. Distances and positions use the model's distance units, and
glass indices are dimensionless. Comparing each native-coordinate error
with 0.001 does not assign a common physical unit to these quantities.

The reference is alpha=(1/10,1/8,-1/12), n=(1.4,1.5,1.6), d=100,
gap=6, and zero source positions and beam sines. Interval certificates
use the explicitly saved **binary64 center**, with rational-reference
rounding checked separately. The full-precision stored center and radii,
not rounded values in this note, define each certified box. Sources and
beam directions vary throughout those boxes: neither source position nor
beam direction is assumed known exactly. The declared near-zero family
is still an explicit local prior.

All interval calculations follow the repository's ivx A-fp contract.
The physical certificates use outward rational operations and square
roots, with no libm trigonometric or BLAS error assumptions. Binary
preconditioners are proposals whose effects are interval-checked. This
certifies mathematical maps, not floating-point execution of an inverse.

## 2. Rotor conditioning and coefficient extraction

At the exact speeds N*=(31/10,6/5,1/10) Hz, the 129 degree-four frequency
labels occupy distinct DFT bins modulo 200. Their normalized complex
sampling matrix is exactly orthonormal. For the matrix-difference bound,
use centered times tau_k=(k-99.5)/20 and columns
V(N)_{km}=exp(2*pi*i*tau_k*m.N)/sqrt(200). This frequency-dependent column
rephasing leaves singular values unchanged. Exact enumeration and
elementary trigonometric enclosures give

    ||V(N)-V(N*)||_2 <= 522 ||N-N*||_infinity.

Thus a speed neighborhood of radius **0.0005 Hz in each coordinate** has
singular values between 0.739 and 1.261 and condition number below 1.707.
This also applies to the 35 normalized tensor-Chebyshev polynomial columns
at arbitrary fixed phases. It is a conditioning neighborhood, not an
allowed recovered-speed error for the complete inverse.

The projected Gram matrix for three unit-amplitude leading frequency
directions exceeds 0.664 I at the witness, and 0.407 I throughout a
1e-5 Hz neighborhood. Amplitude scaling, higher optical terms and seed
entry remain separate obligations; this is not a certificate for the
full nonlinear frequency objective.

Projection bounds separately propagate hard position noise, optical tail,
speed error and midpoint-phase error. At the exact DFT witness the
conservative monomial coefficient row caps used below are 25, 16, 36 and
8 for degrees zero through three. The sharper squared row norms and exact
rotor-mismatch formula are recorded in the
[rotor tolerance note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ROTOR_TOLERANCES_2026_09_22.md).

## 3. Finite algebraic preseed and nonlinear coefficient neighborhood

The source-independent normal-incidence quintic readout now has a
finite interval certificate. For its eight selected coefficients,

    |delta linear coefficient| <= 16 eta,
    |delta selected cubic coefficient| <= 8 eta,
    eta = 1e-10,

every allowed coefficient tuple has exactly one last-index root in
[1.599,1.601]. Uniform implicit differentiation and interval propagation
bound all eight recovered hardware errors strictly below 0.001. The
largest bound is about 0.0009274 degrees in the second wedge. These are
coefficient-input tolerances at the specified normal-incidence witness;
optical tails, unknown beam directions, rotor errors and numerical root
evaluation have not been folded into that preseed theorem. See the
[finite preseed proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NORMAL_CUBIC_TOLERANCES_2026_09_22.md).

For the full forty-row cubic coefficient map G, an interval Jacobian
certificate now covers all twelve shape coordinates. A fixed binary
12-by-40 matrix C defines

    T_z(beta) = beta + C [z-G(beta)].

The fine box has distance radius **0.000499**, and other radii proportional
to the certified coefficient sensitivity scales. Its weighted contraction
bound is 0.000884258. Every native-coordinate radius is strictly below
the exact rational 0.0005; hence any two points in that box differ by
strictly less than 0.001 in every native coordinate. Center coefficient
rounding is included when data are centered at the saved coefficient
midpoint. For epsilon=1/16 its coefficient-noise allowance is more than
2.55e-12 under the stated degree-dependent caps.

Larger boxes are also certified: distance radii 0.05 and 0.1 give cubic
contraction bounds below 0.089 and 0.178 respectively. They provide local
starting regions whose widths exceed the desired final accuracy.

For arbitrary off-image coefficients, the guaranteed fixed point solves
C[z-G(beta)]=0. It need not solve all forty coefficient equations.
Compatible in-box solutions are unique, and G is injective on these boxes.
This fixed-preconditioner proof is separate from the prototype's numerical
all-row Gauss-Newton coefficient inverse.

## 4. Bounding the omitted optical terms

`constructive_tail_bounds.py` expands the exact ray map in wedge scale
through degree five about every scale tau in [0,epsilon]. Each series
coefficient carries interval derivatives in all twelve shape coordinates.
The rotor states independently range over [-1,1]^3, so the envelope covers
every phase and time. Physical branch margins are verified throughout.

An algebraically equivalent Snell formula preserves an essential
cancellation in these interval calculations. With incoming air sine a,
surface sine s=tau*alpha*u, c=sqrt(1-s^2), and B=sqrt(n^2-a^2), put

    q = a*c+B*s,        R = sqrt(1-q^2),
    T = B*c-a*s.

The outgoing air sine is exactly

    a_out = a + (n^2-1)*s/(T+R),

because T^2-R^2=n^2-1. Positive branch and denominator margins justify
the rationalization. This avoids losing the cancellation in q*c-R*s.
Propagation then uses the same guarded geometric map as the construction.

If M5 bounds the fifth Taylor coefficient over the scale interval,
Taylor's integral remainder gives

    |R4| <= epsilon^5 M5,
    |D_beta R4| <= epsilon^5 M5,beta.

The AD derivative envelope is valid uniformly on the shape box because
the guarded analytic branch is maintained throughout. A separate declared
small reference box yields per-axis remainder bounds about 2.066e-5 at
epsilon=1/4 and 1.894e-8 at epsilon=1/16. These values are not reused on
different shape boxes: the composition recomputes every remainder and
derivative bound on its actual certificate box.

Independent exact checks cover the Snell identities, a one-active-prism
series through degree five and its shape derivatives, and mixed three-prism
linear/cubic coefficients. Invalid subnormal scale handling is refused.
No sampled optical forward record is used for these checks.

## 5. Conditional physical-record correction

Fix the exact rotor speeds N* and arbitrary exact phases. Let P extract
the forty degree-at-most-three coefficients after projecting the record
onto degree-four rotor polynomials, and let D_epsilon scale each
coefficient by epsilon to its degree. The exact mathematical record map
satisfies

    Q(beta) = D_epsilon^-1 P F_epsilon(beta) = G(beta)+E(beta).

The fourth-degree term is removed exactly by extraction; the bounded
fifth-order remainder contributes E. Interval products give a nonnegative
matrix M bounding |I-C DQ|, using

    |I-C DQ| <= |I-C DG| + |C| |D_beta E|.

For outer radii r, q=max_i (M r)_i/r_i < 1 proves contraction of

    T_y(beta) = beta + C D_epsilon^-1 P [y-F_epsilon(beta)].

This also proves local injectivity of the complete physical record with
respect to the twelve shape parameters at these fixed rotors. It does
not require the whole optical Taylor remainder to be smaller than the
measurement noise: correction uses the exact full physical map.

At epsilon=1/16, the fine box has q<0.325 and a nominal-record allowance
eta_nominal>1.723e-12. At epsilon=1/32, q<0.082 but the allowance shrinks
to about 2.931e-13. Smaller wedges improve this contraction bound while
making parameter recovery more sensitive to position errors.

At epsilon=1/8 the fine-box bound is q>1.32 and is inconclusive. This
does not prove divergence, nonidentifiability or impossibility at that
wedge size.

The physical nominal allowance is centered on the **exact, unevaluated
record F(center)**. It is not centered on the saved cubic coefficient
midpoint; confusing these would omit the optical tail's center shift.
Numerical forward/projection error still needs its own budget.

## 6. Uniform accuracy over an inner family

Let g_i bound the effect of unit hard position noise on coordinate i
after C D_epsilon^-1 P. Define the certified nominal allowance by

    eta_nominal <= min_i [r_i-(M r)_i]/g_i.

For any unknown true beta* in center plus/minus r/2, its own half-size
box beta* plus/minus r/2 lies inside the certified outer box and contains
the common starting center. If eta<=eta_nominal/2, then

    M(r/2)+g eta <= r/2.

Consequently T_y maps that target-centered box into itself and converges
from the common center. The limit obeys

    ||beta_hat-beta*||_r
      <= eta max_i(g_i/r_i)/(1-q).

Multiplying by saved native-coordinate radius bounds gives native errors;
angle derivative bounds cover the entire outer box. The target-centered
box is used only in the proof: the algorithm starts from the same nominal
center for every member of this family.

For the **broader distance-radius-0.1 box at epsilon=1/16**:

- q <= 0.502587 and eta_nominal >= 2.56054e-10.
- The true distance may vary by at least 0.05 around 100; all other shape
  coordinates vary simultaneously in their saved inner half-ranges.
- Under a hard per-coordinate position error of exactly 1/10^12, distance
  error is below 0.000393017 and gap error below 0.000226129.
- Each wedge-angle error is below 9.52e-7 degrees; each glass-index error
  is below 3.958e-6; source-position errors are below 1.582e-5; beam-angle
  errors are below 7.293e-6 degrees.

Thus every one of these twelve native errors is strictly below 0.001.
The initial distance uncertainty exceeds the target substantially; this
result is not obtained by assuming the answer is already known to 0.001.
The exact decimal noise target is enclosed upward before interval use,
and returned error bounds are compared with rational 1/1000 exactly.

This certifies convergence and accuracy of an exact projected iteration.
A fixed point on noisy data need not fit every original observation within
eta. Whole-record compatibility, finite iteration termination and floating
evaluation of this map require separate validation.

## 7. Clock transfer and unfinished links

Interval rotor-state derivatives also bound velocity. The implementation
uses 2*pi<8 to obtain

    |position error from time mismatch|
      <= 8 delta_t sum_i |N_i| sup |partial F/partial u_i|.

At the broader epsilon=1/16 box, assigning the entire nominal self-map
allowance to timestamp mismatch gives a sufficient limit about 2.223e-11
seconds. This uses the larger nominal allowance, not the 1e-12 accuracy
example's budget; it must not be presented as that example's clock tolerance.
Reported clock limits are conservative transfer conditions, not necessary
hardware specifications. Accurately modeled timestamps need no such ideal-
grid mismatch allowance, but their altered projection needs verification.

The remaining links for a practical blind full18 tolerance theorem are:

1. Bound data-only rotor initialization and refinement sufficiently to
   reach a certified frequency/phase neighborhood.
2. Carry rotor errors through the complete physical inverse/correction
   map. The known-rotor twelve-parameter result cannot silently absorb them.
3. Prove that the algebraic preseed, including unknown-beam and optical-tail
   perturbations, reaches a physical correction box of adequate size.
4. Bound actual model, projection, root-solving and iteration arithmetic,
   plus stopping error, within the extremely small total error budget.
5. Validate against actual optical observations when such work is authorized.

Global exclusion of other explanations is outside this immediate milestone.
The first finite constants establish a foothold and expose a precision
bottleneck; they do not establish a useful full-prior operating range.

## 8. Reproduction and evidence

Run from the repository root, in the following order when refreshing all
component certificates (the cubic sensitivity input is an existing control):

```
python experiments/constructive_rotor_tolerances_control.py
python experiments/normal_cubic_tolerances_control.py
python experiments/physical_jet_tolerance_control.py
python experiments/constructive_tail_tolerance_control.py
python experiments/constructive_tolerance_bridge_control.py
python experiments/constructive_tolerance_ledger.py
```

The ledger is an aggregate with input/source SHA-256 hashes and explicit
coverage conditions. It does not replace the proofs or rerun the component
controls. Results live in `experiments/results/constructive_tolerances_2026_09_22/`,
with the rotor, preseed and coefficient reports linked from that ledger.
Independent audits checked the rationalized tail, projection constants,
local-map composition and inner-family argument. Historical recovery counts,
the manuscript, and the immediate verified optical-reconstruction status
are unchanged.
