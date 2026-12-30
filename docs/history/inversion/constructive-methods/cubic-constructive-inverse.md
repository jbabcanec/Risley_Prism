> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md)

# A source-independent cubic construction from the native moving record

September22,2026. This extends the constructive priority recorded in DIARY.md:
find one admissible full18 explanation first; global uniqueness is deferred.
The eventual T5 all-competitor gate remains OPEN. This note proves a larger
scoped constructive class and records an executable polynomial control, not
full-prior recovery or a successful optical recovery trial.

## 1. What changed

The quadratic normal-incidence readout divides by source position. At centered
source its chart fails. Its selected12-coordinate inverse is also practically
fragile: a small nonnormal coefficient fixture has a different exact root of
those12 equations. The unused8 coefficients detect it. This is a limitation of
that selected-coordinate inverse, not a counterexample to local invertibility
or to the original theorem's sufficiently small neighborhood.

Cubic coefficients provide an explicit source-independent alternative:
one scalar quintic determines candidate last-glass indices, followed by explicit
formulas for all three glasses, signed wedges, distance and gap. The full
two-axis cubic jet has rank12 at a centered-source witness, including both
unknown beam directions and source offsets. Degree4 finite-record projection
and a129-column frequency fit preserve the O(epsilon^2) correction mechanism
using the same200 samples.

The complete numerical proposal/correction pipeline is now implemented and has
passed a declared polynomial control with all18 unknowns. Deterministic point
validation is available as a separate opt-in function; it has not been run on
an optical recovery from this construction.

## 2. Exact normal cubic readout without source information

Use independent rotor coordinates u1,u2,u3, signed wedge sines A_i, contrasts
c_i=n_i-1 and B_i=A_i*c_i. Let d be workpiece distance and g the common gap.
The source distance is6 and each glass thickness is3, as in the native model.

At zero beam incidence, write one axis's position through cubic degree as

    X(u) = p + sum_i l_i*u_i + quadratic terms
                         + sum_{a+b+c=3} c_abc*u1^a*u2^b*u3^c + O(|u|^4).

The notation c_abc here denotes polynomial coefficients, not the contrast c_i.
Normal-incidence odd coefficients do not depend on the source position p.
Position is affine in p; its p-multiplier is even under simultaneous tilt
reversal, whereas the source-independent displacement is odd.

Define propagation levers

    L3=d,  L2=d+g+3/n3,  L1=d+2g+3/n2+3/n3,
    l_i=B_i*L_i.

The exact cubic Snell/intersection expansion gives, with n=n3,

    c003 = B3^3*d*(n^2-n+1) / [2*(n-1)^2],
    c012 = B2*B3^2*[d*(3*n+1)-2*L2] / [2*(n-1)],
    c021 = B2^2*B3*[3*d*(n+1)-2*L2] / [2*n],
    c102 = B1*B3^2*[d*(3*n+1)-2*L1] / [2*(n-1)],
    c300 = B1^3/2 * [n1*L1/(n1-1)^2 + M1],
    M1   = d+2*g+3/n2^3+3/n3^3.                              (1)

All five identities were checked generically by exact symbolic algebra, using
the independently verified cubic angular and intersection recurrences. They
are not fits to sample values.

Assume the three l_i are nonzero. Form the measured-coefficient ratios

    S=c003/l3^3,
    U=c012/(l2*l3^2), V=c021/(l2^2*l3),
    u=U/S, v=V/S.

For a trial last index n, let c=n-1, K=n^2-n+1, D=u*K+2*c. Equation(1) implies

    r=L2/d = c*(3*n+1)/D,
    P(n) = v*n*(3*n+1)^2*K - 3*(n+1)*D^2
                                      + 2*c*(3*n+1)*D = 0.  (2)

P is a scalar polynomial of degree at most5. Reject a zero denominator or
inadmissible branch. For each remaining root in the native glass interval,

    d=sqrt[K/(2*c^2*S)], L2=r*d, g=L2-d-3/n,
    W=c102/(l1*l3^2),
    L1=d*(3*n+1)/(2+2*c*d^2*W),
    n2=3/(L1-d-2*g-3/n), B_i=l_i/L_i,
    k1=2*c300/(l1*B1^2)-M1/L1,
    n1=(2*k1+1+sqrt(4*k1+1))/(2*k1),
    A_i=B_i/(n_i-1).                                      (3)

The last formula for n1 selects the unique root above1 of
k1=n1/(n1-1)^2. Signs of the wedges follow the l_i because physical levers
are positive. Every proposed quantity must satisfy its original prior and
every used radical/denominator its physical branch. The remaining cubic and
quadratic coefficients supply consistency information and feed the full
coefficient inverse. No source position is divided out or assumed known.

### A simple root with exact controls

At A=(1/10,1/8,-1/12), n=(7/5,3/2,8/5), d=100, g=6,

    P(n)=4*(5*n-8)*(161317035*n^4-159118110*n^3
                     -157269714*n^2-265312147*n+48548986)/1788190369.

An exact real-root count gives one root in[13/10,9/5]. At n=8/5,

    P'(8/5)=-3807156888/912342025 != 0.

All formulas in(3) return the original8 hardware quantities exactly as
rational/radical expressions. The numerical implementation's corresponding
discrepancy is1.43e-13 or smaller. A second independent rational fixture and
signed-wedge checks also pass. These are coefficient controls, not optical
recoveries. Numerical polynomial roots do not certify complete root coverage;
the proof uses the exact simple-root chart or exact real-root isolation.

## 3. Centered source still permits all twelve physical coordinates

At the same hardware witness, set px=py=sigma_x=sigma_y=0, where sigma is the
beam-angle sine. The13 odd linear/cubic coefficients have a rank8 Jacobian
with respect to(A1,A2,A3,n1,n2,n3,d,g). A rational8-by8 minor is nonzero modulo
1000000007, with residue310152495. Its rows and full rational Jacobian are saved
in `experiments/results/quadratic_physical_2026_09_22/cubic_rank.json`.

The source and beam derivatives are even at this centered witness. On each
axis, the constant and q11 coefficients distinguish p and sigma: the exact
2-by2 determinant is

    det d(constant,q11)/d(p,sigma) = 2303407/1920000 != 0.

Parity separates these two even blocks from the eight odd hardware columns.
Thus the full40-by12 cubic-jet Jacobian has rank12. This includes the source
offsets and beam directions as unknown coordinates; they are not calibrated.

Let G(beta) be the two-axis cubic jet with degree-j rows divided by epsilon^j
under A=epsilon*alpha. It is independent of epsilon. For arbitrary nearby
40-coefficient data c, define I(c) by the local normal equations

    DG(beta)^T * (G(beta)-c)=0.                              (4)

At c=G(beta), the beta derivative is DG^T*DG, which is invertible. The analytic
implicit function theorem supplies a local inverse on an OPEN neighborhood in
40-dimensional coefficient space, satisfying I(G(beta))=beta. For data off the
physical coefficient image, this is a local least-squares fit; it does not
solve all40 coefficient equations exactly. Fixed weighted combinations with
a left inverse give another legitimate local chart.

Equations(2)-(3), source offsets from the fitted constants and zero beam
proposals provide a DATA-DERIVED preseed. At normal incidence it equals the
true shape; by continuity it enters the local coefficient-Newton basin for
sufficiently small unknown beam incidence and coefficient perturbations.
The simple-root and full-rank properties persist on an open neighborhood,
which includes centered and nearby noncentered sources.

For actual least-squares normalization, epsilon need not be known hardware.
A positive scale taken from the recovered normal preseed's wedge sines is
bounded above and below by fixed multiples of epsilon on this chart. Freeze
that scale for the subsequent correction run. The scaled normal equations
then have the same uniform local invertibility. The implementation uses the
largest preseed wedge magnitude by default; its maximizing index is unique
at the witness and remains so on a sufficiently small chart.

## 4. The native200 samples suffice for the higher-order construction

Choose the ideal native times t_k=k/20 and N=(3.1,1.2,.1). The129 integer
labels with |m|_1<=4 map to129 DISTINCT residues

    31*m1+12*m2+m3 modulo200.

This finite integer statement is checked exhaustively and exactly in the
rank control. Hence V4* V4=200*I for the complex spectral matrix at this
witness. Degree4 tensor-Chebyshev columns are also orthogonal after scaling.
The necessary rank properties persist under small frequency perturbations.

Apply the rotor argument of `CONSTRUCTIVE_MOVING_SCAN_2026_09_22.md`, section7,
with degree4 replacing degree3. A three-exponential Prony construction from
first differences supplies the initial rotor frequencies near normal beam
incidence. The implementation uses a rank3 Hankel matrix pencil over the whole
record; a short exact Prony recurrence also supplies the existence argument.
Neither uses the unknown physical parameters or true frequencies.

The129 ordinary exponentials plus the three fundamental derivative columns
t*exp(2*pi*i*N_j*t) form a132-column confluent Vandermonde matrix. Distinct
sampled nodes make it full rank using the original200 rows. Consequently the
frequency VarPro objective divided by epsilon^2 has a positive definite local
Hessian, and a uniform local Newton basin exists near the witness.

The exact physical trace has the expansion

    z=V4(N)*c4 + r5,  r5=O(epsilon^5) in C1.

The nonconstant modeled amplitudes are O(epsilon). Thus the normalized
frequency gradient at the true rotors is O(epsilon^4). The analytic local
critical-point map gives

    Nhat-N=O(epsilon^4) in C1.

Polynomial cosine/sine phase parity makes each complex fundamental coefficient
a real signed amplitude times exp(i*phi_j), also for unknown beam incidence.
Its nonzero leading amplitude is O(epsilon), giving

    phihat-phi=O(epsilon^4) in C1.

Frequency/phase errors act on an O(epsilon) nonconstant trace, so their effect
is O(epsilon^5). The degree4 real polynomial projection retains this error
and the true remainder. Extracting its degree0-through3 coefficients and
normalizing their degrees yields

    Ghat-G(beta)=O(epsilon^2) in C1.                         (5)

Apply the coefficient inverse(4), evaluated from the cubic algebraic preseed.
For a fixed order, root, signed-phase and local-fit chart, the resulting
approximate full18 inverse obeys

    H(F_epsilon(Theta))=Theta+delta_epsilon(Theta),
    ||delta_epsilon||+||D delta_epsilon|| <= C*epsilon^2.     (6)

The additive correction

    Theta_next=Theta+H(y)-H(F_epsilon(Theta))                 (7)

has derivative -Ddelta_epsilon and converges on an invariant ball for
sufficiently small epsilon. Compute H(y) with the SAME frozen chart and
numerical settings used for H(F(theta)); substituting a separately computed
seed can change the implemented fixed point. Enumerate physical orders and
scalar-root charts outside the loop, using bounded/dovetailed inner runs.

**Scoped theorem.** There is a nonempty open full18 small-wedge,
near-normal-beam, nonaliased class, including centered source offsets, on
which a data-initialized construction from the original200 ideal-clock
samples converges to a physical explanation. Nonzero source offsets are
no longer an assumption. Nonzero wedges, separated sampled labels, local
branch/basin hypotheses and sufficiently small wedges remain.

This does not give a practical amplitude threshold, a certified finite
runtime, full-prior coverage, or global uniqueness. Stored binary64 clocks
and numerical forward-generator discrepancies still need a deterministic
allowance before any statement about actual optical data.

## 5. Quantitative sensitivity: better at the witness, with a real tradeoff

`QUADRATIC_JET_SENSITIVITY_2026_09_22.md` gives exact rational primal/dual
certificates for the optimal linear inverse under independent bounded
coefficient errors. Degree4 DFT projection gives conservative noise factors
25,16,36,8 for constant, linear, quadratic and cubic rows respectively.

At the centered-source cubic witness, the point distance amplification is
about48362.78; the three glass factors are116.96,159.60,486.99. The older
quadratic nonzero-source witness gives distance amplification about7243666.81
using all20 coefficients, or138120000 with its selected12 rows. These are
different source settings and readouts. They are not a measured optical
improvement factor or a finite nonlinear error certificate.

For A=epsilon*alpha, exact coefficient-box tangent bounds include

    47316/epsilon^3 < gamma_d,cubic(epsilon)
                   <= 1047/epsilon + 47317/epsilon^3.

Small wedges improve the noiseless correction factor but increase sensitivity
to measurement error. A useful finite operating range must therefore be
bounded, not inferred from the asymptotic theorem. Coefficient errors induced
by a real native scan are correlated; the independent-box lower bounds above
are not impossibility bounds for the native optical experiment.

## 6. Implementation and controls

New modules:

- `normal_cubic_init.py`: numerical quintic branches and explicit hardware
  preseed; refuses invalid signs, roots, levers and native-prior violations.
- `physical_jet.py`: analytic truncated quadratic/cubic Taylor algebra and
  chain-rule Jacobians for all12 shape variables; bounded scaled
  Gauss-Newton/backtracking for selected or all coefficient rows.
- `constructive_rotors.py`: data-only Hankel/Prony initialization, unregularized
  degree3/4 VarPro, exact projected-residual derivative and frozen rotor chart.
- `constructive_inverse.py`: data-only order/axis/root proposals, full18
  correction in wedge/beam sine coordinates, full-record numerical stopping,
  and a separate deterministic physical/residual point checker.

`experiments/constructive_inverse_control.py` uses a declared degree4 rotor
POLYNOMIAL, with the physical cubic coefficients and arbitrary quartic
nuisance. It is explicitly not the optical forward map. All18 coordinates
are unknown to the inverse; source offsets are zero and beam sines are
(.0002,-.0001). All physical orders are tried. Candidate selection/correction
uses model residuals, never the truth; truth appears only in fixture
construction and the subsequent error assertion.

The final control recovers the18-vector within2.15e-11. Adding a deliberately
unmodeled synthetic degree5 term gives an initial native error0.0012969.
Two outer updates reduce it to9.94e-10, with complete-record residuals
1.1244e-5,5.0076e-7,3.5742e-10. A stale-seed control checks that H(y) is
recomputed with the frozen correction chart. These figures validate the
polynomial algorithm and correction mechanism, not optical recovery.

Other controls compare analytic coefficient Jacobians against exact rational
ones to7.11e-15; test signed phases, physical ordering, degree4 projection,
rank/boundary/invalid-input refusals; and verify pure interval comparison
arithmetic. Independent reviews caught and fixed a zero-residual/rank-deficient
success-status bug and the H(y) target mismatch described above.

The existing optical solver was not modified or run. No archived recovery
campaign, main.tex edit or commit occurred. The next scientific obligation is
an explicit remainder/derivative neighborhood bound tying the usable wedge
range, rotor errors and arithmetic floor together, followed by permitted
optical/native-record validation. The constructive practical milestone and
eventual all-competitor T5 criterion both remain unfinished.

## 7. Subsequent finite tolerance certificates

The [finite tolerance extension](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_TOLERANCES_2026_09_22.md)
now supplies the physical remainder and derivative bounds requested above,
plus exact rotor conditioning and finite coefficient inverse neighborhoods.
Their composition proves local twelve-shape physical correction at fixed
exact rotors over a specified near0.45-degree family. A hard position bound
of1e-12 gives native errors below0.000394, with q<0.503. This includes unknown
source and beam coordinates and an initial distance range±0.05.

The finite result is conditional on the local family and exact evaluation of
its projected correction. Quantitative blind rotor/basin entry, floating
implementation error and original-record compatibility remain open. It does
not yet instantiate the full18 asymptotic theorem with usable numerical
tolerances. No optical observation records were used for the extension.

The later [complete tolerance chain](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_FULL18_TOLERANCES_2026_09_22.md)
now closes those finite links on a much smaller, explicitly restricted
family. It uses a joint correction variant that subtracts the current
optical Taylor remainder before refitting rotors. Its severe wedge/noise
requirements and lack of optical runtime evidence remain explicit; it
does not certify the older binary64 driver or full-prior recovery.
