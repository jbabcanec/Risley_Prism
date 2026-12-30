> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md)

# Seven-degree joint inversion from finite rotor sign coverage

September 27, 2026. This is a new conditional inverse theorem, preserving
all frozen v1-v10 files. It uses the actual uniform seven-degree position
responses proved in SEVEN_DEGREE_RESPONSE_RATIOS and the source gain in
SEVEN_DEGREE_GAIN_REFINEMENT, both dated 2026_09_27. No optical point,
record, numerical expression, derivative box, contractor or inverse
iteration is evaluated. Rotor statements below are analytic trigonometric
identities and exact scalar perturbation inequalities.

The conclusion is joint uniqueness and a deterministic inverse modulus for
the three signed wedges and two source positions throughout the native
seven-degree cube, conditional on supplied hardware and a finite rotor
sign-coverage property. A nonempty six-dimensional native rotor box has
that property, with explicit margins. This does not establish the property
for every previously allowed separated rotor design, recover the thirteen
supplied coordinates, or finish the blind full18 problem. No fast inner
iteration or executed recovery is claimed.

## 1. Scope and finite sign coverage

Fix the physical order, three glass indices, distance d, gap, both beam
angles, and all six rotor coordinates. These are the same thirteen supplied
coordinates in the earlier conditional inner problem. Retain all native
glass, geometry, beam and source ranges, and all three signed wedge angles
in [-7,7] degrees. Put A_j=sin(ax_j), z_x=p_x/d, z_y=p_y/d. The exact
effective face sines at row k are s_j=A_j u_kj, where u is the X cosine
rotor or Y sine rotor. The domain in (A,p_x,p_y) is convex.

An axis has sign coverage with margin tau>0 if for every sign vector
epsilon in {+1,-1}^3 there is a sample k satisfying

    epsilon_j u_kj >= tau,  j=1,2,3.                         (1)

For an RMS statement require at least m distinct such rows for every
epsilon. The eight groups are disjoint when tau>0. The property concerns
the known rotor design only. It neither requires nonzero wedges nor divides
by wedge size. A zero component of a parameter difference can be assigned
either sign. X coverage alone suffices for exact five-coordinate uniqueness;
coverage in both axes gives the simplest joint source stability bound.

## 2. The actual endpoint identity

For one axis the already proved uniform inequalities are

    G=F_p>3/8,       r_j=F_sj/(dG)>1/50.                    (2)

They hold on the entire effective-sine cube containing the native seven-
degree domain, for every retained native source. No rotor separation enters
(2). Given two inner points, integrate along their straight segment in
(A,p). Write their differences as Delta A, Delta p and Delta z=Delta p/d.
For each row define

    Gbar_k = integral_0^1 G_k(t) dt,
    rbar_kj = integral_0^1 G_k(t) r_kj(t) dt / Gbar_k.

The fundamental theorem of calculus gives the exact shared-gain identity

    Delta F_k/d = Gbar_k [Delta z + sum_j u_kj Delta A_j rbar_kj]. (3)

The source position is allowed to vary along this segment. Thus (3) includes
the source dependence of every wedge derivative; it is not differentiation
at a frozen source. The positive weighted averages retain
Gbar_k>3/8 and rbar_kj>1/50.

If Delta z>=0, choose the row in (1) matching sign(Delta A). Its bracket
in (3) is at least Delta z+(tau/50)||Delta A||_1. If Delta z<=0 choose
the opposite row; its bracket is at most Delta z-(tau/50)||Delta A||_1.
Taking an absolute value proves

    ||Delta F_axis||_infinity
      >= (3/8)[|Delta p_axis|+(d tau/50)||Delta A||_1].        (4)

The nonstrict formulation includes identical endpoints. It needs neither
upper response bounds, small relative-response windows, positive feature
covariance, source clipping, nor a small residual between the endpoints.
The row can depend on the endpoint difference; no fixed moment compression
is being inverted.

With m witnessing rows and N samples, the same argument applies to every
row in the chosen sign group. Consequently

    RMS(Delta F_axis)
      >= sqrt(m/N)*(3/8)[|Delta p_axis|+(d tau/50)||Delta A||_1]. (5)

If both axes satisfy (1), let R be the larger of their sup differences.
Then

    ||Delta p||_infinity+(d tau/50)||Delta A||_1 <= (8/3) R.   (6)

For the larger of the two axis RMS differences, multiply the right side
by sqrt(N/m), using a common lower count m. The maximum is taken after
the separate axis inequalities; no shared X/Y source is assumed.

If the X records agree exactly, (4) fixes A and p_x. At these same wedges
and supplied hardware, any Y row has positive source derivative, so equality
of that row also fixes p_y. The original full two-axis record map is therefore
injective on the entire inner domain whenever X satisfies (1).

This is stronger than a local rank test: it compares arbitrary endpoints.
It is a theorem about the original full record, not necessarily about the
five previously chosen fitted features. The generic counterexample in
SEVEN_DEGREE_SOURCE_COVARIANCE has all eight sign rows and positive slopes;
its adverse compressed covariance therefore does not contradict (4).
That example blocks a particular compressed monotonicity proof, not this
full-record endpoint argument.

## 3. An analytic native rotor family on the existing 200 times

The exact mathematical sampling grid is t_k=k/20, k=0,...,199. Consider
the nominal frequencies

    (N1,N2,N3)=(5/8,5/4,5/2) Hz

and zero nominal phases. The base phase at sample k is theta_k=pi*k/16;
the three rotor arguments are theta_k,2 theta_k,4 theta_k. This is a
symbolic design identity, not a forward optical evaluation. The sign lists
below follow by reduction into trigonometric quadrants.

For X, the odd indices k=1,3,5,7,9,11,13,15 respectively give

    +++ , ++- , +-- , +-+ , --+ , --- , -+- , -++ .

For Y, indices k=1,5,9,13,17,21,25,29 respectively give

    +++ , ++- , +-+ , +-- , -++ , -+- , --+ , --- .

Every component at these indices has absolute value at least sin(pi/16),
and sin(pi/16)>3/16. For an exact radical proof,

    cos(pi/8)=sqrt(2+sqrt(2))/2 <119/128,

because sqrt(2)<5969/4096 and 5969^2-2*4096^2=2074529>0.
Therefore sin^2(pi/16)=(1-cos(pi/8))/2>9/256. Positivity chooses
the positive square root.

Now allow independently for all three rotors

    |N_j-N_j_nominal| <=1/250 Hz,      |ay_j|<=1 degree.        (7)

At all selected samples, t<=29/20. The argument perturbation is at most

    [1+360*(29/20)/250] degrees =386/125 degrees,
    or 193*pi/11250 radians <1/16,

using pi<22/7. Both sine and cosine are 1-Lipschitz in radians. Every
listed sign is preserved and its magnitude is greater than
3/16-1/16=1/8. Thus BOTH axes satisfy (1) with tau=1/8 throughout the
closed six-dimensional box (7), including its boundary. It contains an
open native rotor neighborhood. Frequencies and phases remain within the
original priors, and its smallest absolute-frequency gap exceeds .499 Hz.
The theorem does not depend on that latter gap.

For a stronger RMS count use the smaller, still six-dimensional box

    |N_j-N_j_nominal| <=1/2000 Hz,     |ay_j|<=1 degree.         (8)

All odd k=1,3,...,191 can now be used. Write k=32*l+r with l=0,...,5
and odd r=1,...,31. In each block, both X and Y have each sign vector
exactly twice. This gives m=12 for each of the eight sign groups, in
each axis. At the largest selected time 191/20 the perturbation is at most

    2719/1000 degrees =2719*pi/180000 radians <1/16.

The same tau=1/8 is therefore valid. The remaining 104 rows are not needed
for this lower bound; their residuals still belong to the original record.
The RMS convention averages over all N=200 rows, so m/N=3/50.
No numerical trigonometric values, optical states or observations are
instantiated by the companion controls.

The exact-grid premise is not a claim that the NumPy time array is exact
rational arithmetic. Both family conclusions also survive supplied sample
clock errors at most1/10000 second: the additional argument error is at
most1260/10000 degree, using the native |N|<=3.5 Hz. Adding this allowance
to either displayed phase envelope still gives less than1/16 radian by
pi<22/7. This is an explicit clock-error gate; no stored array is evaluated.

Permuting the nominal frequency assignments preserves sign coverage.
This is only a statement about the design property; physical prism order
is not an optical symmetry and is kept fixed in every endpoint comparison.
The conclusion holds separately in any selected physical ordering because
(2) is already uniform over all three positions.

## 4. Deterministic error bounds and what they compare

For (7), tau=1/8 specializes (6) to

    ||Delta p||_infinity+(d/400)||Delta A||_1 <= (8/3) R_sup.   (9)

For (8), with R_RMS the larger axis RMS discrepancy,

    ||Delta p||_infinity+(d/400)||Delta A||_1
      <= (8/3)*sqrt(50/3)*R_RMS <=11*R_RMS.                   (10)

The last rational comparison follows by squaring positive quantities:
3200/27<121. Native source differences are also at most10 and each
wedge-angle difference at most14 degrees.

Two points each eta-compatible with the SAME observed record have
R_sup<=2*eta under per-coordinate error eta, or R_RMS<=2*eta under
per-axis RMS error eta. These are deterministic triangle inequalities.
For an independently computed candidate with certified residual rho and a
compatible physical point with allowance eta, replace 2*eta by rho+eta.
This is an a posteriori bound, not a claim that a candidate has been found.

For degrees, on [-7,7] the inverse sine derivative is at most1/cos(7deg).
The elementary bounds 3<pi<22/7 and cos(x)>=1-x^2/2 give
cos(7deg)>127/128, hence

    ||Delta ax_in_degrees||_1 <= (7680/127)||Delta A||_1.

At d>=50, (9) therefore bounds wedge-angle L1 difference by
(163840/127)*R_sup degrees. For two sup-eta-compatible points at
eta=1e-5, this is below .025802 degrees; the corresponding source
infinity difference is at most(16/3)*1e-5. For (8), the rational form
of (10) gives angle L1 difference below(675840/127)*R_RMS degrees,
and hence below .106432 degrees for two RMS-eta-compatible points at
eta=1e-5. These are conservative compatible-set diameter bounds. They
are not observed errors, a recovered example, or a full18 noise guarantee.

All model and execution errors must be included in rho or eta in the same
physical position units. The theorem concerns the exact mathematical
original model; it does not certify floating-point forward discrepancies.
Rotor/hardware mismatch between the two endpoints is excluded by the
fixed-fiber premise and cannot be charged zero error.

## 5. Consequences for a constructive inner solver

For each fixed sample, the original position is monotone in p_axis and
in each A_j with sign u_kj, because G>0 and F_Aj=u_kj*F_sj.
Thus on an inner rectangle its exact coordinatewise extrema occur at the
two corners selected by these signs. The other axis's source does not enter.
Zero rotor components simply make that coordinate irrelevant for that row.
This supplies exact mathematical corners for a future validated row-range
oracle; no oracle is executed here.

Equations (9)-(10) certify any physical inner candidate whose full residual
has been bounded. They also give a unique exact solution when one exists.
They do not by themselves provide a contraction map, bound practical search
cost, prove that arbitrary data are feasible, or select the unknown outer
hardware/rotor fiber. The earlier five-degree contraction remains the
broader separated-design iteration result. The new seven-degree result is
a different, checkable-design global inner injectivity and stability result.

The main remaining scope gaps are seven-degree inversion for the entire
old separated rotor class, a useful implemented inner recovery method on
the new class, and blind full18 confinement and reconstruction. Positive
sign coverage cannot remove full18 zero-wedge/flat-plate ambiguities.

The companion script checks free secant algebra, the orthant inequalities,
exact trigonometric sign reductions, native parameter containment, phase
perturbation margins, multiplicities, deterministic norm constants and
explicitly nonoptical controls. No recovery campaign or optical numerical
entry point is called.
