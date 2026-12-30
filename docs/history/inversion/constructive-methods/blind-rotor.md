> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_BLIND_ROTOR_2026_09_22.md)

# Broad-range rotor localization without true speed centers

The two-lag centered Hankel construction and two finite refinement stages
below recover three signed speeds and their fundamental phases from the
native200 complex samples. The estimator uses no centers
near the unknown speeds, no true phases, no true amplitudes and no wedge
scale. Its deterministic theorem assumes a broad separated-speed class.
It does not yet prove a general full physical inverse basin or validated
floating execution.

Code: `risley_lattice/constructive_blind_rotor.py`.
Control: `experiments/constructive_blind_rotor_control.py`.
Saved bounds: `constructive_release_2026_09_22/blind_rotor.json`.
All test arrays are explicit multitone fixtures. No optical observation is
generated, read or fitted.

## 1. Signal class and result

On `t_k=k/20`, `0<=k<200`, suppose

`z_k=c0+epsilon sum_i a_i exp(2pi i N_i t_k)+epsilon e_k`,

where c0 and the complex phases of a_i are arbitrary. Assume

- `|a_i|>=4.6`;
- `.3<=|N_i|<=3.5 Hz`;
- pairwise signed-frequency separation is at least `.5 Hz`;
- pairwise circular separation modulo1 Hz is at least `.2 Hz`;
- `|e_k|<=delta<=.011` for every sample.

These are open-range separation requirements, not small windows around
known true speeds. For example `(-2.73,.63,2.92)`, `(-3.41,-.73,1.92)` and
`(.31,.82,1.55)` are interior members. Physical order is not inferred by
the spectral step; its answer is an unordered set of three signed speeds.

The exact-map output matches each true speed with absolute error below
`.003057 Hz` at the worst allowed delta. A sharper physical coefficient
bound at epsilon1/16 improves this to `.000623833 Hz` with no input error,
or `.000685871 Hz` with hard per-axis input error1e-5. The latter statement
uses the half-width twelve-shape family defined below, with every rotor
speed allowed throughout the separated class.

## 2. Remove DC without attenuating a slow rotor

For s=0,1,20, form the90-by91 Hankel matrices

`H_s[p,q]=z_(p+q+s)`, `0<=p<90`, `0<=q<91`.

Their largest sample index is199. Let `Q_m=I-11^T/m` and replace each
matrix by `Q90 H_s Q91`. The arbitrary DC disappears exactly. Unlike a
first difference, this does not multiply a slow mainline amplitude by a
small `lambda_i-1`.

With `lambda_i=exp(2pi i N_i/20)`, let V_m have columns
`(1,lambda_i,...,lambda_i^(m-1))` and `W_m=Q_m V_m`. The exact signal part is

`H_s^0=W90 diag(a_i lambda_i^s) W91^T`.

Every centered perturbation matrix has norm at most
`sqrt(90*91) delta <91 delta`. Dividing the data by epsilon is unnecessary:
all pencil operations and all relative bounds are unchanged by its scale.

## 3. Uniform finite Hankel margins

The geometric-series formula gives off-diagonal Vandermonde Gram entries
bounded by `1/|sin(pi (N_i-N_j)/20)|`. Exact rational trigonometric
enclosures prove this is less than13 on the stated separation class. The
inner product of a mainline with the constant vector is less than22.
Thus

`m-26-3*22^2/m <= lambda_min(W_m^*W_m)`,

`lambda_max(W_m^*W_m)<=m+26`.

For m=90 and91 the lower bounds are47.86666... and49.04395... . Therefore
the third nonzero singular value of the normalized signal H0 is greater
than222. The arbitrary remainder perturbation has norm at most
`b=91delta<=1.001`.

Compute the top-three left/right singular vectors Uhat,Vhat of the
observed H0. Their signal-subspace sine error is at most `2b/222`: the
observed rank-three residual has norm at most b, and adding the signal
perturbation costs another b. This follows directly by applying the
signal right inverse, whose norm is at most1/222.

The left factor `X=Uhat^* W90` is invertible and has condition number at
most

`sqrt(116/(90-26-1452/90))/(1-2b/222)<1.6`.

The observed reduced H0 has smallest singular value at least222-b.
This also proves that the leading-three subspace is separated from the
discarded singular directions; no data-dependent rank-selection heuristic
is needed.

## 4. Two reduced pencils and root disks

Write `A_s=Uhat^* H_s Vhat`, `B_s=Uhat^* H_s^0 Vhat`. The observed reduced
pencil is `Chat_s=A_s A0^-1`. The exact compressed pencil is

`C_s=B_s B0^-1=X diag(lambda_i^s) X^-1`.

Its similarity factor is the same for both lags. The right compressed
factor is also invertible: the right-subspace version of the preceding
bound applies, or one can use `sigma_min(B0)>=222-2b>0`.

Since `A_s=B_s+E_s`, `||E_s||<=b`,

`Chat_s-C_s=(E_s-C_s E0) A0^-1`,

and its norm is at most `2.6b/(222-b)`. The resolvent identity gives every
observed eigenvalue a disk of radius

`d=1.6*2.6b/(222-b)`

around one true node. Indeed, outside these disks the inverse of
`zI-C_s` has norm below `1/||Chat_s-C_s||`, so a Neumann series excludes
an observed eigenvalue there. The short-lag true node separation is
greater than `2 sin(pi/40)`; the long-lag separation is at least
`2 sin(pi/5)`. Both exceed2d. Applying the same exclusion throughout the
homotopy `C_s+u(Chat_s-C_s)`, `0<=u<=1`, proves that each disk contains
exactly one eigenvalue, counted with multiplicity.

At delta=.011, d<.018843. A disk of radius d about a unit complex number
has argument error at most `d/(1-d)`. The short-lag frequency error is
therefore at most

`E1=10d/(pi_lower*(1-d))<.061130 Hz`.

The20-step lag has error `E20=E1/20<.003057 Hz`, modulo1 Hz. The signed
short-lag frequencies are unaliased because the entire speed class lies
far inside the native Nyquist interval(-10,10).

## 5. Data-only alias matching

For each long-lag argument, enumerate its integer-Hz aliases intersecting
`[-3.5-E20,3.5+E20]`. Match it to a short-lag interval when the intervals
of radii E20 and E1 intersect. The correct pair intersects. A wrong true
long-lag node, under any integer alias, is at least .2Hz from the target
by the modular separation hypothesis. Since

`2(E1+E20)<.2 Hz`,

no wrong pair can intersect. This gives exactly one alias for each coarse
root and a one-to-one matching between the three lag20 roots and the
three signed speeds. The principal-argument branch cut at a long-lag node
causes no difficulty because all integer aliases are enumerated.

The executable numerical frontend uses only the200 complex input values,
fixed matrix dimensions and this matching rule. No true speed or phase is
supplied. Its binary64 SVD/eigensolve is a proposal implementation: the
theorem assumes exact execution until an arithmetic certificate is added.

## 6. A sharper physical remainder at epsilon1/16

Use the binary twelve-shape center in
`physical_jet_tolerance.json`, `startup_boxes[-1].certificate`, and halve
each of its radii. Source and both beam angles are unknown in this family.
The speed and phase parameters do not enter the following coefficient
bounds: independent rotor states are enclosed over[-1,1].

Subtract the arbitrary zero-wedge constant and the three common first-order
complex mainlines. Keep the explicit quadratic and cubic monomial
coefficients of each axis. Bound their values by the sum of their absolute
coefficient enclosures, scaled by `epsilon^(degree-1)`. Add the uniform
degree-three Taylor remainder divided by epsilon. For the two real axes,
combine their pointwise bounds by the Euclidean norm, then add the small
conjugate-linear leakage caused by unknown beam incidence.

The exact first-order common amplitude is `(Lx_i+Ly_i)/2`; the conjugate
amplitude is `(Lx_i-Ly_i)/2`. Their difference vanishes at normal incidence
for every hardware/source member. Integrating only the beam-coordinate
derivative from zero preserves that cancellation in the leakage bound.

This proves a normalized arbitrary three-line remainder below
`.002287493`, with each common leading amplitude above4.624. A hard input
bound eta on each real axis adds `sqrt(2)*eta/epsilon`. At eta=1e-5 the
total is below `.002513767`. Substitution into the preceding exact pencil
formula proves respective speed errors below `.000623833` and
`.000685871 Hz`.

The physical arithmetic premise is the existing ivx A-fp contract; rational
aggregation and the spectral trigonometric bounds are exact. No optical
observation is evaluated by this argument. The stronger three-line
remainder is valid independently of any DFT harmonic nonalias assumption.
Only separation of the three dominant lines and of their lag20 nodes is
required here. Harmonics may coincide: their entire effect remains inside
the deterministic perturbation budget.

## 7. Absorb the physical fundamental corrections

A stronger three-tone model includes each cubic positive-fundamental
correction in its unknown complex amplitude. The phase of that correction
is exact: a real X cosine polynomial and a real Y sine polynomial produce
a positive-fundamental coefficient of X+iY that is real times the same
`exp(i psi_i)`. This holds with both unknown beam angles and source offsets.

The interval Fourier conversion retains the signed X/Y sums before
bounding them. Summing only coefficients other than DC and the three
positive fundamentals gives a normalized cubic Fourier l1 bound below
`.000755821`. Add R3, conjugate first-order leakage and hard input error
1e-5 per axis. The total arbitrary pointwise remainder is below
`.000984292075`, while effective main amplitudes remain in `[4.6,7]`.

With this smaller remainder, the same Hankel certificate needs only
`.02 Hz` circular separation modulo1, rather than .2Hz. It yields speed
error below `.000267690 Hz` per component. Thus the Euclidean three-speed
error is below `.000464 Hz`, without a true-speed initializer. The minimum
absolute speed .3Hz and ordinary pairwise separation .5Hz remain required.

## 8. A generic three-line frequency profile

Fit DC plus three complex exponentials with free complex amplitudes and
three real frequency variables. This has only four complex linear
coefficients; it is not the35-column-per-axis quartic fit. The following
bounds hold throughout a Euclidean frequency ball of radius `.0005 Hz`
about any member of the broad separated-speed class. They do not use a
DFT witness.

Work with centered time and the normalized design
`E=[1, exp(2pi i N_1 tau), exp(2pi i N_2 tau), exp(2pi i N_3 tau)]/sqrt(200)`.
Let `S(d)=mean exp(2pi i d tau)`. Symmetry makes S real and even. If
`u>=1/|sin(pi d/20)|`, direct differentiation of the Dirichlet formula gives

`|S'(d)| <= (pi/20)(u+u^2/200)=D(u)`,

`|S''(d)| <= (pi/20)^2(200u+2u^2+u/200+2u^3/200)=T(u)`.

Trial speeds have absolute values at least .2995Hz, adjacent separations
at least .499Hz, and outer-pair separation at least .999Hz after sorting.
Exact trigonometric bounds permit respectively u=22,13,7.

The absolute off-diagonal comparison matrix for `E^*E-I` has DC-to-line
entries22/200, adjacent-line entries13/200, and outer-line entry7/200.
Exact rational LDL proves `.28 I` minus this matrix positive definite.
Consequently `E^*E>=.72 I`.

Let W contain the three unweighted frequency-derivative columns. Its
diagonal Gram entries are `(2pi)^2 mean(tau^2)`. Its off-diagonal comparison
matrix has adjacent entries b=T(13) and outer entry c=T(7), whose norm is

`(c+sqrt(c^2+8b^2))/2`.

The frequency rows of `E^*W` form a real skew-symmetric3-by3 matrix. Its
squared norm is the sum of squares of its three independent entries.
Including the DC row gives

`||E^*W||^2 <=3D(22)^2+2D(13)^2+D(7)^2 <54.896400`.

The Schur projection bound therefore gives

`W^*(I-P_E)W >=129 I`.

The implemented rational lower value is greater than129.2737. Complex
amplitudes with absolute values at least4.6 multiply the columns; arbitrary
phases cannot weaken the resulting real frequency Gram below the same
minimum-amplitude scaling.

## 9. Finite generic GN and phase readout

For normalized RMS record discrepancy at most delta=.001, the complete
variable-projection residual `r(N)=(I-P_E(N))y` satisfies

`sigma_min(r'(N_true))>=52`, `||r''||<=32000`

on the `.0005 Hz` ball. The proof explicitly includes the nonzero residual.
Uniform design/projector derivative bounds are

`||E'||<33.3, ||E''||<1050, ||P'||<79, ||P''||<14900`.

For the fixed true three-tone coefficients, `||f'||<149` and
`||f''||<6860`. Differentiate `Pf=f` twice, as in the structured rotor
note, to get

`||r''|| <=6860+2*79*149+14900*(149*.0005+.001)<32000`.

This keeps the cancellation in `P''f` and retains `P''(y-f)`.

On any supplied radius `R<=.0005`, set `s=52-32000R`,
`rho=16000R/s`. An exact GN update, including a supplied arithmetic
allowance a per update, obeys

`e_next <=rho e+delta/s+a`.

The same finite geometric-series/invariance proof as before applies. The
blind pencil enters R=.0005. Sixteen updates put the frequency l2 error
below `3.515329e-5 Hz`, hence inside R=.00005. A second16 updates give

`frequency l2 error <=1.984459828e-5 Hz`.

Refit the four complex amplitudes at these estimated frequencies. A crude
sample-derivative bound would lose phase accuracy. Instead use the
computed covariance `E^*E'`. If the frequency l2 error is e, the complete
amplitude-vector l2 error is bounded by

`A <=sqrt(54.896400)*7e/.72 +(delta+3430e^2)/.848`.

The midpoint phasor-phase l2 error is at most `A/(4.6-A)`. For the physical
remainder and input error above, the exact certificate gives

- frequency l2 error below `1.984459828e-5 Hz`;
- midpoint phasor-phase l2 error below `.000563752480 radians`;
- combined `sqrt(phase_error^2+400 frequency_error^2)` below `.000689450`.

Thus a genuine data-derived broad-speed frontend reaches the numerical
rotor accuracy scale of the former `.001` chart. That does **not** prove
that a generic quartic physical profile has the old DFT-witness Gram
bound; that separate conditioning problem is not silently assumed.

The recovered phasor phase includes pi when the physical wedge is
negative. Correct it on each fixed physical-order/sign branch. The six
physical order assignments include the true order. If a native phase
sector is used to resolve wedge signs, it must account for conversion from
midpoint to origin: a safe component bound is `p+40f` radians.

## 10. What this does and does not remove

This removes the earlier requirement that each rotor speed already lie
within a tiny window about `(3.1,1.2,.1)`. It permits broad signed speeds,
and all phases, with explicit separation restrictions. It remains a
rotor/phase theorem for the dominant three lines. The unordered result
must still be assigned to physical prism order; six permutations are
possible. The existing DFT-witness physical inverse certificates cannot
simply be transplanted to arbitrary localized speeds. A general physical
refinement/compatibility argument and validated numerical execution remain
separate work.
