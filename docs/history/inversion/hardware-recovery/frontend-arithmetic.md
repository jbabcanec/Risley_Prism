> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FRONTEND_ARITHMETIC_2026_09_22.md)

# Accepted-record arithmetic for blind speed and phase recovery

The blind frontend now has an explicit execution certificate. An accepted
record supplies rational speed centers, rational midpoint phasor turns and
validated errors for the existing broad-speed physical compatibility
construction. SVD, eigenvalue and atan2 routines supply proposals; none of
their accuracy or success flags proves the result. All-input acceptance
and runtime are not proved. No optical record was evaluated.

## Exact observed-matrix checks

Write the centered Hankel matrices as H_s=S_s+E_s, for lags s=0,1,20.
The supplied physical three-tone envelope gives

    ||E_s|| <= e = 91*epsilon*delta,
    sigma_3(S_0) >= 222*epsilon.

The same e bounds the Hankel noise Frobenius norm. The minimum signal
singular value follows from the existing separated Vandermonde bound:
0.3<=|N_i|<=3.5 Hz, pairwise signed separation at least0.5 Hz, and
normalized main amplitudes at least4.6. The physical envelope is an
explicit premise, not inferred from a successful numerical fit.

Take the numerical SVD's left/right bases U and V as exact binary rational
matrices. Compute their Gram matrices and the exact projector

    P_U = U*(U^*U)^(-1)*U^*.

Exact rational operations give r=||(I-P_U)H_0||_F. Therefore the sine of
the angle between range(U) and the true signal column space is at most

    alpha = (r+e)/(222*epsilon).

The observed Gram bounds give positive numbers g_min,g_max with
g_min*I<=U^*U<=g_max*I. The true left Vandermonde Gram is between718/15
and116. Consequently X=U^*W, the true pencil eigenvector matrix, satisfies

    condition(X) <= kappa
      = sqrt(g_max/g_min)*sqrt(116/(718/15))/(1-alpha).

This uses alpha<1 and the elementary cosine bound cos(angle)>=1-alpha.
It requires no execution of an orthonormal basis or inverse square root.

Compress the observed matrices exactly:

    A_s=U^*H_s V,  A_0=U^*H_0 V.

Gershgorin bounds for the exact3x3 Gram A_0^*A_0 give a positive singular
lower bound a_0. Let e_A=||U||*||V||*e, using certified Gram upper bounds.
The check a_0>e_A also proves that the exact signal compression B_0 is
invertible. For the observed rational pencil Chat_s=A_s*A_0^(-1) and the
unknown exact signal pencil C_s=X*diag(exp(2*pi*i*N*s/20))*X^(-1),

    ||Chat_s-C_s|| <= (1+kappa)*e_A/a_0 = D.

Every matrix operation in these checks is exact rational arithmetic.

## Unit-node certificates replace eigenroot arithmetic

For each proposed rational frequency coordinate f and complex rational
eigenvector v, dyadic interval trigonometry encloses the unit node
z=exp(2*pi*i*f*s/20). An interval residual gives

    r_v >= ||Chat_s*v-z*v||/||v||.

The elementary diagonalization/resolvent argument then proves

    distance(z,spectrum(C_s)) <= kappa*(D+r_v).

Thus the proposed vector need not be an exact eigenvector of the observed
pencil, and no eigenroot isolation or certified eigensolver is required.
Three pairwise disjoint candidate disks force three distinct true nodes.
Their angular errors give speed/alias intervals. The sum of the coarse and
fine frequency-error bounds must be below0.5 Hz. With short proposals in
[-10,10] and truth in[-3.5,3.5], this excludes a nonzero20-Hz alias and
turns the circular short-node bound into ordinary frequency distance.
The long proposals lie in[-0.5,0.5], so integer aliases from-5 to5 cover
the native prior. Exact rational coarse
and fine interval matching must select exactly one alias per node. The
returned speed intervals are intersected with[-3.5,3.5] Hz, preserving
truth even at the native endpoints. Their rational midpoints are used.

The frontend proceeds only if the certified frequency l2 radius is at
most0.0005 Hz. This is the existing frequency-refinement gate, not a new
unproved basin. Successful a posteriori matching can replace a uniform
modulo-separation check; the composed published family retains its stated
modulo1 Hz gap of at least0.02 Hz.

## Validated frequency updates and phase proposals

On the200 native times, dyadic trigonometry encloses the four-column complex
design (constant plus three tones), its normal matrix and its inverse.
Interval operations compute the exact complex least-squares amplitudes,
profile residual and frequency Jacobian. They include both the projected
direct derivative and the residual-dependent derivative term. The real
3x3 normal equations enclose the exact real frequency Gauss-Newton step.

Use each interval step's exact rational midpoint. The l2 radius of the step
interval bounds the execution error and must be at most1e-12 Hz. The
existing finite recurrence charges that allowance at every update:
sixteen updates in the0.0005 Hz ball, then sixteen in the0.00005 Hz ball.
Each interval inverse must exclude zero pivots. Failure is inconclusive.

For a proposed rational phase turn p, rotate the final interval LS
amplitude a by exp(-2*pi*i*p). If the rotated real part is strictly
positive, its phase error is at most

    sup|Im(rotated a)| / inf Re(rotated a).

This must be at most1e-8 radians. The numerical atan2 value only proposes p;
its accuracy is not trusted. Negative-wedge half turns and physical prism
assignment are handled by the subsequent six-branch compatibility stage.

## Nonoptical evidence and remaining limits

`python experiments/frontend_arithmetic_control.py` generates only a
rational three-tone fixture using validated sine/cosine enclosures. It
adds a declared bounded rational discrepancy and arbitrary DC. This is
not an optical observation or recovery campaign.

At normalized discrepancy0.001, the accepted pencil l2 frequency bound is
below0.000233799 Hz and its signal-pencil condition bound is below1.55752.
All32 interval frequency updates pass; their maximum certified arithmetic
error is below7.889e-31 Hz. The final l2 frequency bound is below
2.016129134e-5 Hz. Exact complex division/inversion and singular proposed
basis refusal have separate controls. The returned phases are independently
checked against the fixture's known midpoint phases, including the gauge
and tone matching. Results and hashes are saved in
`experiments/results/constructive_turbo_2026_09_22/frontend_arithmetic.json`.

An independent root-agent read-through audit passed. It checked the
principal-angle capture, raw-basis condition factor, signal compression
invertibility, pencil perturbation identity, residual disks and bijection,
principal-branch/alias gate, residual-dependent profile Jacobian,
normalization by200, real frequency updates, additive execution-error
recurrence and invariant balls, and the final phase-sector/componentwise
bounds. This is a mathematical/code audit, not a new machine-checked proof.

The accepted-record arithmetic certificate discharges the former exact
frontend execution premise. It does not prove universal acceptance,
execution time, the broad original hardware prior, optical-model fit on a
measured record, or true hardware accuracy. A complete returned physical
candidate still requires its affine LP certificate and native-output
checks. Those obligations are composed in the broad compatibility note.
