> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHASE_FREE_RETURN_COVERAGE_INDEPENDENT_AUDIT_V25_2026_09_27.md)

# Independent audit of finite-clock controlled-return coverage

September 27, 2026. This new v25 audit reads the author theorem and exact
arithmetic implementation. It uses free circle identities, abstract cyclic
groups and rational interval/envelope controls. No optical or rotor point,
trigonometric value, observation, derivative, source DAG or forward/inverse
map is numerically evaluated. Frozen v1-v24 remain untouched.

The stated conditional clock and rank theorem passes. In particular the
thin open speed neighborhood, supplied clock tolerance and six-row Gram
floor have the claimed arithmetic constants. These are analytic bounds on
the stated native region, not an optical numerical validation or universal
unknown-frequency recovery guarantee.

## Exact returns and phase removal

The additive order of N/20 characterizes simultaneous two-axis rotor
returns. The author correctly distinguishes those returns from accidental
single-axis equalities or the identically zero effective face of a zero
wedge. Intersecting the two upstream integer kernels gives multiples of
lcm(q1,q2); the smallest middle lag is q1. The necessary divisibility
conditions are also sufficient within the finite horizon. Infinite orders,
zero speed (order one), collisions and lags exactly at the horizon are
retained. Failure of this construction does not prove optical rank failure.

An independent free rotation-matrix calculation gives the squared paired
increment 4 A^2 sin^2(pi N ell/20). It provides a large component on at
least one axis; it does not identify that axis in advance. The middle and
terminal targets may require different axes. Keeping all four two-edge
minor terms makes the rank conclusion uniform in the unknown phases.
Neither the row set nor its weights changes with that choice.

The family with orders Q,2Q,3Q and rows0,Q,2Q uses valid, distinct rows for
6<=Q<=99. Its target turns are a half turn and plus/minus two thirds.
The component target-product bound and four positive source-gain factors
have the stated constants. All independent signs of speed and wedge are
allowed. The first wedge can vanish; a positive lower bound for the
second and third amplitudes is required for the quantitative conclusion.

## Whole-cell perturbation and supplied clock error

The exact distance-to-integer routines check full rational intervals.
An interval containing an integer has zero target lower, including a
closed integer endpoint. Signed intervals and integer shifts obey the
same rule. A prescribed return center only gives a return upper bound;
it cannot supply target separation.

For the open family, multiplication by the chosen lags cancels Q from
the speed-radius contribution. The per-sample error chi contributes at
most2|N|chi<=7chi to the difference of two sample times in turns. This
uses the actual speed, whose whole box stays within the native cap. It
does not assume the two clock errors have favorable signs or that the
stored floating clock has been measured to meet the allowance.

With chi=10^-9 and speed radius1/(200000Q), the independent audit
reconstructs the target lower bounds, both upstream leakage caps and the
near-return determinant using the separate physical theorem. It obtains
the exact fraction in author equation(16), verifies it exceeds1/12500,
and verifies the gain-weighted minor exceeds1/650000. The inequalities
are strict despite closed parameter bounds. The interval admits an open
interior containing irrational speeds; exact rotor returns are not being
assumed to persist under perturbation.

## Gram, source and noise scope

For the same six selected rows, each axis has three rows of weight1/2.
The source masses, edge weights and geometry trace bounds give

    h=Omega^2/(108 Kbar^4 V2),
    gamma=min(h,27/128)/256.

The squared-minor sum contains all four distinct axis combinations and
is at least the square of the guaranteed maximum. Thus an axis choice
depending on the candidate does not invalidate the fixed-row Gram floor.
The independent rational reconstruction agrees with the saved gamma.
Adding the remaining rows adds a positive-semidefinite Gram matrix.
Full-native affine normalization has minimum column radius5 and hence
multiplies this floor by25; a zero scaling from a narrowed singleton must
instead be handled by free coordinates.

The original per-axis RMS budget remains based on N=200. No independent
noise ball is allocated to each edge. Rank and its analytic floor are not
a residual gap against an observed record, and do not identify the
fourteen nonlinear hardware/rotor coordinates. The fixed-pair source
compiler does not implement the phase-uniform four-minor sum. The author
states this implementation limit explicitly.

The elementary finite pigeonhole guarantee gives an upstream near-return
only. It cannot prevent the target rotor from returning too. Exact or
arbitrarily close collisions, or arbitrarily small independent speeds,
prevent a uniform positive target gap at this fixed horizon. This is a
limitation of controlled-return coverage, not an optical ambiguity proof.

No correctness defect was found. The report binds the final author
note/control/report and both physical theorem dependencies. The audit
does not add an optical evaluation or claim broader frequency coverage.
