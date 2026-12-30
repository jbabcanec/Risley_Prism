> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the seven-degree upper and common-factor bounds

This audit reconstructs the position response by forward sensitivity
propagation, independently of the author's backward adjoint implementation.
It uses free symbols and exact scalar envelope constants only. No optical
state, record, expression value, derivative enclosure or contractor is run.

At the affected prism j, the effective-sine sensitivity is

    delta a_j=f_sj,
    delta P_j=f_sj*(ell_j-Q_j C_j)/v_j^3.

At every later stage i, source/angular reciprocity and the contact identity
give

    delta a_i=delta a_(i-1)/M_i,
    delta P_i=M_i*delta P_(i-1)
      +[M_i J_i+(ell_i-Q_i D_i)/(M_i v_i^3)]*delta a_(i-1).

Free symbolic propagation to stage3, with f_sj=eta_j/M_j, agrees with
F_sj/d=Phi*eta_j*G_(j-1)*chi_j and all three chi expressions in the author
note. The comparison retains signed Q,C,D and shared stage multipliers.

Independent positive sensitivity envelopes from the same forward recurrence
reproduce the author's rational raw upper constants before rounding. The
coefficients of d,g and the constant term are positive, so dividing by d
puts the geometry maximum at d=50,g=15. This proves the raw caps49,44,56.
The source-relative caps125,112,143 use the exact gain floor; dividing the
rounded raw cap instead can be weaker and is not how those bounds are proved.

The lower chi estimates require a signed-numerator split. For0<h<=1,
h*x>=-max(-x,0), but h*x>=x is generally false for positive x. Applying
this rule separately to each possibly adverse propagation term gives the
author's convex piecewise-affine deficits. Their maxima on the gap interval
are at an endpoint. The independent control also inspects every hinge
breakpoint. Positive plate terms can be dropped in the lower bound and
bounded above in the upper bound because all their factors are positive.
The resulting chi ranges and source-prefix products reproduce all six
weight endpoints exactly.

The secant has one common positive integral of Phi. Its normalized weight
vector remains in the same rectangular weight range by positive averaging.
Multiplication by the lower Phi bound is justified only after the signed
weight sum is positive. The formal increment(1/100,-1/4000,0) satisfies
that dominance condition; its realization by any physical rotor pair is
not asserted. It demonstrates strict improvement of sufficient envelope
tests, not a computed exclusion of an observed optical system.

For a two-time difference within one per-axis RMS-eta error vector, the
deterministic error is at most sqrt(2N)*eta, or20*eta atN200. This differs
from comparing two complete records each compatible with one observation;
that latter task first uses RMS difference at most2*eta.

The audit binds the author's final note, script and report. Its independent
control passes with zero optical execution counters. These bounds retain
all native beam, glass, geometry and source ranges on the established
seven-degree domain. They do not prove a covariance margin, practical
finite-lag completeness or full18 inversion. The separate sign-design inner
inverse theorem has its own finite-design premises and independent audit.
