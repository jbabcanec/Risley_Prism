> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/HARDWARE_TRANSPORT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the seven-degree hardware transport bounds

September 27, 2026. The mathematical and scalar-envelope audit of
HARDWARE_TRANSPORT_2026_09_27.md found no defect. The seven hardware
constants are valid upper sensitivity bounds on the stated seven-degree
domain with all native glasses, geometry, beam angles and source positions
retained. This review uses only free differential identities and exact
rational inequality propagation. No optical state, observation, forward
value, derivative box or expression enclosure is evaluated.

## Index derivatives and downstream propagation

An independent primitive chain differentiation, at fixed incoming sine a,
position P and effective sine s, gives

    B_n=n/B, q_n=n*s/B, T_n=n*c/B, R_n=-q*q_n/R,
    b_n=c*q_n-s*R_n=n*s*v/(B*R),
    v_n=s*q_n+c*R_n=-n*s*b/(B*R).

Differentiating M=B*R/(v*T) directly by the quotient rule, rather than
starting from the author's logarithmic derivative, gives the same identity

    M_n=-M*n[a*s/(B^2*T)+s^2/(B*R^2*v)].

The independent polynomial reduction uses the two unit-circle identities.
It also verifies

    (b/v)_n=b_n/v^3,
    (P_next)_n=M_n*(P+3a/B)-3M*a*n/B^3+ell*b_n/v^3.

Thus the index perturbs both position and direction, and the glass-plate
term has the negative sign required by differentiating1/B. No sign of the
total index derivative is assumed. The air term retains the cancellation
b_n/v^3=n*s/(B*R*v^2); replacing it with an unrelated bound on b_n would
be valid but weaker.

For each index the independent control injects its local position/direction
majorants and propagates them FORWARD through the remaining prisms:

    p_next<=U*p+K_i*a,      a_next<=a/m_i,
    K_i=U*Jbar_i+(ell_i+D0*Qcap_i)/(m_i*Vmin_i^3).

The propagated variables here are coefficients of inequalities, not ray
states or evaluated optical derivative values. They are stored as exact
affine coefficient triples in(1,d,g). This differs from the author's
backward-adjoint implementation and produces exactly the same three
rational envelopes. All normalized maxima are below12,12,10 respectively.

## Native domain, beam units and geometry

The native binary64 glass endpoints lie strictly between13/10 and29/16.
The frozen positive root, face and direction bounds justify every division.
The derived lower T bound `(99/100)*Bmin-a_cap/8` is positive at each stage.
No additional transmission margin, calibrated index or smaller source range
is introduced. Every scalar envelope is uniform over arbitrary rotor states.

For the beam parameter the initial state must include BOTH

    a0=sin(beta),           P0=p+6*tan(beta).

Independent forward majorant propagation starts with direction derivative
at most1 and position derivative at most6*[1+(15/32)^2]. It reproduces
the author's rational beam envelope and proves the radian bound52d.
Conversion to native degrees multiplies by pi/180; pi<22/7 gives exactly
286d/315. The other axis's beam angle has zero derivative by the canonical
axis-separated source structure. The bound is not52d per degree.

The free three-stage affine position composition independently yields

    F_d=t3,
    F_g=M3*(M2*t1+t2).

The shared gap therefore occurs twice, with the correct downstream gains.
The frozen slopes and multiplier bound give145/64 and12265/4032. No
positive signed propagation-leg assumption is added.

Every propagated numerator is affine in d,g with positive constant and
nonnegative linear coefficients. After division by d, the result increases
with g and decreases with d. This proves the WHOLE native rectangle maximum
at d=50,g=15; checking selected optical parameter points is neither needed
nor done. Exact corner checks supplement this coefficient argument.

## Full hardware difference and limits of the conclusion

The straight segment between native hardware endpoints remains inside the
native box, and the existing branch theorem is uniform over that entire
segment at fixed inner coordinates. Integrating the per-coordinate bounds
therefore proves the stated hardware envelope. The maximum of the two
beam-angle differences is valid for the joint max-axis norm because all
other terms are shared and each axis depends only on its own beam angle.
The same uniform bound applies to max-axis RMS without an extra sample
factor. Parameter units remain explicit: indices are dimensionless, geometry
uses native length units, and beam differences in the final formula are degrees.

Adding a separately certified rotor envelope by telescoping yields a full
thirteen-outer-coordinate FORWARD transport bound. It does not imply outer
injectivity, existence of an anchor exact fit, an observed exclusion, or a
useful global covering size. Positive error budgets can leave many compatible
inner points; an inverse modulus only bounds their separation. Zero hardware
differences correctly give a zero nonstrict bound.

Evidence: `experiments/hardware_transport_independent_audit_2026_09_27.py`
and the source-hashed `hardware_transport_independent_audit.json` under
`experiments/results/universal_attack_2026_09_27/`.
