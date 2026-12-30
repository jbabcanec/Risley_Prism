> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_ROTOR_TRANSPORT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of seven-degree rotor transport

September 27, 2026. Source and mathematical review of
`SEVEN_DEGREE_ROTOR_TRANSPORT_2026_09_27.md` and its control. No optical
model, states, observations, records, expressions or derivatives were
evaluated. The separate audit control uses generic scalar discrepancies,
a generic affine-in-inner-variable family, and exact time moments.

**Verdict: the stated transport and conditional localization bounds are
sound under the explicit premises. No substantive defect was found.**

The radians-per-degree factor is pi/180, whereas speed in Hz contributes
2*pi*t. Thus the signed compensation is Delta ay+360*t_c*Delta N in
degrees. On the exact 200-point grid the center is 199/40 seconds, not
5 seconds; the variance is 13333/1600. An independent congruence of the
uncentered phase Gram matrix gives diag(1,1079973) in centered coordinates.
The cube used in the mean-value argument is the independently allowed
effective-sine cube from the cited response theorem. A connecting segment
need not be a physical rotor trajectory. Native zero wedges contribute
zero, and no division by a wedge, speed difference or frequency gap occurs.

For each rotor separately, the RMS of its trigonometric difference is at
most both 2 and the RMS radian phase drift. Therefore taking the minimum
of those two scalar bounds is valid **before** Minkowski sums the rotor
contributions. The control checks different generic saturated discrepancy
columns and their exact weighted Gram norms; it does not assume that
different rotor contributions cancel. Signed phase/speed compensation
within a column is retained. A transformed outer cell must retain its
coupled constraints; the formulas do not license shrinking that cell.

The inverse modulus is applied at the anchor, to two points with identical
anchor outer parameters. The native candidate rotors need not themselves
have sign coverage. In the transported triangle inequality, rho is an
actual certified anchor-candidate residual, eta is the candidate allowance,
and E is a uniform same-inner-point outer transport bound. Their sum is
correct; the two-compatible-point special case charges 2*eta. For RMS,
the norm is the maximum of the two coordinate RMS norms, and the retained
12-row witness count gives (8/3)*sqrt(200/12)<11. Positive allowances give
a diameter/localization bound, not uniqueness. Exact fiber uniqueness and
continuity of existing exact fits do not assert existence of such fits.

The hardware telescope is exact even with hardware/rotor cross terms:
first move hardware while retaining candidate rotors, then move rotors at
anchor hardware. The latter term uses anchor distance d0. Any hardware
bound used for the first term must hold for all those candidate rotors and
the common inner domain. The author note leaves that separate premise
explicit instead of inserting an unsupported hardware constant.

Finally, uniform forward transport implies profile continuity on a common
compact inner domain. A certified **lower** anchor profile bound L0 gives
cell exclusion only when L0>E+eta. An arbitrary candidate residual is an
upper profile bound and cannot replace L0. Independent exact interval-image
fixtures verify profile continuity/exclusion and include a counterexample
to that invalid replacement. Boundary equality survives: L0=E+eta is not
a strict exclusion certificate.

The author's envelope functions are control helpers for correctly shaped,
nonnegative supplied caps, not a validated public certificate API for
arbitrary inputs; they use zip and do not validate those preconditions.
This does not weaken the theorem or the advertised scalar controls.
Neither the theorem nor this audit executes a numerical optical transport
wrapper, proves an outer inverse lower bound, or completes blind full18.

Evidence: `experiments/seven_degree_rotor_transport_independent_audit_2026_09_27.py`
and `seven_degree_rotor_transport_independent_audit.json`. The report binds
the final author note, control and report, the retained response/sign-design
premises, and this independent note/control.
