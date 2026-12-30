> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHYSICAL_ACCEPTANCE_2026_09_27.md)

# Original-physics acceptance for proposed extension witnesses

September 27, 2026. New interface:
`risley_lattice/physical_acceptance_2026_09_27.py`. Actual optical construction
is symbolic, with uninstantiated target and allowance inputs. The callable
numerical acceptance/replay paths are not executed in this work. No optical
state, record, forward evaluation, contractor or physical fit is used.

## Existing capabilities reused

The clipped extension and its source compiler already provide a globally
defined coefficient proposal. Their upper witnesses explicitly do not prove
native angular membership, transmission or additional source restrictions.
`center_affine_binding_2026_09_27.py` binds data and deterministic tolerances,
but still makes no physical existence claim. Clipped chi is never a valid
certificate of the original exit-root margin.

`exact_prior.py` already supplies exact algebraic endpoints for all native
angular coordinates. Its integer polynomials and Sturm-isolating intervals
represent speed +/-3.5 Hz, wedge and phase +/-18 degrees, and incident beam
angles +/-25 degrees. All three glass intervals use the original stored
binary64 endpoints spelled 1.3 and 1.8. The rational angular outer box is not
this native prior. Reusing these endpoint objects avoids new transcendental
arithmetic. A rational transformed coordinate is compared with its unique
cap by exact polynomial evaluation and Sturm root count inside the existing
isolator. Endpoints remain closed.

`fmodel.py` supplies an older validated physical forward model with stated
libm envelopes and positive margin checks. It was not called. Existing exact
optical sign encoders and real-algebraic backends also remain available, but
their strict-branch encodings or solver trust are not silently substituted
for a closed-branch witness proof. `exact_recovery_queries.py` already records
the inverse tangent map back to native units.

## The candidate and the source obligations

An extension-profile witness is only a proposal. The new numerical interface
takes one exact rational transformed eighteen-coordinate point, including
the actual four affine coordinates. Its physical native vector is defined
exactly by

    N_i=20*atan(h_i)/pi, ax_i=180*atan(a_i)/pi,
    ay_i=360*atan(p_i)/pi, beam_axis=180*atan(b_axis)/pi,

with glass, distance, gap and source coordinates unchanged. This certifies
that exact vector if all gates pass; it does not certify a rounded exported
angle vector. There is no parameter-order permutation and no fixing of
hardware before proposing a candidate.

Compilation first reuses the frozen actual-source recognition and fixed
whole-domain prior checks. A fresh canonical reduced graph then supplies
the operation semantics; the caller's floating diagnostic operation list
is not trusted. All eighteen inputs remain formal. Every canonical lifted
variable is reconstructed from those inputs. Any additional lifted source
variable instead receives a separate exact candidate witness input, with
its original source bounds and constraints retained.

For a canonical prism write R2=Q^2+V^2 and L=Q*x+V*B. The compiler uses

    E=sqrt(R2-L^2),
    u=(Q*L-V*E)/R2, t=(V*L+Q*E)/R2.

There is no clipping, absolute-value repair or denominator clamp. The actual
root radicand must be nonnegative and the raw t must be strictly positive.
Every other original square root and ratio retains its domain, and ratio
denominators are required positive. The default allows closed E=0 critical
exits; strict_transmission=True explicitly replaces each exit-root condition
by strict positivity. A closed-branch certificate is never relabeled strict.

Exact expansion gives Q*u+V*t=L and Q*t-V*u=E. Also u^2+t^2=1, since
L^2+E^2=R2. These identities, the rotor unit identities and direct assignment
semantics establish the original matched canonical equalities. In particular,
the shared energy and gain identities follow without an interval residual
test or a numerical tolerance. The source checker already verified that
these required equations have not changed.

Every actual source bound, including narrowed affine/auxiliary bounds, and
every source inequality is separately a mandatory predicate. Every added
equality requires an enclosure exactly [0,0]. Merely containing zero is never
an existence proof. No generic flag that says constraints are satisfied is
accepted. Unsupported relations, missing auxiliary values or an unresolved
equality prevent physical acceptance.

## Fit and original-root agreement

The candidate is checked against original physical output expressions, not
against independently chosen coefficients from an interval coefficient box.
For the caller's exact selected target y_i, base deterministic allowance eta_i
and nonnegative threshold s, the two predicates are

    eta_i+s+F_i-y_i >= 0, eta_i+s-F_i+y_i >= 0.

Targets and allowances are formal inputs during source compilation. The
numerical API checks actual nonnegative allowances and binds actual row order,
source, native point, auxiliary values, threshold and arithmetic settings.
Measurement/storage errors and any RMS-to-coordinate conversion remain
caller obligations. The model uses the exact clock t_k=k/20; a different
floating timestamp convention needs its own error or source binding.

Optional data mode also binds the same cap
max_i(|y_i|+eta_i+s)<=R<165063/3125. For each selected sample/axis, its original
unclipped second and third roots are required to satisfy

    R2-L^2-m_i^2*R2 >= 0,

where m_i is the existing proved normalized root floor for that declared R.
This checks original roots directly. It never reads the clipped chi diagnostic
to establish agreement. Universal mode needs no additional positive exit-root
floor. The direct original-output fit itself does not depend on any clipped
coefficient proposal being correct.

If native membership, all original domains and source restrictions, and all
selected fit predicates are proved, the reconstructed values form an actual
closed source witness at that exact native parameter vector. This alone is
not labeled physical reconstruction. The earlier closed outer graph is not
asserted to equal the closure of the strictly physical domain.

The returned physical_existence_proved and strict_physical_witness_proved
flags additionally require strictly positive lower endpoints for EVERY
original exit radicand. This requirement applies even when the requested
program uses closed mode. A boundary-only witness instead returns
accepted_closed_source_witness and closed_source_witness_proved, with the
strict physical flags false. Thus closed cases remain represented without
being promoted to a strict physical solution.

A full declared-record physical-fit claim additionally requires every one
of its 2*n sample/axis rows; a full200 claim requires n=200 and all 400 rows.
The separate closed_source_full_declared_record_fit_proved flag has exactly
its stated weaker scope. Neither strict nor closed acceptance proves unique
recovery or accuracy relative to an unknown generating vector.

## Executable scope and remaining limitations

`compile_physical_acceptance` and `verify_physical_acceptance_program` perform
source-only construction/replay. `enclose_physical_acceptance` and
`verify_physical_acceptance` are callable numerical entry points, deliberately
unexecuted on optics in this phase. The latter replays the actual source and
whole calculation; source fingerprints are checked again after compilation
and enclosure. The interval-predicate kernel always requires lower bounds
on the correct side, and exact zero for equalities.

The interface supplies a sufficient acceptance check, not a complete equality
decision procedure. Irrational exact candidate coordinates, irrational extra
auxiliary witness values, added identities whose ordinary interval enclosure
does not collapse to zero, and exact boundary predicates obscured by finite
rounding can remain unresolved. Increasing precision helps strict slack but
does not by itself prove an exact equality. Existing real-algebraic tools may
support a later separately audited extension. These limitations are explicit;
no open physical subset is silently declared infeasible or removed from the
full native target.

The control uses exact scalar native-cap comparisons, generic predicate/root
tests, free symbolic prism identities, source mutation tests, and full200
symbolic construction. It instantiates no physical candidate or optical
record. Useful optical acceptance precision, successful physical witnesses,
fair global coverage and general seven/fifteen-degree recovery remain open.

A generic scalar regression makes the clipped-root trap explicit: at w=2,
clipping w to [-4/5,4/5] gives a positive diagnostic sqrt(1-clip(w)^2)=3/5,
although the original radicand 1-w^2=-3 is negative. Such diagnostic positivity
cannot pass the new original-root gate. Separate generic boundary checks
retain a zero root as a closed witness condition while withholding strict
physical existence. The current source/primitive control passes 73 checks;
its full200 symbolic program has 149599 DAG nodes and 818 formal inputs.
