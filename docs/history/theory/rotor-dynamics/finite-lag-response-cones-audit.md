> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_LAG_RESPONSE_CONES_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the shared-factor finite-lag support kernel

September 27, 2026. Reviewed
`risley_lattice/finite_lag_response_cones_2026_09_27.py` and
`FINITE_LAG_RESPONSE_CONES_2026_09_27.md`. No defect was found in the
support algebra, caller-context replay or stated scope. This is a separate
review of a generic exact kernel, not an optical validity certificate.
All fixtures are abstract rational polytopes. No optical states, records,
expressions, derivatives, contractors or forward calls are evaluated.
No observations are instantiated, including zero observations.

## Mathematical audit

The polytope contains the common positive factor H and three nonnegative
columns b_j with

    L_j<=b_j<=U_j,         ell_j H<=b_j<=u_j H.

For any given H, each column interval is nonempty precisely when
L_j<=u_j H and ell_j H<=U_j. Thus the initial factor restriction by
L_j/u_j and U_j/ell_j is exact, with the separately handled zero cases.
In particular u_j=0 with L_j>0 is inconsistent; a zero column with
L_j=0 remains permitted. Restricting H before support evaluation is
essential and is independently tested on an interval that shrinks to[8/3,5].

After this restriction, each column's lower endpoint is the maximum of
two affine functions and its upper endpoint is the minimum of two affine
functions. At a fixed increment sign, the corresponding support is a
continuous piecewise affine function of H. Every change of affine piece
is among the module's six possible crossover values. Feasible endpoints
and those crossovers therefore suffice for both extrema, even when neither
extremum is attained at a factor endpoint. The independent first fixture
has both extremizers at H=2 strictly inside[3/4,4].

Since b_j>=0, the minimum over the increment box uses every lower increment
endpoint, and the maximum uses every upper endpoint. Selecting each b_j
endpoint by the sign of that selected increment is exact. If a sign spans
zero, there is no justification for freezing the sign at the increment
midpoint; the source correctly avoids this. Zero increments and columns
are retained without division.

The distance interval is positive and is multiplied only after the full
signed normalized support is found. For a negative lower endpoint the
largest distance minimizes the result; for a negative upper endpoint the
smallest distance maximizes it. Distinct positive-range, negative-range
and sign-crossing fixtures verify these cases by exact enumeration.

The synchronized wrapper preserves one common increment c in
Delta s_j=A_j*c+e_j. For fixed b,A,e,d the objective is affine in c, so
its extrema over c occur at the two endpoints. At each such endpoint,
the three resulting increment intervals are exact images of independent
amplitude and mismatch intervals. Taking the hull of the two endpoint
supports is consequently exact for the stated abstract relaxation, even
when c and amplitudes have mixed signs. A singleton c=0 with zero mismatch
returns exactly[0,0]. This is a formal return fixture, not an optical record.

The physical argument is conditional on actual whole-domain bounds.
Integrating the affine inequalities in(b,H) retains the same response
polytope for the averaged pair, and permits all other hardware to remain
unknown within proved bounds. Different temporal pairs may have different
averaged factors. The source does not certify trigonometric increment
enclosures, physical attainability of a polytope extremizer, or termination
of a rotor cover. Its `source_binding_verified=False` correctly states that
limitation. The note credits the earlier finite-lag/order mechanisms and
preserves the distinction from a conditional sign-design inner inverse.

## Independent exact controls

The independent script constructs the original four-dimensional polytope
in(H,b1,b2,b3), enumerates every four-row active set, solves with a separate
Fraction Gaussian eliminator, and checks all original inequalities. It
then evaluates the objective at all increment and distance endpoints.
This method does not reuse the implementation's factor restriction,
crossover list or support selection. Six fixtures include zero columns,
singletons, infeasible hypotheses and mixed signs. The same method with
independent enumeration of amplitude, mismatch and common-c endpoints
checks the synchronized wrapper. This supplements the author's separate
vertex controls with distinct fixtures and adversarial checks.

Replay is rebuilt from caller-owned intervals. Tests corrupt the enclosure,
status, feasible factor interval, hash, witness, and optical source flag;
change each caller interval class; and alter nested synchronized proofs.
The tagged canonical representation rejects Boolean/integer and
Fraction/integer aliases, rather than relying on Python's loose equality.
Malformed finite certificates, non-string metadata keys, floating inputs,
Boolean numeric inputs, negative response bounds and nonpositive factor
or distance intervals are rejected. These checks concern finite ordinary
certificate objects; no claim about hostile custom Python object behavior
or arbitrary cyclic containers is needed for the certificate format.

The exact support theorem concerns an outer relaxation. A successful replay
does not turn its mathematical witnesses into optical candidates. An
inconsistent abstract hypothesis set is reported as such, without an
optical feasibility claim. Boundary equality survives the closed support
calculation. Any later comparison with observations must apply the declared
deterministic pair allowance and exclude only by strict disjointness.

Evidence: `experiments/finite_lag_response_cones_independent_audit_2026_09_27.py`
and the source-hashed `finite_lag_response_cones_independent_audit.json`
report under `experiments/results/universal_attack_2026_09_27/`.
