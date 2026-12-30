> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_OUTPUT_BAND_INDEPENDENT_AUDIT_V16_2026_09_27.md)

# Independent audit of the terminal output-band extension

September 27, 2026. The mathematical and code review supports the new
terminal bounds. No substantive defect was found. This audit changes no
author or frozen file and evaluates no optical state, observation, record,
expression, derivative, contractor or forward map.

Reviewed author files are `terminal_output_band_v16_2026_09_27.py`,
`TERMINAL_OUTPUT_BAND_V16_2026_09_27.md`, and the author control/report.
The older `REGULAR_OPTICAL_BOUNDS_2026_09_17.md` and
`T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md` were read directly.

## Contact ratio and derivative constants

The reduction to n=13/10 is sound: at fixed q and R=sqrt(1-q^2), the
denominator sqrt(n^2-q^2)+q^2 R is nondecreasing in n. At q=0 the ratio
is simply zero. With r=R/T, the reduction has 0<=r<=10/13<1, and the
unsquared denominator factor is (1-r^2)(1+q^2 r)>0.

I reconstructed the ratio square and sextic P from the definition rather
than accepting the displayed coefficients. Independently of the author's
sixteen-cell Bernstein proof, exact Sturm division gives degrees
6,5,4,3,2,1,0. Its endpoint sign strings are

    r=0:     +,+,-,+,+,+,+,
    r=10/13: +,+,+,-,-,+,+.

Both have two variations. There are no endpoint zeros, P(0)=9 and
P(10/13)=42849/28561, so P is strictly positive on the complete scalar
interval. The audit control also checks every exact Sturm remainder.
Therefore |B0|/A0<3/11 is proved without sampling a ray or an optical state.

In the output-eliminated derivative the face cosine cancels exactly after
using m=s/c and b0=B0/A0. The prefactor Delta A0/(R^2 v) is at least 3/10
on the strict positive branch: Delta=(n^2-1)/(T+R)>=n-1, A0>=1 and
0<R^2 v<=1. It is legitimate to replace that prefactor by its lower bound
only after the bracket lower bound is positive; the note does so.

For |m|<=1/3 the result is (3d-2|F|)/11, positive in |F|/d<3/2.
For |m|<=27/100 it is (3057d-1791|F|)/11000, positive in
|F|/d<1019/597. The latter cap contains tan15 degrees because
(173/100)^2<3. The native18 cap follows from the rational sine/cosine
envelopes at pi/10 and pi<22/7. The stored-binary glass endpoint is above
13/10; no native endpoint is tightened.

The older note already implies the unspecialized band 27/19. The audit
checks its coefficient 486/2125 and its 144/2125 in-distance specialization.
Thus the new 3/2 native band is a real improvement over 27/19. The frozen
v15 band 6965/5662 was narrower, as the author now explicitly acknowledges.
That correction does not affect v15's separate common-margin inner theorem.

## Fibers, branch guards and scope

At fixed incoming state the admissible projected-face domain is a connected
Snell interval. Strict positive outgoing vertical direction is part of the
original branch. Positive derivative at every output in an open band makes
the clipped output nondecreasing. Between two in-band values the intervening
curve remains in the band, so the derivative lower bound controls their
separation. The preimage of a closed interior output interval is empty or
an interval; it need not contain a preimage of that interval's center.
The scalar implementation correctly uses d_lower and the largest absolute
output endpoint, retains equality as unresolved at the derivative boundary,
and never claims root existence.

The interval diameter is within one fixed upstream fiber. It does not bound
the union of fibers over the fifteen other coordinates. The author added
explicit machine-readable flags for this distinction before final binding;
the audit checks them. A nonzero fixed
rotor factor allows division by its magnitude to obtain an amplitude bound;
zero rotor factors give no amplitude readout. Native18 refers to the last
wedge cap. Terminal15 does not restrict unknown upstream wedges beyond the
original strict physical guards.

I independently reconstructed the guarded quartic identities with free
symbols. In both new output bands, M W<d. Hence
L=(d-mY)/G >= (8/11)(d-MW)>0, using the one-prism transfer gain G<11/8.
Also L-mWq=(d-mY)(1-mg)>0, where 1-mg>0 follows from the native projected
slope and incoming-unit-direction bounds. The polynomial and sign guard
reconstruct the positive transmitted root, including the simultaneous-zero
tangential factors. No division by those zero factors is introduced.

## Rectangle kernel and symbolic source binding

The collected polynomial is exactly z_(i+1) z_j-z_i z_(j+1). Repeated
variables are treated as powers; even powers of a zero-straddling interval
have lower endpoint zero. Signed coefficient multiplication is correct.
The new independent generic fixture z0=1, z1 in [-1,1], z2=-1/2 gives
the real defect z1^2+1/2 in [1/2,3/2], proving that retained squares matter.
An independent rational complex multiplication engine checks a different
unit character and both positive/negative amplitudes.

This recurrence test is necessary only. A geometric sequence with ratio 2
can pass while violating unit-modulus rotor membership. A sequence with
initial zeros and a later nonzero value can also pass a short set of these
homogeneous minors. The code correctly returns unresolved, not feasible.
Zero-containing rectangles, equality and exhausted pair budgets survive.
Caller-selected pair order, Boolean index aliases, altered bounds and forged
provenance are checked by fresh replay.

The source compiler binds the graph fingerprint and freshly checks the
actual terminal rotor identities through the frozen reduced-rotor port
adapter. Common normalization by sqrt(1+a3^2) cancels from the quadratic
minors. The full original source graph is retained; no constraint or prior
is replaced. The audit uses only a small symbolic graph with numerical
evaluation methods patched to fail, not the author's full200 compilation.

This is a source binding of algebraic rotor consequences, not a new proof
of arbitrary caller-supplied upstream physics, native-prior semantics or
data-derived inverse rectangles. Those original constraints and rectangle
provenance remain explicit obligations. The old fixed-speed convex inverse
and fifteen-coordinate confinement bottleneck remain unchanged.

## Evidence

New script: `experiments/terminal_output_band_independent_audit_v16_2026_09_27.py`.
New report: `experiments/results/universal_attack_2026_09_27/terminal_output_band_independent_audit_v16.json`.
It binds the author module, note, control and report plus the read prior
sources. All optical execution and instantiated-observation counters are
zero. A successful generic or source-only control is not an optical inverse
execution or an observed exclusion.
