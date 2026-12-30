> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_HARMONIC_CUT_INDEPENDENT_AUDIT_V17_2026_09_27.md)

# Independent audit of the terminal harmonic constraint

September 27, 2026. This reviews the v17 terminal harmonic theorem and its
generic certificate implementation. It uses free algebra, whole-domain
rational envelope arithmetic and unrelated dimensionless DAGs only. It does
not evaluate an optical or rotor state, a record, a derivative box or an
optical expression. Frozen v1-v16 files are unchanged.

## Optical implication

The v16 small-output gate applies separately to each selected original axis
and forces its three half-margins. Holding all upstream quantities fixed,
flattening the last face stays in the same half-margin interval: q is
increasing in its face sine, and its endpoint values are the original q and
the incoming a. Positivity of the forward component and the outgoing
half-margin follow before any derivative is integrated. The existing v15
response theorem therefore applies on this entire scalar interval.

From v*T-B*R=q*s*(T-R), the exact inverse gain identity gives
|1/M-1|<39/109. Write the outgoing angle as arcsin(q)-arcsin(s). Its
derivative is (T-R)/(c*R), so the derivative of its tangent is
(T-R)/(c*R*v^2). The half-margin bounds integrate to 65/56. Thus

    |F0|/d < 148/(14*109)+65/56+39/109
             =9861/6104 <13/8 <1019/597.

This uses the original output position, including source and distance. The
flat reference retains all native upstream physics and terminal glass; no
hardware is supplied. Its independence of terminal speed, phase and wedge
amplitude is a consequence of the zero terminal face, not an assumption
that the upstream response is constant in time.

Positivity on the flattening interval bounds every intermediate output by
the two endpoints. Substitution in the independently audited v16 terminal
band gives the lower derivative 1173*d/88000. The exact output-eliminated
derivative and the free caps give the upper coefficient 84463/7168<12.
Both hold for either face sign and include a zero face by continuity. The
integral gain representation does not divide by the wedge or a rotor factor.

## Noise and elimination

The unit-vector square identity, summed over the selected samples, proves
the two-sided amplitude inequality even when the gains differ in every axis
and sample. Both closed amplitude sectors retain zero. For N original
samples and m selected samples, the conservative squared allowance is
N*m*(eta_x^2+eta_y^2). Replacing N by m is not justified. The two applications
of Cauchy-Schwarz are sufficient without phase spread or rotor separation.
The selected rows must first satisfy the noise-adjusted output gate for the
same candidate class. For example the original RMS contract supplies the
coordinate allowance sqrt(N)*eta_axis; a tighter independently certified
coordinate allowance can also be used.

For positive d,m and nonnegative noise, the amplitude interval test follows
by intersecting the original amplitude interval with the two derived scalar
half-lines. Its projection is exactly the interval with the lower endpoint
at a_minus and the upper endpoint at a_plus. This is exact for this one
relaxation; separate row equations need not have any common realizing
amplitude. Each remaining gap is affine in the same four coordinates, so a
lower bound on all sixteen corners is a lower bound throughout their box.
Either completed gap may exclude. A negative lower bound cannot be squared
to manufacture exclusion, and equality with the noise budget is retained.

## Implementation and scope

The module forms the oriented correlation by multiplying the supplied
unoriented correlation output by the sector exactly once. It freshly checks
joint four-coordinate affinity, exact input intervals, selected indices,
original N, both RMS allowances and positive distance. Grouped and collected
expressions are alternative complete proofs; neither a partial polynomial
nor a partial corner list is accepted. Original operation-domain nodes stay
in the DAG prefix, including unused roots and reciprocal domains.

The verifier reconstructs the certificate from caller-owned source and
settings and also checks a canonical typed digest. The independent controls
exercise both upper and lower exclusion, an entire feasible generic family,
one adverse corner, exact noise equality, caps, domain failure, changed
context/source/box, corrupted corner lists and bool/integer aliases. The
examples have no optical source association.

No defect was found. The implementation correctly leaves optical source,
data-margin and physical-existence flags false. A future optical adapter
must bind the actual unoriented finite correlation, both axes and their
sample correspondence, the original noise contract, the closed amplitude
sector and a complete proof of the selected output gates. This audit proves
neither an actual optical exclusion nor full18 reconstruction.
