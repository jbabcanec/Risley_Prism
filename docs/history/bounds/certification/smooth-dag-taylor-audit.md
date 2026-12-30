> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SMOOTH_DAG_TAYLOR_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of selected smooth DAG jets and Taylor bounds

September 27, 2026. The generic source was reviewed independently and the
separate control passes45 checks. No correctness defect was found.
Only abstract expression DAGs were evaluated. No optical graph, state,
record, point, coefficient program, derivative or contractor was evaluated.

The audited module is `risley_lattice/smooth_dag_taylor_2026_09_27.py`.
This review concerns mathematical inclusion and proof replay, not a practical
optical bound or an assertion that any wide optical interval will evaluate
successfully.

## Whole source domains and selected derivatives

The module first evaluates the ENTIRE actual immutable source with the
previously audited exact outward value arithmetic. That pass includes unused
nodes and their domain failures. A selected polynomial output therefore
cannot erase an unused division by zero. Only ancestors of caller-selected
outputs receive derivative entries, and the caller supplies the actual
ordered gradient coordinates and directional seeds again at replay.

Each selected input receives its coordinate basis gradient, and a specified
direction receives a constant first series coefficient. A direction interval
means a family of fixed vectors d, independent of the evaluation point q.
The second result encloses D^2 f(q)[d,d] for every q and every such vector.
It does not differentiate a q-dependent direction field. Partial gradient
selection leaves other entries zero, while directional seeds may still use
all actual input coordinates; these are distinct declarations.

Each active square root requires a strictly positive enclosed value. This is
conservative: even a syntactically constant sqrt(0) is refused if active.
Inactive zero roots can remain valid in the full value pass. Minimum/maximum
nodes require either exactly the same operand or a strict whole-box interval
ordering that chooses one branch. An unresolved seam is not differentiated.
The derivative of a selected smooth expression can be valid despite an
inactive nonsmooth source expression; no claim that every source output is
smooth is made.

## Independent derivative formulas

Write a degree-two input jet as a+b*t+c*t^2. Its c is already one half of
the second directional derivative. Addition and multiplication use exact
truncated formal polynomial arithmetic. The specialized formulas are

    square:      (a^2, 2ab, b^2+2ac),
    reciprocal:  (a^-1, -b*a^-2, b^2*a^-3-c*a^-2),
    sqrt:        (r, b/(2r), [c-(b/(2r))^2]/(2r)), r=sqrt(a)>0.

The implementation agrees with these identities, including negative
reciprocal domains. Repeated squares use interval squaring, preserving a
nonnegative lower bound when the interval crosses zero. Replacing a jet's
constant coefficient by the independently enclosed original source value is
sound: both contain the same actual pointwise value and the source bound can
be tighter than a generic product. This replacement does not delete source
domain checks. Gradient propagation separately uses the existing exact
`ArithmeticDual` chain rules, whose intervals are then paired with the same
source value.

The independent control differentiates a two-variable cubic with SymPy,
including mixed Hessian terms and signed directions, then checks exact
rational probes against the returned bounds. Separate positive-radical and
positive/negative reciprocal cases check the half-second convention without
floating approximations. These controls accompany the symbolic chain-rule
argument; finite probes alone would not prove a whole-box inclusion.

## Taylor and corner envelopes

The center is an exact singleton contained in every declared input interval.
Every varying input must be included in the Taylor coordinate list. An
omitted singleton remains part of the caller-bound full source, with zero
displacement. Set Delta=Q-center. The whole-box directional jet is evaluated
with d ranging over Delta. Taylor's integral remainder is therefore contained
in its degree-two coefficient interval directly:

    f(center)+Df(center)*(q-center)+c2(Q,Delta).

There is no additional factor of1/2 or multiplication by a radius. The
second-derivative factor is already represented by c2, and the displacement
is already present in its seed. Convexity of the input box keeps each segment
from the center inside the domain on which the selected derivatives were
certified.

At a lower corner all coordinate displacements are nonnegative, so gradient
lower endpoints define an affine lower bound and upper endpoints an upper
bound. At the upper corner every displacement is nonpositive, so endpoint
choices reverse. The code applies that sign rule coordinate by coordinate,
including harmless singleton coordinates. It computes exact rational affine
constants/ranges and intersects these with the independent natural and center
Taylor intervals. An empty intersection is unresolved, never an exclusion
or existence conclusion.

An independent product example verifies the planes and their nonnegative
remainders over [1,2]x[3,4]. A separate shared-input linear cancellation
1+x-x on [-1,1] gives natural interval[-1,3] and a Taylor interval[1,1].
This is a generic arithmetic control, not an optical bound.

## Replay and resource semantics

Fresh verification binds the complete actual DAG, exact input intervals,
output order, coordinate order, every direction interval, center, corner
policy and optionally caller-required precision. It recomputes all value
passes, jets, corner coefficients and intersections, then compares the entire
certificate by both value and canonical digest. Boolean/integer-equivalent
field corruption is independently rejected. Corrupt derivative fields,
source traces or semantic flags are
rejected. A stored hash or claimed ready flag is not the proof.

Value node/work/bit limits retain the frozen arithmetic meanings. The
derivative-entry cap limits accepted gradient/series storage; it is not a
count of elementary integer arithmetic operations or temporary allocation.
Each value pass receives its declared work cap independently. Resource or
active-domain refusal returns unresolved without usable partial derivative
or Taylor output. Full proof replay itself is not bounded by an external
search step counter. Nothing in this interface proves a practical runtime
or finite optical recovery rate.

## Evidence

The separate script is
`experiments/smooth_dag_taylor_independent_audit_2026_09_27.py`, with report
`experiments/results/universal_attack_2026_09_27/smooth_dag_taylor_independent_audit.json`.
Its45 checks cover independent symbolic gradient/Hessian values, interval
directions, partial coordinate semantics, Taylor cancellation, signed corner
planes, missing coordinates and invalid centers, active and inactive seams,
unused source domain failures, all resource-cap types, forged derivatives,
and changed caller selections. Optical construction/evaluation APIs are
patched to raise throughout.

The result remains generic. Applying it to a seven-degree optical coefficient
or cofactor requires a separate fresh actual-source compiler and matching
restricted input domain. Analytic branch margins do not guarantee that a
wide natural interval pass succeeds, and no such optical execution occurred
in this audit.
