> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_COEFFICIENTS_2026_09_27.md)

# Original unclipped affine coefficients on the seven-degree domain

September 27, 2026. `risley_lattice/seven_degree_coefficients_2026_09_27.py`
compiles the actual canonical reduced source to an immutable expression DAG.
Every expression is original and unclipped. Compilation accepts no record,
point or optical value; there is no numerical enclosure entry point in this
module. The symbolic full200 source has 88,560 nodes, 400 coefficient rows,
fourteen nonlinear inputs and the full four-coordinate native affine fiber.

This is a source-checked specialization of the existing coefficient compiler,
using the separately proved seven-degree branch domain. The source equations,
affine decomposition and scalar branch method are previous results. The new
component reconstructs their original smooth formula in an executable DAG,
with every square-root/reciprocal domain tied to an actual node. It does not
establish a derivative bound by numerical evaluation or solve the inverse.

## Domain and source recognition

The nonlinear input order is

    h1,h2,h3,a1,a2,a3,p1,p2,p3,n1,n2,n3,b_x,b_y.

These are the existing fourteen transformed coordinates at original indices
0 through 11,14,15. The four affine coordinates, at indices12,13,16,17, remain

    (d_W,gap,source_x,source_y)
    in [50,200] x [2,15] x [-5,5] x [-5,5].

The compiler takes the actual source nonlinear box and INTERSECTS it with
the proved rational domain: wedge tangents |a_i|<=1/8, beam tangents
|b_axis|<=15/32, and the usual h,p and stored-binary glass bounds. This
contains all native seven-degree wedges and twenty-five-degree beams, as
proved in `SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md`. An empty
intersection yields unresolved with no DAG. This operation covers only the
declared intersection. An outer search must retain the source points outside
it; the compiler makes no full-prior coverage assertion.

`_recognized_cell` reconstructs a fresh complete `ReducedTransferGraph` and
requires every canonical polynomial equality and branch guard, the exact
native prior descriptors, original variable order, rational clock and
output associations. Bounds may tighten and additional constraints/auxiliary
coordinates may be present. No original coordinate may broaden. The additional
conditions stay source restrictions; they are not established by a formula
upper witness. The complete source fingerprint includes them and is checked
again after compilation. The exact clock is k/20, not a statement about every
binary floating-point timestamp from the forward program.

The compiler reads operations from another freshly reconstructed canonical
reference, never from mutable diagnostic operations attached to the supplied
graph. Required source equations are checked before that reconstruction.
Changing the supplied diagnostic operation list cannot change the result;
changing a required source equation prevents compilation.

## Original canonical operation reconstruction

For ordinary canonical assignments, the compiler translates the exact source
polynomial and applies its original value, positive square-root or ratio
operation. Every operand is an already reconstructed nonlinear source
coordinate. No geometry/source placeholder is set to zero or any other
value, and no latent auxiliary witness is sampled.

Each original `PrismExit` is reconstructed using

    R2=Q^2+V^2, L=Q*x+V*B, e=sqrt(R2-L^2),
    u=(Q*L-V*e)/R2, t=(V*L+Q*e)/R2.

The source tangential/unit equations imply
Q*u+V*t=L and (Q*t-V*u)^2=R2-L^2. Its nonnegative transmitted guard selects
Q*t-V*u=e, giving precisely these formulas. Source positive-root assignments
likewise select the canonical square-root branch. Thus a solution of the
recognized source on the restricted domain has these reconstructed values;
the stored diagnostic evaluator is unnecessary.

Every canonical nonaffine, nonoutput variable receives a DAG node. All these
nodes are retained even when only sparse rows are selected, so unused source
domains are not erased. The program contains no minimum, maximum, clipping
or artificial denominator floor. Every square-root and reciprocal operation
has a node-indexed proof binding for its actual argument, and every original
exit has a raw radicand/forward binding.

## Positive domains are theorem-backed, not evaluated intervals

The seven-degree proof uses horizontal UNIT-direction components, not
slopes. It proves, at every stage and both axes,

    |incoming x|<3/4, B>1,
    T=c*B-s*x>25/32,
    normalized exit root chi>1/5,
    outgoing vertical t>1/20,
    chi^2>759/16384.

Here Q/R=c, V/R=s and R^2=1+a_i^2>=1. Consequently the actual unscaled
exit radicand is R^2*chi^2>759/16384. The graph D=Q*B-V*x=R*T exceeds25/32,
so its transfer denominator t*D exceeds5/128. The complete guard inventory is:

* rotor half-tangent denominators1+h^2 and1+p^2 are at least1;
* beam/face norm radicands and the beam norm denominator are at least1;
* glass radicands n^2-x^2 exceed1;
* the unscaled exit radicands exceed759/16384, with R2 at least1;
* transfer A/Bg denominators t*D exceed5/128;
* air-slope denominators t exceed1/20.

These bounds apply to the exact original formula on the complete restricted
box. They are established by the prior scalar theorem plus reconstructed
rotor identities, not by naming a flag `smooth`. Every actual nonlinear
domain node must occur in the guard inventory or compilation fails. Fresh
verification rebuilds both the node arguments and their theorem bindings.

The formulas therefore have a smooth extension to a neighborhood of this
compact restricted box. This does not imply that natural interval evaluation
on one broad box succeeds: repeated rotor and ray dependencies can still make
an interval radicand straddle zero. The metadata does not authorize silently
overriding a generic evaluator with guessed bounds. Any future use of these
analytic floors in arithmetic must independently validate this source binding
and its complete domain premise.

## Exact affine extraction from source output polynomials

For each actual canonical output polynomial, split every monomial according
to its occurrence of a coordinate in (d_W,gap,source_x,source_y). More than
one affine occurrence is rejected. Reconstructing the original polynomial
from the five resulting coefficient polynomials is checked exactly before
those coefficients are translated to DAG expressions.

The independently expected form is

    Y=beta+T3*d_W+J*gap+K*source_axis,
    beta=6*b_axis*K+3*H.

The other axis's source coefficient is exactly zero. Output row bindings
record the actual source output index, sample/axis order, five original
coefficient polynomials and five named DAG outputs. They are reconstructed
from actual equations; the compiler does not trust a user-supplied mapping
or silently permute prisms. Singleton, zero-wedge and coincident-speed
strata remain in the box. No gain/rank division is performed.

The full native affine box is used even when the source narrows its geometry
or source bounds. That larger fiber is a sound outer relaxation for exclusion.
An upper formula witness still proves neither the additional source
constraints nor exact native angular membership, physical existence, a
full-record fit, uniqueness or recovery.

## APIs and controls

`compile_seven_degree_coefficients(graph,row_keys=None,max_nodes=...)`
returns a ready source declaration and immutable DAG, or unresolved with no
usable DAG. Node exhaustion is transactional; the local builder is discarded.
The cap does not bound source-graph recognition, temporary memory or runtime.
`verify_seven_degree_coefficients` freshly recompiles against the caller's
actual graph and row selection and compares the entire result, both by value
and by canonical digest. Boolean/integer aliases cannot change scope flags.
`coefficient_input_box` only checks exact input containment; its result does
not replace source replay. Its scalar inputs are exact integers/Fractions.

`experiments/seven_degree_coefficients_control_2026_09_27.py` passes43
symbolic checks, including independent polynomial extraction for every
two-sample row, complete guard inventories, narrowed/empty intersections,
full native affine retention, sparse order, added restrictions, source
corruption, self-hashed metadata corruption, in-flight source mutation and
the full200 compilation. Optical evaluation, observations, witnesses and
contractors are patched to raise. The source-bound report is
`experiments/results/universal_attack_2026_09_27/seven_degree_coefficients_control.json`.

No numerical optical coefficient, derivative, Taylor bound, record or inverse
candidate was evaluated. All frozen v1-v8 files remain unchanged.
