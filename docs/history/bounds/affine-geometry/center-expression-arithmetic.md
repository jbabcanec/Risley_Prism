> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_EXPRESSION_ARITHMETIC_2026_09_27.md)

# Replayed arbitrary-precision arithmetic for a generic center expression

Date: 2026-09-27. This is an arithmetic component, with abstract controls only.
No optical observation, physical state, optical center, optical expression DAG,
forward value or optical contractor was evaluated. The current inverse problem
is not solved by this component.

## Existing work and the concrete addition

`validated_arithmetic.py` already supplies exact-integer outward dyadic
arithmetic, including square roots at zero. Its arithmetic is reused, not
reimplemented or claimed as new. Its optical formula and positive-margin
`WidthContext` are not called. The earlier `profile_affine_arithmetic.py` and
`affine_validated_arithmetic.py` concern their stated conditional profiles and
hardware assumptions; they are not a general evaluator for the new full
fourteen-coordinate center extension. Binary64 interval arithmetic in `ivx.py`
does not provide arbitrary precision.

The new module `risley_lattice/center_expression_arithmetic_2026_09_27.py`
adds an immutable, source-fingerprinted expression DAG; exact interval square,
min/max and algebraic clipping; bounded transactional evaluation; and fresh
replay against the caller's actual DAG, inputs and requested precision. This
supplies a generic arithmetic interface for the center-oracle requirements of
`PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md` and
`PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md`. Compiling either specified
extension into this DAG, proving agreement with physical coefficients on its
declared subset, and validating a physical candidate are separate obligations.

The first interface deliberately has no trigonometric node. The transformed
rotor coordinates permit rational recurrences, so the center compiler does
not need sin/cos. Unknown operations are rejected; there is no libm fallback.

## Exact objects and public interface

`ExpressionBuilder` creates named inputs and rational constants and supports
addition, negation, multiplication, reciprocal, specialized square, square
root, minimum, maximum and `clip(v,L,U)`. The latter means exactly
`min(max(v,L),U)`. It accepts algebraic endpoint expressions and makes no
ordering decision from uncertain intervals. Calling it projection onto
`[L,U]` requires a separate proof that the exact endpoints satisfy `L<=U`.
The min/max expression remains well defined if they do not.

Expression handles implement arithmetic operators, `.square()`, `.sqrt()`
and `.reciprocal()`. A product of the same handle emits a square node.
Expressions from different builders cannot be mixed. Testing a symbolic
handle as a Boolean raises an error. `freeze(outputs)` takes a mapping of
output names to handles and returns an immutable `ExpressionDAG` snapshot.
Adding nodes to the builder later does not change this snapshot.

The evaluator accepts exact scalar inputs or closed rational input intervals:

```
evaluate_dag(dag, inputs, *, bits=128,
             max_nodes=200000, max_operations=200000,
             max_rational_bits=16384, include_trace=True)
verify_evaluation(dag, inputs, certificate, *, bits=None)
dag_fingerprint(dag)
```

Integers, `Fraction` objects and rational strings denote exact rationals.
A finite Python float denotes its exact stored binary rational, not an
intended decimal or an outward enclosure of an unknown real. In particular,
`1.3` and `"1.3"` denote different exact numbers. Booleans and nonfinite
floating inputs are rejected. A caller needing physical or decimal endpoint
enclosures must supply them explicitly; evaluation does not invent them.

Validation checks the actual node types, operation arities, earlier-node
references, unique input declarations and distinct named output mapping.
Cycles, mutable DAG collections, missing/extra inputs and reversed input
intervals are rejected. The fingerprint includes all actual nodes, constants,
input names and named output indices, including unused declared nodes.

## Containment theorem

Put `S=2^bits`, where `bits` is an integer at least 32. All accepted node
enclosures have endpoints `l/S,u/S` with integer `l<=u`. Rounding an exact
rational lower endpoint down and an upper endpoint up uses integer floor
and ceiling, so it contains the original interval. Addition and negation
use exact integer endpoints; multiplication takes the minimum and maximum
of four integer products and rounds outward.

For a reciprocal, the input interval must exclude zero. Since `1/x` is
decreasing on either connected nonzero half-line, its interval is the
outward rounding of `[1/upper,1/lower]`. A zero-containing denominator is
unresolved, including when a strictly positive exact denominator has not
yet been separated from zero at the requested precision.

For square, if `lower<=0<=upper`, its exact interval image is
`[0,max(lower^2,upper^2)]`. Otherwise it is the interval between the two
endpoint squares. Thus this operation preserves nonnegativity without
treating two occurrences as independent factors.

For square root, require `l>=0`. The lower scaled endpoint is
`floor(sqrt(l*S))`, calculated by integer `isqrt`. The upper is
`ceil(sqrt(u*S))`, calculated by `isqrt` followed by an exact integer-square
test. These inequalities prove containment even at zero. An interval with
a negative lower endpoint is unresolved: the primitive never silently
truncates its operand.

Minimum and maximum are coordinatewise increasing. Their interval images
are respectively

```
[min(lower1,lower2), min(upper1,upper2)]
[max(lower1,lower2), max(upper1,upper2)].
```

These bounds are valid with dependent operands as well. They justify
clipping with uncertain algebraic endpoints without selecting a branch.
Induction along the validated DAG proves that every ready output interval
contains the exact output at every point of the supplied input box. A
ready result says nothing about whether an optical state exists.

## Precision convergence, including critical roots

Consider a fixed finite DAG at exact rational point inputs, with finite
exact node values. Suppose every reciprocal's exact denominator is nonzero.
Also suppose every zero-valued square-root operand has an interval enclosure
whose lower endpoint is nonnegative for all sufficiently large precisions.
Examples of this last structural condition are an explicit `max(0,v)` or a
square node. Then, as precision increases and resource caps are enlarged as
needed, evaluation is eventually ready and every output width tends to zero.

Proof is by finite induction. Rounded literals and inputs converge to their
exact values. Arithmetic, min/max and square are continuous. A nonzero
reciprocal denominator is eventually enclosed away from zero. A positive
square-root operand is eventually enclosed inside the positive half-line;
at zero the stated structural condition supplies the domain gate. Square
root is continuous on the closed nonnegative half-line, so its interval
width still tends to zero. No positive derivative margin is needed.

The structural zero-root condition is essential for this implementation.
For example, `sqrt(sqrt(2)-sqrt(2))` is mathematically zero, but ordinary
interval subtraction straddles zero at every finite precision. The outer
square root remains unresolved. Replacing its operand by `max(0,...)`
resolves the arithmetic domain, but claiming that this replacement preserves
an intended formula requires the caller's exact nonnegativity argument.
This module performs no symbolic cancellation or hidden branch repair.

The control uses the abstract expression

```
sqrt(sqrt(max(0, 1/3-z))),    z=1/3.
```

At precisions 32, 64, 96 and 128 the returned interval is exactly
`[0,2^(-bits/4)]`: the separately rounded literal and input first give
`[-2^-bits,2^-bits]`, max clips it to the nonnegative half, and the two
integer square roots yield the displayed endpoints. This exhibits the
quarter-power loss constructively at a double critical root. It is an
arithmetic fixture, not an optical error or angle threshold.

For a non-singleton input box, increasing precision removes rounding error,
not interval dependency or genuine variation across that box. No convergence
of a box enclosure to a singleton is asserted.

## Resource and replay contract

Node and operation caps are checked before accepting the corresponding work.
`max_operations` counts accepted node evaluations, including inputs and
literals. Exact input/literal rational numerator and denominator sizes are
checked, and every accepted scaled dyadic endpoint and precision scale is
checked against `max_rational_bits`. These are logical work/value caps, not
wall-clock or parsing-memory guarantees; temporary integer products can be
larger than accepted entries. Fixed bit caps do not support an unbounded
precision limit and must be enlarged when necessary.

Any cap or arithmetic-domain failure returns `status="unresolved"` and
sets output intervals, midpoints, radii and node trace to `None`. No prefix
enclosure is exposed as a result. The accepted-prefix operation ledger may
be reported, but cannot support a mathematical conclusion. Structural or
configuration errors raise a validation exception. An unresolved result is
neither an exclusion nor an existence certificate.

A ready certificate contains exact output interval pairs, their rational
midpoints/radii, optional node intervals, the actual normalized input box,
DAG/input fingerprints, precision/caps, operation counts and
`physical_existence_proved=False`. Fresh verification evaluates the actual
supplied DAG and actual supplied inputs using the declared settings, then
compares the entire canonical result, including every scope flag and output
mapping. It does not accept a supplied output merely because its self-hash
is consistent. `bits=...` additionally enforces a caller-owned precision;
without it, verification proves the explicitly declared precision only.
Replay consumes the declared computational budget and is not an independent
wall-clock limit for hostile certificate settings.

Rationals serialized as strings and tuples serialized as JSON arrays replay
with the same meaning. All certificate mapping keys must be strings; this
rejects ambiguous canonicalization such as distinct keys `"0"` and `0`
hiding different raw values under the same serialized key. A generic verified certificate binds an expression,
not its alleged application: physical priors, optical source equations,
coordinate conventions, extension selection and admissibility must be bound
by the separate compiler/consumer.

## Reproducible abstract controls

`experiments/center_expression_arithmetic_control_2026_09_27.py` passes
103 checks, including 25 exact rational scalar probes interpreted by a
separate scalar evaluator. Additional checks establish irrational radical
containment by rational-square inequalities through 512-bit precision;
critical-root convergence; dynamic and reversed min/max endpoints; native
binary versus decimal literals; tiny positive reciprocal floors; rejection
of every cap/domain failure without partial output; immutable DAG snapshots;
and rejection of changed inputs, graph, precision, scope, ledger and
self-hashed output/trace corruptions.

The report is
`experiments/results/universal_attack_2026_09_27/center_expression_arithmetic_control.json`.
It hashes the module, reused arithmetic/source-normalization backends,
control and this note. Optical evaluation and contractor entry points are
patched to raise throughout the control. The checks instantiate no optical
graph and no optical record.
