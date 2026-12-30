> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_EXPRESSION_ARITHMETIC_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of generic center-expression arithmetic

Date: 2026-09-27. Audited source:
`risley_lattice/center_expression_arithmetic_2026_09_27.py`, including the
integer interval primitives reused from `validated_arithmetic.py`.

The interval arithmetic and actual-DAG replay are sound on the inspected
scope. The independent control passes 102 checks on generic expressions.
No optical DAG, record, state, forward value, clipped optical extension or
optical contractor is evaluated. The source checks and arithmetic proof do
not establish that an arbitrary DAG implements the intended optical map.

## Primitive proof

All accepted interval endpoints have denominator 2^bits. Rational inputs
are rounded downward/upward with exact integer floor/ceiling; finite binary
floating inputs denote their stored exact rationals. Addition and negation
are exact on the shared dyadic grid. Multiplication takes the four endpoint
products and rounds their minimum/maximum outward. The square primitive
uses lower zero when the input crosses zero, and otherwise the smaller
endpoint square; its upper is the larger endpoint square. Thus `x*x` may
soundly share the tighter square primitive when it uses the same DAG node.

For reciprocal, zero must be excluded from the whole denominator interval.
On either sign component the reciprocal is decreasing, so its interval is
`[1/upper,1/lower]`, rounded outward. The same formula is valid for strictly
negative intervals. A positive exact floor can still round down to zero at
coarse precision: the engine then returns unresolved. Sufficient precision
recovers a positive lower endpoint; no exact floor is silently treated as
its possibly unsafe floating approximation.

For square root, an interval with negative lower endpoint is refused. At
nonnegative endpoints, integer square roots give the floor and ceiling of
the scaled real roots. Zero is accepted exactly. The independent control
checks root endpoints through rational inequalities of their squares and
checks all other node ranges with separate exact Fraction arithmetic; it
does not reuse the implementation's dyadic or integer-square-root functions
as its reference calculation.

Minimum and maximum are monotone in both arguments. Their componentwise
endpoint formulas remain enclosing even when arguments share inputs or
algebraic subexpressions. `clip(v,l,u)` is explicitly the expression
`min(max(v,l),u)`. It is defined even if l>u; interpreting it as projection
onto a nonempty interval requires a separate source proof that l<=u.
Algebraic clipping endpoints introduce no floating branch test or assumed
ordering in the arithmetic engine.

## A necessary convergence qualification

Mathematical nonnegativity at a zero radical is not by itself enough to make
this natural interval evaluator eventually ready. For example,

```
sqrt(sqrt(2)-sqrt(2))
```

has exact value zero, but independently subtracting the two equal nonzero-width
root enclosures gives a negative lower radicand at every finite precision.
The engine correctly remains unresolved. Replacing that operand by
`max(0,sqrt(2)-sqrt(2))` gives structurally nonnegative interval operands and
ready enclosures that converge to zero. The control checks the stronger
double-root version at 32, 64 and 128 fractional bits, with exact upper
widths `2^(-bits/4)`.

Therefore a convergence-to-ready claim needs every potentially zero-root
operand to have structurally nonnegative interval evaluation, such as an
explicit maximum with zero or a square primitive, or needs some other
independently proved nonnegative enclosure mechanism. Strictly positive
root operands eventually have positive lower bounds without this extra
condition. This is a limitation of general DAG readiness, not a failure
of enclosure soundness. The author agreed and made the qualification
explicit in the arithmetic proof. The fresh profile accuracy note also
states it. The actual optical compiler's agreement and root structure are
separate source-review obligations.

## Actual scope, immutability, and caps

Frozen DAG normalization requires valid earlier-node references, declared
inputs in their actual order, immutable collections, distinct output names,
supported operations and correct arities. A builder expression cannot be
imported into another builder, and symbolic truth testing is refused.
The actual input map must supply exactly the declared input names with
ordered intervals. The certificate distinguishes exact-point inputs from
nondegenerate input boxes and binds their full exact enclosures.

Verification reconstructs the actual DAG and input box and reruns all
accepted operations with the declared settings. It compares the complete
canonical result, including the input scope, output mapping, outputs,
optional trace, counters, failure status and precision. Self-consistently
re-hashing a foreign or mutated result does not bypass this replay. A
caller may additionally fix expected precision. Omitting the trace changes
the verified representation but does not skip fresh arithmetic evaluation.
JSON conversion preserving exact rational strings is supported.

Before freezing, the author identified and repaired one canonicalization
ambiguity. Coercing arbitrary mapping keys to strings could hide a forged
raw output: with an output named `"0"`, a bad interval under the string key
followed by the correct interval under integer key 0 could hash like the
correct output while a consumer's string-key lookup saw the bad interval.
The final source requires mapping keys to be strings already. Independent
regressions reject both the colliding-key payload and a lone integer output
key; ordinary exact JSON replay still passes. This fix concerns certificate
replay validation, not the interval arithmetic primitives.

An arithmetic-domain or resource failure supplies no output intervals,
midpoints, radii or trace. It cannot be reused as a partial successful
coefficient enclosure, and it carries no physical-existence verdict.
Node/work caps and rational bit caps are checked before accepting the next
value. The bit cap does not bound parsing memory or temporary integer
products; the source documents that limitation. A denominator crossing
zero or a negative interval root is unresolved, not physical impossibility.

## Evidence and remaining scope

Independent control:
`experiments/center_expression_arithmetic_independent_audit_2026_09_27.py`.
Source-hashed report:
`experiments/results/universal_attack_2026_09_27/center_expression_arithmetic_independent_audit.json`.

The checks cover every primitive on a mixed whole-box DAG and a rational
point, algebraic min/max bounds, exact zero, protected and unprotected
critical roots, positive and negative reciprocals, tiny floors, changed
actual input domains/output mappings, self-signed corrupt scope and outputs,
serialization, trace omission and transactional resource failures.

The engine is a verified enclosure evaluator for its actual generic DAG.
Optical source reconstruction, native-prior inclusion, equality with the
physical model on the stated agreement subset, coefficient-to-row mapping
and residual interpretation must still be verified by the compiler and
profile adapters. No new recovery, physical candidate or inverse-angle
guarantee follows from this audit.
