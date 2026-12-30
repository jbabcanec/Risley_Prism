> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SMOOTH_DAG_TAYLOR_2026_09_27.md)

# Exact selected smooth jets and correlated Taylor bounds

This component evaluates only abstract expressions in its controls. No optical
record, state, forward value, optical DAG, center or contractor is evaluated.
It supplies a generic verified arithmetic primitive, not an inverse theorem.
The seven-degree original-branch margins motivate future use on the actual
source, but are not silently assumed by this evaluator.

## Existing results and the new interface

Second-order interval differentiation is already implemented in `ivx2.py`,
and deterministic local certificates already use it in `certify_det2.py`.
The September 17 Taylor and regular coupled exclusion notes likewise precede
this work. We do not claim a new Taylor theorem or a first interval AD method.
The exact first-order `ArithmeticDual` in `affine_validated_arithmetic.py`
and the degree-two `_FormalSeries` algebra in `validated_arithmetic.py` are
reused over the existing integer `Dyadic` arithmetic. The floating interval
model and its floating arithmetic assumptions are not used by the new pass.

The new part is a replayable, selected-output derivative and Taylor interface
for the frozen immutable `ExpressionDAG`, including full source-domain
validation, interval direction seeds, and connection to the collected
cofactor program. Polynomial collection of C happens before differentiation,
so the cofactor compiler's shared-symbol cancellations are retained.

`evaluate_smooth_dag(dag, inputs, output_names=..., coordinates=...,
directions=...)` returns whole-box gradients and directional jets.
`enclose_taylor(dag, inputs, output_names=..., center=...,
coordinates=..., corner_cuts=True)` returns intersected natural, centered
second-order and opposite-corner first-order bounds. Their matching verifier
functions rebuild the actual supplied source, inputs and requested selections.
The caller can additionally bind the expected precision with `bits`.

Defaults are 128 bits, 250000 source nodes, 1000000 source value operations,
16384 rational bits, and 2000000 accepted derivative entries. Every refusal
returns `status='unresolved'` with no usable output jet or Taylor enclosure.
Invalid caller declarations can instead raise an input error. A verified
unresolved certificate remains an unresolved result.

## Quantified derivative statement and domains

Let Q be the exact rational input box. A ready derivative certificate first
proves every operation in the *entire* supplied DAG is value-defined on Q.
This includes unused or symbolically canceled reciprocal and radical nodes.
Only ancestors of the requested outputs receive derivatives. Thus unused
absolute-value seams in the cofactor error E do not invalidate smooth C and v
jets, but a canceled reciprocal crossing zero still refuses the whole pass.

For each requested output f, a ready certificate contains, for all q in Q,
its value and each requested partial derivative. For each declared direction
box D it also contains Df(q)d, half of D²f(q)[d,d], and D²f(q)[d,d], for all
q in Q and every fixed d in D. Directions are a family of fixed vectors, not
a differentiable vector field d(q). Missing direction coordinates are zero.
Gradient selection may be partial; the Taylor interface separately requires
every nonsingleton input among its coordinates. All omitted singleton data
remain bound to the source and box.

Every active radical must have a strictly positive *computed* root lower
bound. A root at zero may pass value arithmetic but conservatively refuses
active derivatives, even if a special algebraic argument could prove the
particular expression smooth. Active min/max nodes are differentiated only
when both operands are the same node, or their whole-box enclosures are
strictly separated. Equal or touching values alone do not prove a smooth
branch. Metadata claiming a positive optical margin is never trusted.
These checks prove selected outputs are C² on a neighborhood of the box in
the relevant input variables. Unused source nodes need only be value-defined
on the box.

## Exact propagation

The frozen full-source evaluator supplies certified node value intervals.
Gradient propagation uses `ArithmeticDual`, with each propagated value
replaced by this independently enclosed node value. This is sound because
both intervals contain the same actual value and can improve square nodes.

For one direction write the formal series as a+b*t+c*t². Then b is the
directional derivative and c is half its second derivative. Addition,
negation and multiplication reuse exact finite-series arithmetic. Repeated
squares use a square interval, rather than two independent copies:

* square: (a², 2ab, 2ac+b²);
* sqrt: r=sqrt(a), b/(2r), [c-(b/(2r))²]/(2r);
* reciprocal: r=1/a, -b*r², b²*r³-c*r².

These are polynomial coefficient identities; interval inclusion follows by
induction. The repeated square retains convexity or concavity information
when direction intervals straddle zero. It is valid also for a strictly
negative reciprocal operand. Outward dyadic arithmetic and checked rational
endpoints provide exact enclosure, without a statistical premise.

## Center and corner bounds

Let c be the declared exact center in Q and Delta=Q-c. Evaluate the full-box
directional jet with direction box Delta, and evaluate f and its gradient at
c. For each x in Q, with d=x-c, the integral Taylor formula is

    f(x)=f(c)+Df(c)d+integral_0^1 (1-t) D²f(c+t*d)[d,d] dt.

The returned half-second interval encloses the final integral: the weights
2(1-t) are nonnegative and integrate to one. Consequently

    [f(c)] + sum_j [partial_j f(c)] * Delta_j + [half-second(Q,Delta)]

is a whole-box enclosure. The half-second interval already includes both
the factor one half and all displacement radii. Multiplying by another half
or by another radius squared would be incorrect. This construction avoids
materializing a full input-dimension-squared Hessian.

For a lower corner ell, a whole-box gradient interval [glo,ghi] gives
f(ell)+sum glo_j*(x_j-ell_j) as an affine lower cut, and ghi as an upper
cut. At the upper corner the gradient endpoints reverse. Outward corner
values give valid affine cuts; minimizing or maximizing them over Q yields
additional ranges. The final interval is the intersection of these and the
natural and centered Taylor ranges. Any empty computed intersection is an
unresolved internal inconsistency, never an exclusion proof.

These are the established mean-value corner cuts discussed in the primary
X-Newton paper (Araya, Trombettoni and Neveu, CPAIOR 2012), already read and
retained at `tmp/pdfs/global_inversion_2026_09_27/xnewton_2012.txt`.
The primary source is https://www.lirmm.fr/~trombetton/publis/xnewton_cpaior_2012.pdf .
Its corner choice and LP discussion motivates two opposite corners, which
are a bounded choice, not a claim of optimal corner selection. This module
returns the cuts but does not solve an LP or implement X-Newton.

## Replay and limits

Replay recomputes the full source-value pass, ancestor selection, strict
branch decisions, jets, anchors, cuts and intersections against the actual
caller DAG/box/center/outputs/coordinates/directions. Structural equality
and a canonical digest reject forged bounds and numerically equal Boolean
or malformed-key substitutions. The derivative certificate is not a
standalone statement about an arbitrary foreign DAG.

`max_operations` bounds accepted operations in each full source value pass;
`max_jet_entries` bounds accepted retained derivative storage, costing K+3D
per active node for K gradient entries and D degree-two jets. It does not
count every temporary arithmetic operation. Bit checks apply to accepted
jet coefficients, doubled second derivatives and final cuts. These caps do
not promise limits on parser work, intermediate integer multiplication,
memory, total replay work or elapsed time. A Taylor call uses a whole-box
pass, a center pass and optionally two corner passes, each with these caps.

On a compact uniformly smooth source box the formulas give finite bounds,
but natural interval dependency may initially fail a domain check despite
true smoothness. Subdivision and higher precision can help; no fixed-budget
readiness or practical run-time guarantee is asserted here.

## Executed abstract evidence and remaining bridge

For f(x)=1/(2+x)+1/(2-x) on [-1/4,1/4], the independent identity
f=4/(4-x²) gives exact range [1,64/63]. Natural interval evaluation has
lower endpoint at most 8/9. The new centered bound has lower endpoint 1,
so it proves the strict inequality f>19/20 on the whole interval.
An expanded quadratic and independent symbolic mixed Hessians check signs,
directional cross terms and the factorial convention.

A five-row cofactor control uses a shared nonpolynomial atom sqrt(2+x) in
all four affine coordinates, with full native-shaped affine box
[50,200] x [2,15] x [-5,5] x [-5,5]. Exact cofactor collection cancels that
atom from C, leaving the reciprocal example minus 15/16. Its natural lower
bound is negative, while Taylor proves C>=1/16. With the fifth row radius
1/64 and the other radii zero, the rank-free surplus is at least 3/64.
This is an abstract correlation and range proof, with no optical data.

The parent source adapter must still rebuild the actual physical source and
bind observations, row support, allowances and native membership. A future
cofactor gate can use a lower bound for either orientation of C and upper
bounds for absolute v. Smoothness alone proves neither inverse uniqueness
nor global recovery, and selected support failure remains unresolved.
