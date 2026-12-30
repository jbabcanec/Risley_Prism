> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_GENERIC_SAMPLING_2026_09_17.md)

# What generic finite sampling can establish

September 17, 2026. Literature theorem and its optical specialization; no
optical evaluations, inverse decisions or archive reads. This is an optional
sampling-design result, not a replacement contract for existing observations.

## The outside theorem

Sontag's Theorem 2 gives a universal distinguishing set for a jointly
real-analytic scalar response on an r-dimensional connected parameter manifold
and a connected experiment manifold: generic choices of 2r+1 experiments
distinguish every pair whose complete responses differ. The good choices have
full measure as well. Distinct parameters with identical complete responses
remain indistinguishable. See [the author's paper, Theorem 2 and Section 2](https://arxiv.org/pdf/math/0111135).

This is a deterministic property of the good sets, not a statistical error
certificate for any selected set of timestamps.

## Optical specialization: 37 times, with explicit hypotheses

Let X be a connected open family of native full18 systems. Let I be a
connected open time interval on which the exact ordered optical relation is
strictly transmitted, forward, and has nonzero intersection denominators for
every member of X. No coordinate is fixed or calibrated. Write its position
response as F(theta,t) in R^2.

The forward formulas consist of trigonometric functions, arithmetic and
positive square roots. The hypotheses make F jointly real analytic on X x I;
the absolute-value clipping or invalid-branch handling of numerical code is
not part of this mathematical map. Apply the scalar theorem separately to
the x and y responses. The intersection of their two generic full-measure
good sets remains generic and of full measure. For every time tuple in that
intersection,

    F(theta,t_j) = F(theta',t_j) for j=1,...,37
       if and only if
    F(theta,t) = F(theta',t) for every t in I.

These are 37 distinct times, with 37 = 2*18+1. The result accounts simultaneously for all pairs in X;
it is not a pair-specific choice of measurement times. Two measured axes do
not automatically halve this sufficient count. Speed collisions and zero
wedges do not break analyticity when the optical branch stays strict.

The family hypothesis has nonempty full-dimensional examples inside the
original prior: an open small-angle neighborhood of the strict family in
[the finite-data note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_FINITE_DATA_2026_09_17.md) satisfies the existing
all-time small-angle bounds. No claim is made that the entire original prior,
including critical boundaries and systems physical only at isolated sample
times, is one such family. Cross-family separation requires its own argument.

## What this does and does not settle

For those families and good arbitrary timestamps, finite sampling adds no
new *exact* equivalences beyond equality of whole traces. Global identification
of physical parameters therefore still requires determining the whole-trace
equivalence classes, including the stationary-prefix ambiguity already proved.

The theorem gives no certified good timestamp list, native-coordinate accuracy,
deterministic noise threshold or useful inverse algorithm. Uniform grids form
a highly constrained subset of the possible tuples and are not certified by
genericity. The six-state construction in the finite-data note is a concrete
reason to check the actual grid. Finite binary64 timestamp sets are likewise
not certified by a full-measure existence statement.

Thus this result sharpens the distinction between structural ambiguity and
sampling-induced ambiguity. It does not close T5 or T7, authorize new sampling
experiments, or change T4's original-observation obligations.
