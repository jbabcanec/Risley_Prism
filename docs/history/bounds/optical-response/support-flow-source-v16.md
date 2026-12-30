> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SUPPORT_FLOW_SOURCE_V16_2026_09_27.md)

# Direct finite-record support flows with original source binding

This source bridge removes the Fourier-tail premise from one necessary
full18 test on the established seven-degree domain. It retains all18 unknown
coordinates and the same physical prism order. No optical value, rotor
point, observation, derivative or contractor is numerically evaluated.
The actual source is compiled symbolically; only unrelated generic functions
are evaluated in the controls.

## Prior work and exact consequence

The September18 T5_ROTOR_ORDERING_VERDICT already gives the sample-pair
ordering test, exact trigonometric difference factorization, its synchronized
mixed-sign blind families and the plan for a quantitative gain-times-increment
test. We do not claim those ideas again. The frozen seven-degree response
proofs now provide the uniform positive gain envelope that was an unproved
assumption in that older test. MONOTONE_SAMPLE_TRANSPORT_V16 supplies the
finite interpolation and shared-noise dual theorem. The v15 exact-collection
fallback pattern is reused here.

For each fixed physical candidate, each axis is one function H of the three
effective face sines, with every other hardware/source coordinate fixed.
Throughout the seven-degree source box,

    3/400 <= (partial_j H)/d <= U_j,  U=(49,44,56).

Define x_kj=d*A_j*u_kj, with A_j=sin(ax_j) signed and u the actual axis's
cosine or sine rotor. For f(x)=H(x/d), the derivative box is K=[3/400,U].
The rescaled effective-state cube is convex at that candidate's fixed d.
Consequently

    F_i-F_j <= support_K(x_i-x_j)
              =sum_l max((3/400)*(x_il-x_jl), U_l*(x_il-x_jl)).

Every nonnegative directed flow alpha gives lambda=div(alpha) and

    lambda.F <= sum_(i,j) alpha_ij support_K(x_i-x_j).

For a whole parameter cell, let C be a certified upper bound on the RIGHT
SIDE AS ONE SHARED EXPRESSION. If the original axis record has N samples
and deterministic RMS error eta, a necessary condition is

    lambda.y-C <= sqrt(N)*eta*||lambda||2.

A positive gap whose square exceeds N*eta²*||lambda||2 excludes the cell.
The noise is charged once after forming the divergence. Shared observations
cannot receive independently chosen errors on every edge. Selected sample
subsets still use the original N. Comparisons across different axes are
not mixed into one function or one per-axis RMS budget.

This is a finite-record necessary condition, with no omitted Fourier modes,
frequency separation, nonzero-wedge division or supplied hardware values.
Distance and signed wedges remain coupled as d*A. Gradient bounds already
include the source-dependent optical terms; a zero-sum contrast does not
erase that physical source dependence. The glass/beam/geometry/source inputs
remain in the original domain, although the universal gain theorem means
they need not appear in the feature-only arithmetic program.

## Source/compiler contract

The wrapper reconstructs the canonical original optical source using the
frozen v13 compiler and checks its exact physical priors and clock. It then
builds a smaller feature program from the same h,p,A,d inputs:

    C0=(1-p²)/(1+p²), S0=2p/(1+p²),
    cstep=(1-h²)/(1+h²), sstep=2h/(1+h²),
    (Cnext,Snext)=(cstep*C-sstep*S,sstep*C+cstep*S).

Here h=tan(pi*dt*N_j) and p=tan(phase_j/2). Free rational identities prove
that the rotor remains unit, so clamping recurrence components to[-1,1]
changes no exact real value and can reduce interval overestimation. These
clamps do not replace a physical transmission guard: the feature program
contains no ray evaluation. The seven-degree derivative theorem supplies
the optical implication, and its source-domain restriction remains explicit.

The generic cost compiler retains the entire feature-source prefix. It
computes each difference in original grouping and, when bounded exact
collection succeeds, in a collected form. These expressions are identical;
the minimum of their two support expressions is therefore also identical
at each exact input. Outward interval evaluation can retain the stronger
upper bound. Collection failure leaves the grouped expression intact.
This is a source-preserving algebraic simplification, not a fitted surrogate.

Final numerical certification would freshly replay source, row/axis mapping,
flow weights, complete original18-dimensional box, sine/tangent chart and
actual target mapping. The feature cost is enclosed over that whole box and
then passed to the exact shared-RMS gate. That numerical optical/rotor path
has not been executed. Original additional source restrictions remain bound
as obligations; dropping them from this necessary outer test does not prove
existence. Native angular membership remains separate. Regions outside the
seven-degree source intersection remain unresolved. The fifteen-degree
ordered-row theorem does not justify these mixed-pair bounds on a nonconvex
domain, so the compiler does not silently extend to15degrees.

## Evidence and limits

Generic shared-polynomial features h²+q+i have exact pair increments despite
wide independent h,q intervals. Collection certifies the complete aggregate
cost, including negative directed costs. Controls preserve RMS equality,
duplicate features, unknown source offsets, malformed-row refusal, resource
fallback and full replay. Actual three-row and200-row source compilation runs
with every numerical optical/rotor entrypoint patched forbidden and with no
target values supplied. The200-row program retains199 selected flow edges.

The present improvement is a source-bound route to a tail-free, jointly
noise-aware necessary condition. The gain box is conservative. No useful
optical exclusion width, frequency localization, measured speedup or blind
full18 reconstruction is asserted. A zero result from this relaxation is
not a physical compatible reconstruction.
