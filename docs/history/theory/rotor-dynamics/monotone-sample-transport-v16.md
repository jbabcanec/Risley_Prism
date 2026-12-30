> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md)

# Tail-free finite-sample monotone response constraints

September 27, 2026. This new v16 note does not alter frozen v1-v15.
There is no optical point, record, observation, feature array, derivative,
expression or forward evaluation here. Every numerical control is an
explicitly unrelated rational interpolation problem.

The main statement is a necessary constraint on the original finite record,
with no Fourier truncation or unproved remainder. It uses the already proved
seven-degree physical derivative bounds. Its constructive converse concerns
an enlarged class of monotone Lipschitz functions, not optical realizability.

## 1. Prior work and the new composition

The September 18 [T5 rotor-ordering verdict](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md)
already contains the exact cosine/sine pair factorization, rotor-box ordering
test, synchronized mixed-sign blind families, and gain-times-increment plan.
The v11 [finite-lag response cones](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md)
prove exact mixed-sign supports with one shared positive response factor.
Their RMS discussion correctly charges a single pair by sqrt(2N) eta.
These are substantive predecessors, not new results of this note.

The September 22 [targeted finite scan readout](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md)
already develops joint functional noise accounting and shifted-Parseval
ellipsoids. The v15 alias quotient retains cancellation of merged classes,
but still requires a bound on the omitted finite-record tail. The present
route uses the original real response directly and has no omitted labels.

The new composition is: exact finite interpolation of the slope relaxation,
its sharp shared-RMS flow dual, and a whole-cell aggregate-cost interface.
It clarifies an obstruction as well: with exact sample locations and
pointwise intervals, all pair inequalities are already complete for this
relaxed function class. There is no new noiseless information merely from
summing those complete pair tests. Shared RMS noise can make the joint test
strictly stronger than testing independently inflated pairs.

The construction is an asymmetric min-of-support-cones extension, analogous
to the classical McShane extension. McShane's primary bibliographic record
is E. J. McShane, *Extension of range of functions*, Bull. Amer. Math. Soc.
40 (1934), 837-842, DOI [10.1090/S0002-9904-1934-05978-0](https://doi.org/10.1090/S0002-9904-1934-05978-0).
The Crossref record was inspected, but the publisher and Euclid full-text
endpoints were blocked. No theorem hypothesis is attributed to that unread
text. All asymmetric, interpolation and dual claims used below are proved
here, from subadditivity and elementary finite-dimensional convexity.

## 2. Original-model specialization keeps all eighteen unknowns

For one output axis let F(s;h) be the original screen coordinate, with three
effective face sines s. The established seven-degree theorem gives, on the
entire effective-sine cube and all retained native glass, beam, source and
geometry ranges,

    m=3/400 <= F_sj/d <= U_j,       U=(49,44,56).           (1)

The same hardware h and positive distance d occur at every sample. Put

    A_j=sin(ax_j),  b_j=d A_j,
    x_kj=b_j u_kj,
    u_kj=cos(phi_j+2 pi N_j k/20)  or sin(...),
    f_h,d(x)=F(x/d;h).                                    (2)

Thus grad f lies in K=[m,U] on the relevant convex box. The source remains
unknown; allowing an arbitrary additive constant is a conservative
relaxation of its native interval, not an assertion that it can take every
constant value. Unknown d and A remain coupled through b=d A. No prism
permutation, distinct speed, nonzero wedge or known frequency is assumed.

For any retained candidate system, define the support function

    c(z)=support_K(z)
        =sum_j [U_j max(z_j,0)+m min(z_j,0)].               (3)

The segment between two x samples stays in the seven-degree box, so

    F_i-F_j <= c(x_i-x_j).                                (4)

There is no tail or local Taylor remainder in (4). The constant bounds are
from [SEVEN_DEGREE_RESPONSE_ENVELOPES](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md).
The stronger v11 common-factor convex gradient enclosure can replace K;
the arguments below require only a nonempty compact convex gradient set.
The implemented feature-cloud constructor uses the simpler box (3).

This full mixed-pair statement must not be applied to the entire fifteen-
degree common-margin class: that class need not contain arbitrary connecting
segments. Its separately proved ordered-row comparisons have narrower
hypotheses. No fifteen-degree extension is claimed here.

## 3. Exact interpolation for a fixed finite cloud

Let x_1,...,x_n be fixed points and let [l_i,h_i] be finite closed intervals.
There is a globally Lipschitz function f with almost-everywhere gradient in
K and f(x_i) in [l_i,h_i] if and only if

    l_i <= h_j+c(x_i-x_j)  for every i,j.                  (5)

Necessity follows from (4). For sufficiency set

    f(x)=min_j [h_j+c(x-x_j)].                            (6)

At x_i its own cone bounds f(x_i)<=h_i, while every cone is >=l_i by (5).
Subadditivity of c implies f(x)-f(y)<=c(x-y). Applying this to both orders
and then to coordinate increments gives

    m t <= f(x+t e_j)-f(x) <= U_j t  for t>=0.             (7)

Consequently f is Lipschitz, is coordinatewise increasing when m>0, and
wherever differentiable its gradient lies in K. This proves the claimed
regularity without assuming a convex f. The support function c may be
negative on some directions; it is not an ordinary nonnegative metric.
Its directed triangle inequality, rather than a metric theorem, is what
the proof uses. Coincident points have c=0 in both directions and must
share a common allowed value. Zero-width intervals and boundary equality
are retained.

The constructed f need not be analytic or physically realizable. Even a
strictly smooth optical inverse can leave this larger class ambiguous.

## 4. Arbitrary outward edge tables and finite feasibility

For a whole candidate cell, a caller may instead prove C_ij is an upper
bound for the original difference F_i-F_j. Missing edges are allowed.
Different C_ij may attain their extrema at different candidate systems;
this loses strength but not validity. Define

    P={z: z_i-z_j<=C_ij for every supplied edge}.           (8)

A negative directed cycle makes P empty. Otherwise let D_ij be the
shortest directed path cost, with D_ii=0 and infinity for no path. Then
P intersects the sample intervals if and only if

    l_i <= h_j+D_ij  for every finite D_ij.                (9)

Indeed z_i=min_j(h_j+D_ij) lies in all intervals precisely when (9) holds;
the path triangle inequality gives z_i-z_j<=C_ij. Conversely every feasible
z obeys every path inequality. A raw-pair-only test is not complete for a
general outward or incomplete table until this closure is taken.

For exact support costs on a complete fixed cloud, subadditivity already
gives D_ij=C_ij, recovering (5). For outward tables, a feasible potential
is only a finite difference-constraint witness; it is not automatically
an extension with the original K at any unknown physical feature cloud.

The exact implementation uses Floyd-Warshall with a declared relaxation
budget. Exhausting the budget returns unresolved and no feasibility or
exclusion verdict. A mathematical negative-cycle or strict interval
separation is an infeasibility proof of (8) with the supplied intervals.
Its optical interpretation still requires the actual edge-bound premise.

## 5. Shared deterministic RMS noise and flow certificates

Consider distinct selected rows from one axis of an original N-row record.
Write measured values y=z+e, with sum over all original rows e_k^2<=N eta^2.
For nonnegative edge weights alpha_ij define their divergence

    lambda_i=sum_j alpha_ij-sum_j alpha_ji,
    B=sum_ij alpha_ij C_ij.                               (10)

Then sum lambda_i=0 and every z in P satisfies lambda.z<=B. Cauchy-Schwarz
therefore gives the necessary inequality

    lambda.y-B <= sqrt(N) eta ||lambda||_2.                (11)

There is ONE shared noise charge after taking the divergence. Intermediate
row errors cancel exactly. Multiplying every edge weight by a positive
constant does not change the strict gate. For rational inputs the test is
exact: exclude only when g=lambda.y-B is positive and

    g^2 > N eta^2 sum_i lambda_i^2.                       (12)

Equality survives. If only n<N rows are used, N remains the original count.
For N=200 an isolated pair has the old 20 eta bound. For per-coordinate
sup error eta_i, replace the right side of (11) by sum_i |lambda_i| eta_i.
For independent per-axis RMS assumptions, combining X and Y uses the sum
of their two dual norm charges; treating them as a single N-row budget
would be incorrect.

The family (11) over ALL nonnegative flows is also sufficient for RMS
compatibility with a nonempty P. To see this, take the Euclidean projection
z* of y onto the closed convex polyhedron P. Its normal y-z* is a
nonnegative combination of active row normals e_i-e_j. This follows from
separating a vector outside their finitely generated cone: a separating
direction would be a feasible local descent direction for the projection.
Choose the resulting alpha and lambda=y-z*. Active equalities give
B=lambda.z*, hence g=||lambda||_2^2. If dist(y,P)>sqrt(N) eta, (11) fails.
Conversely (11) was already necessary. Strict failures can be witnessed
with rational nonnegative flows for rational data by approximation within
the same finite support. This is an existence/completeness proof for the
relaxation, not an implemented exact Euclidean projection algorithm.

For fixed lambda, minimizing (10) over flows of that divergence is the
finite transport dual of maximizing lambda.z over P. No optimizer status
is needed to certify an individual upper bound. Negative edge costs cause
no problem when P is nonempty: summing feasible differences shows that
every cycle has nonnegative total cost.

## 6. Aggregate cost preserves shared rotor dependence

A source-aware caller can prove directly, for every candidate in a cell,

    sum_ij alpha_ij c(x_i(theta)-x_j(theta)) <= B_cell.     (13)

Use B_cell in (11)-(12), instead of summing independently maximized edge
costs. Since the same unknown b=d A and rotors occur in every summand, this
can be sharper. The generic `aggregate_flow_noise_certificate` checks
divergence, gap and noise exactly but explicitly sets
`total_bound_provenance=False`. A caller must bind (13) to the actual sample
rows, one axis, the exact k/20 clock, candidate domain and physical derivative
theorem. The theorem does not require, or license, numerical optical
evaluation. Formal observation symbols may be retained until a future run.

For arbitrary rotor boxes all phases/wedges may remain possible and the
cost bound may be too large to exclude anything. A successful flow is a
necessary candidate-cell test; neither frequency separation nor eventual
global confinement follows from this construction.

## 7. Strict gain and a sharp limitation, in free exact examples

Take K=[1,2]^3, synchronized features x=c(3,-1,0), and 200 unrelated generic
rows: 100 at c=1, then 100 at c=2. Mixed signs prevent a same-sign ordering
test. Nevertheless every allowed function has the between-group increment
in [1,5]. Assign generic measurements 7 in the first group and 6 in the
second, and per-axis RMS allowance eta=1/2. These are not optical values or
samples of any rotor trajectory.

Every independently inflated pair survives: its largest constraint defect
is 2, whereas sqrt(2*200) eta=10. Match each first-group row to its second-
group row with weight 1/100. Then B=-1, lambda.y=1, ||lambda||_2^2=1/50,
so the gap is 2 and the joint noise bound is 1. The exact gate excludes.
The affine relaxed function f(x)=5+(1,2,1).x gives values 6 and 7; its error
RMS is exactly 1. The dual lower bound is also 1, proving the exact relaxed
distance without a numerical optimizer. At eta=1 equality correctly survives.

This improvement is joint noise accounting, not a new physical monotonicity
theorem. With noiseless data or independent pointwise intervals, (5) shows
that no test using ONLY the same complete slope-box inequalities can beat
all exact pairs. Stronger physical exclusions then require additional
structure: common-factor gradient correlation, source/glass identities,
curvature, or sharper source-bound candidate supports. The old synchronized
compensation and zero-wedge branches are not removed by declaration.

## 8. Implemented interface and evidence

New module: `risley_lattice/monotone_sample_transport_v16_2026_09_27.py`.
It imports only exact scalar/hash helpers from the frozen generic v14 module.
Its functions are `slope_box_costs`, `cone_extension_value`,
`directed_interval_feasibility`, `flow_noise_certificate`, and
`aggregate_flow_noise_certificate`, with fresh caller-context replay.
Floats and Booleans masquerading as rational numbers/indices are refused.
Cost signs, missing edges, repeated flow edges, singleton rows, strict
boundaries and cap failures are explicit. Resource limits cap accepted
relaxations/flow count, not parsing or verification wall-clock time.

The control and report share the `monotone_sample_transport_v16` namespace.
They include independent exact finite-polytope feasibility comparisons,
coordinate-increment checks of the constructed extension, sparse path
closure, signed costs, the free 200-row mixed-sign example, noise-boundary
survival and corruption rejection. No complete optical feature cloud,
observation, contractor, forward model or inverse solver is executed.
