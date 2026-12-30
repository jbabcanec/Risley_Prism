> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SELECTED_GEOMETRY_EDGES_INDEPENDENT_AUDIT_V25_2026_09_27.md)

# Independent audit of the selected geometry-edge source gate

September 27, 2026. New v25 audit. No frozen source is edited and no
optical/rotor numerical operation or observation is instantiated.

The source and proof were reviewed before inspecting author controls.
No correctness defect was found. The carrier proves a conditional lower
bound for a selected, fixed, oriented pair after six whole-cell guards;
it neither finds the pair nor proves those guards on optical inputs.

For generic rows with the required two-source block structure and positive
axis weights, the Gram matrix is positive semidefinite. Source elimination
and Cauchy--Binet give a nonnegative squared-minor expansion. A cross-axis
edge pair cancels both source masses exactly in det(G), giving
lambda_x^2 lambda_y^2 Omega^2. A same-axis pair leaves S_other/S_selected,
so its lower certificate uses the opposite mass lower bound divided by
the selected mass upper bound. There is no interchangeable mass ratio.
Column scales belong to the actual rows and to the resulting norm.

For positive eigenvalues, the product of the three largest is at most
(tr(G)/3)^3. Thus det(G)>=delta>0 and tr(G)<=T imply
G>=(27 delta/T^3)I. Nonnegative equality at any of the six guards is
permitted because the caller's mass/minor constants are strictly positive.
Failure of a guard supplies no rank or exclusion result. No nonzero gain
division is introduced into the compiled expression.

The independent controls build different dense rational matrices with
unequal weights and column scales. Matrix determinants, source masses,
edge vectors and all principal-minor PSD checks are reconstructed without
the author's rank helpers. Both cross-axis and same-axis branches are
tested. Reversing one edge requires reversing the proposed orientation;
reversing the orientation alone cannot pass. Source-mass lower/upper,
minor and trace proposals are independently challenged.

A distinct whole-cell family uses one shared atom sqrt(1+q^2) in three
x-axis rows and one y-axis row. Its selected minor is (1+q^2)^2; the
same-axis conditional gate succeeds on a whole rational q interval.
Multiplying one geometry direction by q creates hidden rank loss at q=0,
and the whole-cell gate correctly refuses a positive floor. These are
unrelated algebraic matrices, not optical coefficient values.

All original DAG operations, including unused square-root and reciprocal
domains, remain in the value evaluation. Collection is a transactional
alternative for the same six scalar guards. Capped collection retains
the complete grouped fallback, while a value-domain or operation limit
does not produce a partial rank proof. Exact fresh reconstruction and
typed fingerprints reject altered rows, sample count, proposals, bounds,
and Boolean/integer metadata substitutions.

The source-only control uses a separate four-sample graph and five sparse
rows in a nonchronological caller order. Actual graph evaluation, witness
construction, observation construction, polynomial evaluation and every
reachable optical expression evaluator are patched to fail. Compilation
retains the complete source prefix, all fourteen nonlinear inputs and four
affine coordinates, the original exact clock and caller row associations.
Mutation of an original source restriction rejects stale replay. The
data-dependent extension still declares its agreement premises unproved.
No numerical optical wrapper is implemented in the audited module.

The fixed oriented-pair carrier is not the phase-uniform sum of four
squared axis-pair minors from the separate return-coverage theorem. An
axis or orientation that changes across a region cannot be treated as a
fixed caller proposal. This is a limitation of the carrier's scope, not
an unsoundness in the verified fixed-pair theorem. No actual optical rank
floor, observation exclusion, physical existence or full18 recovery is
proved by this audit.
