> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COEFFICIENT_POLICY_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the finite coefficient policy

September 27, 2026. Verdict: the diameter, finite-cover and exact fixture
claims are sound, with the corrected physical-image restriction described
below. This is a proof audit and a small exact algebraic control. It neither
implements a policy wrapper nor evaluates optical data, states or graphs.

The audited sources are `COEFFICIENT_PARTITION_PROFILE_ADDENDUM_2026_09_27.md`
and `AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md`. The report binds their
current bytes, the accepted affine backend, its dual verifier and proof,
the retained primary-source manifest, this note and the control script.
The external papers are bound as source evidence; this audit independently
checks the mathematical specialization, not a fresh literature search.

## Quantifiers and constants

For the unchanged compact hardware box Z and one whole coefficient choice C,
write f(C,z) for the maximum allowance-adjusted absolute residual. Let
V(C)=min_z f(C,z), L=min_C V(C), W=max_C V(C), and
R=min_z max_C f(C,z). One z remains shared by every row and sample.

The row-weighted coefficient distance d satisfies
`|f(C,z)-f(C',z)| <= d(C,C')` uniformly over Z: apply the triangle inequality,
`|z_j| <= M_j`, and the 1-Lipschitz absolute-value, positive-part and maximum
operations. A minimizing competitor in either direction proves the same
inequality for V without assuming a unique optimizer, rank or positive gain.
The fixed targets and deterministic allowances cause no additional term.

The diameter bound D therefore gives `R-L <= D` by retaining the z from a
minimizing pair for L. A coefficient midpoint C0 is within D/2 of the whole
box, so its minimizing z gives `R <= V(C0)+D/2 <= W+D/2`. Both inequalities
are sharp in elementary families: Z={0}, beta in [0,1] attains R-L=D;
`f(beta,z)=|beta+z|`, beta,z in [-1,1], has L=W=0, R=1 and D=2.
The latter example also shows why the shared uncertain coefficients in the
two signs of one residual cannot be replaced by an assumption of independent
constraint uncertainty to conclude R=W.

For a complete contained finite cover by nonempty boxes B_s, union/minimum
algebra gives `min_s L(B_s)=L(B)` exactly. Choosing a robust minimizer per
child gives `W(B) <= max_s R(B_s) <= W(B)+max_s D(B_s)/2`. For C in a child,
the same chosen vector has regret at most D(B_s). No continuous optimizer
selection is needed, and any containing child may serve a shared boundary.
The rational tensor construction is valid for rational parent endpoints;
division into n equal parts gives child diameter D/n and at most n^p boxes.
This can be a very large finite count, not a useful runtime claim.

## Exact fixture and incomplete solves

The control checks all sixteen boxes obtained by bisecting each c_j in [1,2]
for the abstract five-row family `(z_1,z_2,z_3,z_4,sum c_j*z_j-5)` on
Z=[-2,2]^4. The fixed-c value is `5/(1+sum c_j)`, since residual at most rho
implies `5 <= (1+sum c_j)*rho` and equal coordinates attain equality.
Thus L=5/9 and W=1. The all-one and all-two coefficient choices require
`S >= 5-rho` and `2*S <= 5+rho`, forcing R>=5/3; z_j=5/6 attains it.

For every child, let l be the sum of its lower endpoints; the upper sum is
l+2. The vector with every coordinate `5/(l+1)` is in Z, its fifth residual
ranges from minus to plus that value, and its identity residuals equal it.
The lower-corner coefficient choice attains the same fixed profile, proving
child R=W exactly. The upper corner attains child L. The sixteen-child
maximum upper is 1 and minimum lower is 5/9. These are exact witness
identities, not sixteen new LP executions or a numerical optical example.

The only new LP call deliberately takes zero pivots on the fixed-c family
c_j=1. Its true value is 1, but the replayed resource-limited certificate
has lower 0 and upper 5 despite D=0. Thus neither a small coefficient box nor
the diameter theorem bounds the gap of an unfinished inner solve. Exact
completion or a separate certified suboptimality bound is required.
With uniform certified errors delta_L and delta_U, the claimed estimates
`max u_s-max l_s <= D_max+delta_L+delta_U` and
`max u_s-W <= D_max/2+delta_U` follow by using the child attaining max u_s.
Unprocessed children must retain a valid parent witness/bound; coverage
cannot be dropped. Taking the better valid upper on a child is safe.

## Physical-image restriction corrected during review

The first draft said that all bounds in equation (6) remained conservative
after restricting the independent box B to an attainable coefficient image
S. This is correct for the pointwise minimum lower and maximum upper, but
false for `max_s l_s <= max_(C in S) V(C)`.

For Z={0}, target zero and beta in [0,1], take children [0,1/2] and [1/2,1].
Their exact lower bounds are 0 and 1/2. On S={0}, the worst profile is zero,
so the maximum leaf lower is invalid. A leaf lower can enter this worst-case
lower bound only when its intersection with S is proved nonempty (or another
suitable physical witness is supplied). The corrected addendum explicitly
records this limitation and counterexample. The independent control retains
the counterexample to prevent reintroducing the mistaken quantifier.

No coefficient cover restores correlations discarded when replacing the
physical coefficient image by a Cartesian outer box. The exact optimistic
lower therefore stays unchanged. Likewise a finite policy upper does not
supply the old API's single hardware vector for the entire parent, prove
physical membership, or enclose an unvalidated extension at an unphysical
center. These qualifications are necessary and correctly retained.

Reproduce with
`python experiments/coefficient_policy_independent_audit_2026_09_27.py`.
The source-bound report is
`experiments/results/universal_attack_2026_09_27/coefficient_policy_independent_audit.json`.
