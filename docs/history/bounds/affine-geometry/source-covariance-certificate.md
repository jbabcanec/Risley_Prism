> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_COVARIANCE_CERTIFICATE_2026_09_27.md)

# A collected scalar certificate for shared-source covariance

September 27, 2026. This new generic component leaves v1–v9 unchanged.
Its controls evaluate only abstract expression DAGs. No optical record,
state, coefficient, derivative box, Taylor enclosure or inverse candidate
is evaluated. Actual seven-degree covariance positivity remains open.

## What the certificate binds

`risley_lattice/source_covariance_certificate_2026_09_27.py` accepts an
actual expression DAG and an ordered list of samples. Each sample selects
three named design outputs `u`, one named source-slope output `S`, and three
named effective response outputs `r`. The intended application has
`r_j=kappa_j*u_j`, with the same source expression and input coordinates in
every moment. The generic kernel does not infer that derivative identity
from names. An original-source adapter must prove it separately.

The weights in the averaging operator are fixed positive rational numbers
summing to one; the default is the equal sample average. The compiler binds
the actual selected names, their order, the full source fingerprint, the
averaging weights, a requested rational `m>0`, an optional rational `L>=m`,
and a fixed nonsingular rational matrix `P`. It verifies `det(P)!=0` exactly.
No separated-rotor or Gram-floor premise is silently inserted.

The source DAG remains an unchanged prefix, with every original output.
All original root and reciprocal domains are therefore mandatory even when
their algebraic contribution later cancels. Source normalization expands
only sums, negations, products and squares, using the previously audited
cofactor polynomial engine. Inputs and nonpolynomial subexpressions are
exact node-identity atoms. It does not cancel a reciprocal, choose a root
sign, identify unrelated leaves or discard an original domain.

## Denominator clearing and the endpoint theorem

Write weighted sample averages as angle brackets and set

    mu=<S>, a=<S u>, b=<S r>, M=<S u r^T>.
    A_lambda=M-lambda*a*b^T/mu, 0<=lambda<=1.

In the intended source-elimination problem, lambda=1 is an interior source
fit and lambda=0 a saturated endpoint. Intermediate values cover generalized
derivatives at clipping transitions. This is the exact Schur/covariance
identity already derived in `SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md`;
the identity and general monotone-operator theorem are not new here.

The new program forms, separately for lambda=0 and1,

    B_lambda=mu*M-lambda*a*b^T,
    H_lambda=sym(B_lambda)-m*mu*I,
    C_lambda=P^T H_lambda P.

No new reciprocal of mu is introduced. The compiler expands and collects
each entire scalar moment, matrix entry and leading principal minor before
emitting the new expression DAG. It never encloses the moments independently
and then subtracts their interval products to decide positive definiteness.
Canonical polynomial metadata identifies the exact source-node monomials.

The whole-cell evaluator encloses every `S`, mu, and the three leading
principal minors of each symmetric `C_lambda`, using the frozen generic
smooth-DAG Taylor evaluator. It requires all their lower endpoints to be
strictly positive. Sylvester's criterion then proves `C_lambda>0`.
Nonsingularity of P implies `H_lambda>0`. Since mu>0,

    sym(A_lambda)>m I at lambda=0 and1.

Both `A_lambda` and its symmetric part are affine in lambda. Convexity of
the positive-semidefinite cone therefore gives `sym(A_lambda)>=m I` for
every lambda in[0,1], pointwise throughout the whole input box. No clipping
sign branch has been discarded. In particular, a passing saturated matrix
cannot compensate for a failing centered matrix.

The margin is subtracted **before** congruence. Thus m is in the original
Euclidean coordinate norm. P is only a fixed proof-conditioning matrix;
it is not a state-dependent inverse or an unreported change to the update.
The strict minor test is sufficient, not necessary. An exact boundary root
or an overestimated interval retains an unresolved result.

## A separate operator bound and conditional contraction

If a caller supplies L, the program also collects the entire scalar

    N_lambda=L^2*mu^2-sum_ij B_lambda,ij^2

for both endpoints. Nonnegative certified lower endpoints and mu>0 prove
`||A_lambda||_2<=||A_lambda||_F<=L` there. Norm convexity gives the same
operator bound for all lambda in[0,1]. This optional Frobenius test is
conservative; failure does not refute an operator bound. The lower matrix
bound never stands in for L, and a certificate without L cannot claim
contraction. Equality is allowed for the nonnegative norm-surplus test.

Suppose, additionally, that these matrices are the actual almost-everywhere
Jacobians of the clipped source-eliminated moment map Psi, that the source
map is Lipschitz, and that one certificate or a complete cover establishes
the same m and L on a convex wedge domain V at a fixed hardware/design
fiber. The line-segment argument for a Lipschitz map with these generalized
Jacobian bounds yields strong monotonicity with m and Lipschitz constant L.
Euclidean projection is nonexpansive, so

    T(v)=Proj_V(v-alpha*(Psi(v)-target))
    ||T(v)-T(w)||^2 <= (1-2*alpha*m+alpha^2*L^2)||v-w||^2.

The kernel records the rational choice `alpha=m/L^2` and squared factor
`1-m^2/L^2<1` only when **both** matrix tests pass. The above map identity,
clipped-source regularity, fixed fiber and complete convex-domain coverage
are explicit additional obligations; their verification flags stay false.
A generic matrix certificate supplies no physical existence or actual
inverse theorem. A projected fixed point for inconsistent data need not
fit the feature target, and physical/full-record acceptance is separate.

## Replay, caps and execution scope

The main APIs are:

    compile_covariance_program(dag, sample_outputs, *, margin, ...)
    verify_covariance_program(dag, sample_outputs, program, *, margin, ...)
    certify_covariance(dag, inputs, sample_outputs, *, margin, ...)
    verify_covariance(dag, inputs, sample_outputs, certificate, *, margin, ...)

Each sample is `(three_u_output_names, S_output_name, three_r_output_names)`.
The scalar output namespace is `source_covariance:` followed by `mu`,
`a:i`, `b:i`, `M:i:j`, `B:lambda:i:j`, `sym_cleared:lambda:i:j`,
`congruent_shift:lambda:i:j`, `minor:lambda:size` or `norm_surplus:lambda`.
The last family exists only when L is supplied. All sample S outputs are
also exposed as `S:k`.

Verification rebuilds the program and Taylor proof against caller-owned
source, selected samples, input box, margin, L, congruence and sample weights.
Canonical hashing rejects Boolean/integer metadata aliases and nonstring
mapping keys; caller precision can be required explicitly. No reported
interval, compiled polynomial, success flag or contraction factor is trusted.

Source expansion limits may replace a too-large polynomial by its exact
original source node, explicitly recording that fallback. This preserves
soundness and may lose cancellation. Exhausted final collection or node
caps yield no usable program. Value/jet failures retain an unresolved result.
As in the frozen backend, these are bounded accepted structures and per-pass
arithmetic caps, not a universal bound on Python runtime or rational-operation
cost. Analytic source smoothness does not guarantee a wide natural interval
pass will validate every original domain or active root. No unproved domain
floor overrides evaluation, and no completeness claim accompanies this test.

Exact rationals remain exact. A Python float is interpreted as its stored
binary rational, not as its intended decimal value or an outward enclosure.
The actual optical compiler and all native membership/source restrictions
must be bound by an additional adapter; this generic module imports none.

## Abstract controls with retained correlation

Use the eight cube rows `u=(epsilon1,epsilon2,epsilon3)`, epsilon_j in{-1,1},
and `S=1+x*epsilon1*epsilon2` on x in[-3/4,3/4]. With r=u, exact collection
gives

    mu=1, a=b=0, M=[[1,x,0],[x,1,0],[0,0,1]].

Both endpoint tests certify m=1/8 and L=3, giving the conditional squared
contraction factor575/576. Independent SymPy expansion reconstructs all
six minors and both norm polynomials. The uncollected source expression
`mu^2-a0^2-m*mu` has a negative interval lower endpoint, so even a diagonal
positivity test using separate moment ranges fails on the same abstract
box. No sampled optical value is involved.

A second fixture uses the same correlated source weights and shared varying
response ratio `kappa=1+x^2` on[-1/2,1/2]; it also certifies m=1/8,L=3.
Other controls cover fixed nonorthogonal congruence, centered rank loss,
strict boundary roots, zero source slopes, large skew response requiring
an independent L, missing L, canceled reciprocal domains, resource caps,
exact-node fallback, foreign row associations, changed inputs and tampered
polynomials/intervals/scope flags. These establish an executable generic
certificate mechanism, not actual native seven-degree covariance positivity.

The author script/report are
`experiments/source_covariance_certificate_control_2026_09_27.py` and
`experiments/results/universal_attack_2026_09_27/source_covariance_certificate_control.json`.
