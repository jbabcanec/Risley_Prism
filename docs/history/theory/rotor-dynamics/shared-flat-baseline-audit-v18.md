> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_FLAT_BASELINE_INDEPENDENT_AUDIT_V18_2026_09_27.md)

# Independent audit of the shared all-flat baseline

September 27, 2026. The review concerns the new v18 module
`shared_flat_baseline_v18_2026_09_27.py`, its proof note and author controls.
Frozen v1–v17 sources are unchanged. No correctness defect was found.
The exact original-source numerical wrapper was inspected but never called.
All executed numerical expressions belong to unrelated generic examples.

## Projection and its exact dual

For a declared feature row, the image of its independent gain box is the
entire interval between the minimum and maximum endpoint sums. Allowing one
common baseline gives the closed convex set

\[
 C=I\mathbf1+\prod_k[\ell_k,u_k].
\]

For the free-baseline case a minimizing baseline exists within the least
left and greatest right endpoints of the allowed-baseline intervals. For a
finite closed interval it exists by compactness. The squared-distance
objective is convex and piecewise quadratic. Each open endpoint segment has
a constant active set, and its stationary point is the mean of that set's
active endpoints. Endpoint candidates cover stationary points at a kink,
singleton domains and flat minimum intervals. The author's finite search
therefore includes a minimizer; it assumes neither strict convexity nor
uniqueness.

The independent control does not repeat this search. For each returned
baseline and fitted vector it verifies primal membership, forms the residual
\(\lambda=y-f\), and enumerates every vertex of the declared support box.
It checks

\[
 \lambda\cdot f=h_C(\lambda),\qquad
 \lambda\cdot y-h_C(\lambda)=\|\lambda\|_2^2.
\]

These identities prove global optimality: for any \(z\in C\),
\(\lambda\cdot(y-z)\ge\|\lambda\|^2\), and Cauchy–Schwarz gives
\(\|y-z\|\ge\|\lambda\|\), with equality at the returned fit.
The unbounded-baseline case also requires exactly zero residual mass.
At a bounded endpoint the support is taken at the correct endpoint for the
signed mass. The independent fixture uses four unequal mixed-sign feature
rows, gains of both signs, 81 rational target tuples, and four baseline
domains, including an unbounded and a singleton domain: 324 complete
projection proofs and 9,072 exact support-vertex comparisons.

This establishes projection onto the declared relaxation. It establishes
neither physically realizable gains nor a unique physical baseline.

## Whole-cell support and two separate noise budgets

For any point in the declared row cones,

\[
 \lambda\cdot F\le
 \sum_a B_a\sum_k\lambda_{ka}
 +\sum_{k,a,j}\max(m_{kaj}\lambda_{ka}x_{kaj},
                         U_{kaj}\lambda_{ka}x_{kaj})=:H.
\]

The maximum takes the sign of the complete weighted feature. It handles
negative weights, negative features, zero amplitudes and equal gain
endpoints without division. Each baseline is multiplied by its exact axis
mass before interval evaluation. A zero mass removes that baseline from the
selected expression, while the whole supplied DAG retains its operation
domains. Nonzero masses retain correlations between the two baseline
expressions as well.

Per-axis RMS allowances give separate full-record Euclidean budgets. For
distinct selected sample/axis rows and the original sample count \(N\),

\[
 \lambda\cdot(y-F)\le
 \sqrt{N\eta_x^2\sum_k\lambda_{kx}^2}
 +\sqrt{N\eta_y^2\sum_k\lambda_{ky}^2}.
\]

The implementation does not replace \(N\) by the selected-row count, pool
the two axis budgets into one smaller ball, or charge duplicate rows.
For a proved upper bound \(U_H\), exclusion uses a strict inequality for
\(\lambda\cdot y-U_H\). The two successive squarings retain their positive
sign conditions. Equality remains unresolved.

The independent four-row example has a broad shared radical baseline on
both axes, unequal signed weights and mixed-sign features. Its support is
exactly 3, its data pairing is 19, and the noise terms squared are 18 and
72. Thus the strict gap 16 exceeds \(9\sqrt2\). This is a generic example;
it is not asserted to be a physical rotor trace. A separate fixture retains
two nonzero baseline masses and cancels their shared radical across axes in
the collected expression. Further controls retain the exact nonzero
two-axis boundary \(\sqrt1+\sqrt4=3\), reject changed rows, noise and clock,
and leave resource limits and an unused invalid root unresolved.

## Original formula and coordinate association

The physical input to this audit is the v18 reverse-flattening theorem.
For each qualifying original row, flattening in order 3, 2, 1 stays in the
proved half-margin class. Its resulting necessary gain bounds are used
per row. No arbitrary straight path between mixed-sign fifteen-degree
candidates is assumed. The stronger third gain floor is used only under
the direct original-output qualification premise.

The source compiler first authenticates the complete actual graph through
the independently reviewed flat-terminal carrier. It then constructs a
smaller analytic feature DAG. This smaller DAG is a necessary relaxation;
it does **not** execute the original optical constraint prefix. Original
constraints and native membership remain candidate obligations bound by the
carrier and source fingerprint. Removing them from the evaluated necessary
condition can weaken exclusion but does not remove a qualifying physical
candidate. It cannot justify an existence or reconstruction claim.

The independent source controls use symbolic expressions only. They
reconstruct the two baselines directly from three flat plate translations,
the source height six, two gaps and the terminal distance:

\[
 B_a=p_a+(6+2g+d)b_a+
 3\frac{b_a}{\sqrt{1+b_a^2}}
 \sum_{j=1}^3
 \left(n_j^2-\frac{b_a^2}{1+b_a^2}\right)^{-1/2}.
\]

They independently verify the initial Cayley phase, positive-angle step
rotation, unit identities, amplitude
\(A_j=a_j/\sqrt{1+a_j^2}\), and every selected feature
\(dA_j u_{kja}\). The unit identities justify the exact rotor component
clamps without a sampled or numerical trigonometric value. No division by
the wedge amplitude occurs. Physical prism order, signed amplitudes and
speed collisions are preserved.

A sparse source keeps all eighteen original chart inputs, exact step
\(1/20\), caller row order, actual output indices, native stored-binary
glass bounds and narrowed candidate bounds. The example source excludes a
zero terminal wedge and includes an extra equality; this does not prevent
the external flat comparison. The baseline depends on all three glasses,
the common distance and gap, and only its own beam/source coordinates.
No target is supplied to this source. Clock, equation, physical-order,
native-glass and row mutations are refused, as are fabricated qualification
flags and a modified expression DAG.

The source numerical call chain was reviewed without execution:

1. Freshly reconstruct the actual source and selected row program.
2. Require the caller's eighteen-coordinate box to be contained in the
   authenticated candidate bounds, with exact target keys for those rows.
3. Check the three tangent boxes lie inside \(2-\sqrt3\), and
   \(B(d_-)-|y_{ka}|\ge\sqrt N\eta_a\), with both sign conditions
   preserved by rational squaring.
4. Apply the same target, noise, original clock and box to the generic
   whole-cell support proof, then recheck the source fingerprint.

The output gate is compatibility-conditioned: a compatible candidate then
has the required original small output and half-margins. It does not prove
that every arbitrary point of the box is a physical transmitted state.
The exact-grid association is the declared reduced source's clock, not an
unproved equivalence to a floating implementation's sampled clock.

## Replay and limitations

Replay reconstructs the actual problem and includes canonical digest
comparison, rejecting Boolean/integer aliases as well as changed numerical
bounds and semantic flags. Partial arithmetic results, caps and unavailable
strict gaps produce no exclusion. The source-only compiler does not set
qualification, physical existence or optical exclusion flags.

The report binds the author module, note, control and final author report,
this audit, and the reused proof kernels. No author changes were requested.
The control does not establish a useful actual optical dual, practical
whole-prior confinement, integration into a frozen global driver, or blind
full18 recovery. All optical and physical-rotor numerical execution counters
remain zero.
