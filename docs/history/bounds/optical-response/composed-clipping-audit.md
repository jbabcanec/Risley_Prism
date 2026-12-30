> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COMPOSED_CLIPPING_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the composed clipping certificate

Date: 2026-09-27. Reviewer: independent `global_identifiability` agent.

**Verdict: pass within the declared comparison-envelope scope.** No
mathematical or implementation defect was found. The exact alternatives are
complete for the finite independent-row envelope. They do not decide
contraction of the actual optical map when that envelope fails.

Reviewed `risley_lattice/composed_clipping_certificate_2026_09_27.py`
(SHA-256 `b67f9042c30f8253b603bfa0af8e7e771bd6bcbd3df145bf6415a43b8c5ed33d`),
the accompanying `COMPOSED_CLIPPING_CERTIFICATE_2026_09_27.md`, its control,
and the original direct-slope certificate and five-degree release note.
No optical response, rotor sequence or inverse iteration was evaluated.

## Completeness, including reducibility and nonattainment

The positive-perturbation proof is valid. If
\(H_i(x)=\max_{r\in R_i}r x\), put
\(H_\epsilon(x)=H(x)+\epsilon(\sum_jx_j)\mathbf1\).
It is exactly the row-max map for the policies
\(A_\epsilon=A+\epsilon\mathbf1\mathbf1^T\).
Normalizing its output maps the compact nonnegative unit simplex
continuously into its interior. Brouwer yields \(w_\epsilon>0\) and
\(H_\epsilon(w_\epsilon)=\lambda_\epsilon w_\epsilon\).
Select one maximizing row in each coordinate. The resulting positive policy
has that positive eigenvector, hence Perron root \(\lambda_\epsilon\).
Every other perturbed policy satisfies
\(B_\epsilon w_\epsilon\le\lambda_\epsilon w_\epsilon\), so its spectral
radius is no larger. Therefore
\[
 \lambda_\epsilon=\max_A\rho(A+\epsilon\mathbf1\mathbf1^T).
\]
The bridge back to the original infimum is
\[
 \inf_{w>0}\max_i\frac{H_i(w)}{w_i}
 \le \max_i\frac{H_i(w_\epsilon)}{(w_\epsilon)_i}
 \le\lambda_\epsilon.
\]
Continuity of each spectral radius and the **finite** policy family gives
the required limit. No positive limit of \(w_\epsilon\), nor a policy that
is fixed for every epsilon, is required. The reverse inequality follows
from \(Aw\le H(w)\). Thus equality of the infimum and the largest policy
radius holds even when the infimum is unattained. In particular, a nonzero
nilpotent policy can have infimum zero with no positive zero-rate weight.

If strict weights fail at a rational threshold, some policy has a
nonnegative Perron vector satisfying \(Av\ge q_0v\). Normalizing it makes
the rational polytope in the note nonempty; compactness supplies a vertex.
Its rationality follows from rational defining constraints, even when the
Perron root/vector themselves are irrational. The code enumerates enough
active constraints to find such a vertex. No floating spectral or LP result
is being used as a proof.

The separate witness replay verifies the original row inequalities or the
original policy/vector inequalities. Deduplication, reducible policies and
equality are consistent with the proof. Floating inputs are accepted as
their exact binary rational values, as documented; this supplies no
outward rounding guarantee for external optical bounds.

## What the 637-leaf result establishes

I replayed `synthetic_controls()` and `saved_cover_audit()` directly without
rewriting either the frozen cover or the saved output report. All eight
synthetic cases, their scale/corruption checks, and all 637 rational leaf
comparisons passed. The frozen input hash remains
`5e190a04e2623105af5517b61d5e0550415cb04ef40a644b99f13f91ebca8264`.
A further exact call on the nonzero nilpotent chain at threshold
`1/1000000` returned and verified strict weights, checking the nonattainment
case at a much smaller positive threshold without a tolerance.

The original five-degree theorem uses a collective Euclidean bound. The
new conversion replaces it with the rank-one nonnegative matrix
\(M=\mathbf1c^T\), where \(c_i=K\sqrt{211/400}\,r_i\ge0\).
Its best weighted-maximum rate is exactly \(\sum_i c_i\): directly,
\[
 q(w)=\frac{c^Tw}{\min_i w_i}\ge\sum_i c_i,
\]
with equality for equal weights. Thus the exact rational squared-rate
comparisons suffice for all 637 leaves even if the unsquared coefficients
are algebraic. The single replay using an outward rational square root is
an additional implementation control, not the basis for the other 636
conclusions.

All 637 original squared Euclidean bounds remain below one. All 637
squared rates of **this specified conversion** exceed one; the displayed
rate range `1.1419044526` through `1.7216581446` and the old worst Euclidean
rate `0.9948779513` agree with the report. The appropriate clipping
couplings on that five-degree rectangle are zero. Inserting fifteen-degree
prefix couplings there would be a different comparison problem.

Consequently this audit rules out rescue by diagonal weights after the
specified column-to-entry conversion, and also rules out entrywise larger
envelopes. It does not rule out stronger rowwise bounds from the same
physics, retained signs or correlations, another norm, or contraction of
the actual optical map. The existing successful Euclidean proof is itself
evidence of that distinction.

The remaining fifteen-degree task is still to prove suitable global
difference/endpoint bounds in common coordinates on the actual feasible
domain, including the fitted source readout. A successful inner comparison
certificate would additionally need full-record compatibility and blind
outer hardware/rotor selection. This audit supplies neither of those
missing full18 conclusions.
