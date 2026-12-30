> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_SCENARIO_DUAL_INDEPENDENT_AUDIT_V19_2026_09_27.md)

# Independent audit of one dual shared across finite scenarios

September 27, 2026. Verdict: no mathematical or implementation defect found.
The exact finite-scenario certificate is sound and remains explicitly weaker
than a whole-cell certificate. This audit changes no author or frozen file.
All executed expressions and response arrays are unrelated generic fixtures;
no numerical optical/rotor/source API is called.

For one signed vector lambda, the support of each declared row interval is
`max(lambda_i*lo_i,lambda_i*hi_i)`. A requested free baseline cancels only
when the exact axis mass is zero. The implementation enforces this before
certification. The maximum of complete scenario supports is the support
of their union and convex hull. With two separate original-record RMS balls,
the noise support is exactly the sum of the two Euclidean supports. The
strict comparison retains equality and the signs required before squaring.

I reconstructed the proposal LP independently. Each auxiliary z dominates
both signed interval endpoints; every scenario uses the same lambda and
the same two nonnegative norm-majorant variables. The gap row is

    delta + sum_i z_si + c_x*t_x+c_y*t_y - lambda*y <= 0.

The constraints `abs(lambda_i)<=t_axis` and `t_x+t_y<=1`, together with
`c_a>=eta_a*sqrt(N*m_a)`, give a conservative proposal objective. The original
N is retained even for sparse selected rows. Empty axes have zero t. The
variable/constraint/nonzero preallocation counts agree with the sparse
construction. These facts establish the LP's intended sufficient proposal
conditions, not optimizer optimality or completeness.

The numerical optimizer's support variables, status and objective are not
proof. Only its first m weights are rationalized. Exact mean subtraction
restores requested zero masses; a common positive rescaling restores the
proposal normalization. Fresh support and Euclidean-noise evaluation after
these changes prevents a lost numerical margin from becoming a certificate.
Typed canonical replay binds every scenario, row ID, sample/axis key, value,
RMS allowance, original N and baseline condition. No problem flag can assert
source coverage or whole-cell exclusion.

The independent control uses six rows on both axes and 32 scenarios with
heterogeneous interval radii and nonzero generic responses. It constructs an
exact feasible vector for all 201 LP variables, checks 429 inequalities and
two mass equalities independently, and enumerates 2,048 interval-box vertex
pairings. Its rational normalized dual has exact noise supports 1/2 and 1;
the proposed infinity-norm noise cost is conservatively larger. A perturbed
gap and a lowered support variable are correctly recognized as infeasible
LP witnesses. Direct exact certification depends on neither witness.

A separate generic composition uses both axes, a shared radical baseline,
and a nonlinear parameter in [-2,2]. An affine feature family and a quadratic
family agree at both endpoint scenarios. The affine family has constant
combined support -4d and is excluded by the complete v19 corner gate. The
quadratic family's combined support is -q^2*d, and its q=0 interior fit is
retained by that gate despite the strict finite-scenario separation. This
is the essential quantifier check; it is not an optical ambiguity example.

The author's 32-scenario example is also source-reviewed and its report is
hash-bound, but the independent checks do not merely rerun that script.
The new audit report binds final selector and gate source versions. Optical
source association, nonlinear scenario coverage, physical existence, useful
optical exclusion, optimizer optimality and full18 recovery remain unproved.
