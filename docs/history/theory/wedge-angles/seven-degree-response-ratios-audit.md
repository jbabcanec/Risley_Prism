> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of seven-degree canonical response ratios

The response-ratio theorem in `SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md`
passes independent mathematical review. No remaining defect was found.
The control independently differentiates free transfer identities, reduces
polynomial numerators on the unit circles, reconstructs the Bernstein
certificates and position recurrences, and checks exact affine extrema.
It imports no optical model, graph, evaluator, derivative enclosure or
contractor. No optical point or record is instantiated.

## Contact identities and stage hypotheses

Starting from P'=M Q+ell*b/v, Q=P+3a/B, direct chain differentiation gives
the author's backward Lambda recurrence and the wedge lever formula. In
particular the source ratio has the UPSTREAM gain in its denominator;
the downstream position gain cancels. Both contact signs are correct:
C=-M_s*v^3/f_s and D=-M*M_a*v^3. Reducing their independently differentiated
expressions modulo q^2+R^2=1 and c^2+s^2=1 gives the stated formulas.
The positive factors in D imply sign(D)=sign(s), including zero tilt.

The two cubic Bernstein certificates are independently reconstructed on
all four quarter intervals. Their minimum coefficients are respectively
1247/307200 and 449/60000, strictly positive. The resulting correlated root
estimates imply |C|<3071/5120<3/5 and |D|<249/1280<1/5. No sign alignment
between beam, face normal and outgoing ray is assumed.

As an additional independent check, the incoming contact also satisfies

    D=s { c[1-n^2(R/T)^3] + s(n^2-1)(q/T)^3 }.

This follows by exact reduction using q^2+R^2=1 and T^2-R^2=n^2-1.
Since T^2>=n^2 R^2, 0<=n^2(R/T)^3<=1. Also
(n^2-1)/T^3<=1/sqrt(n^2-1)<5/4. Hence
|D|<(1/8)(1+5/32)=37/256<1/5. This confirms the required bound by a
different estimate; the author's retained Bernstein proof is unchanged.

The root-free bound H=M^2*v^3<=1 follows from the exact nonnegative
decomposition of T^2-B^2R^2v. It is used only after the backward numerator
is proved positive. The stage vertical bound v1>13/16 needs the stronger
saved outgoing sine bound 1099/1920; the looser 7/12 bound alone would not
suffice. That stronger bound is part of the frozen branch proof and is
explicitly checked here. Likewise 71/96 proves v2>2/3. The remaining glass
root and coarse slope comparisons have strict rational slack.

The proof uses the CLOSED rational index lower endpoint n>=13/10.
During review the author corrected the presentation from n>13/10 and
Delta>3/10 to weak inequalities. The final eta>48/175 remains strict
because cT/B<35/32. Thus no rational outer-bound endpoint is omitted.

## Native geometry and the response floor

The three Q majorants are independently reconstructed from both native
source endpoints, the initial beam drift, each glass increment, and the
two common unknown air gaps. The gap and final distance stay free on
[2,15] and [50,200]. Absolute position bounds, not positive physical leg
lengths, justify the sign-insensitive estimates.

Exact affine corner comparisons first prove A2>40 and B2>12. This ordering
of the proof validates replacement of division by H<=1 by a lower bound.
It then gives exactly the author's lever minima

    565155915749/129313013760 > 4,
    20816729/3157056 > 6,
    1249903/71680 > 17.

Separately minimizing l_i-c_i*d, rather than dividing an absolute minimum
by a convenient distance, proves the normalized floors 2/25,3/25,17/50.
Combining these with eta>48/175, H<=1 and the old upstream gain upper bound
gives the stated three ratios, each strictly greater than 1/50.
The total-angle sensitivity identity and the log-source-gain chain are
also checked independently as products of formal positive stage factors.

These are partial derivatives in independent effective face sines. Physical
wedge columns additionally contain the rotor component and angle conversion,
which may change sign or vanish. Pointwise positive effective responses do
not prove a source-eliminated covariance bound or a joint inverse theorem.

## Quantitative finite-lag consequence, with prior-art credit

The September 17 finite-lag separators and September 18 rotor-ordering
mechanism already exist. In particular `T5_ROTOR_ORDERING_VERDICT_2026_09_18.md`
states position monotonicity as an assumption supported by numerical
evidence on its broader prior. The new analytic result supplies that premise
and an explicit magnitude floor on the seven-degree domain. This is a
restricted-domain strengthening, not a new ordering algorithm or T5 closure.

Combining F_sj/(d F_p)>1/50 with the independently proved F_p>3/8 gives

    F_sj > 3d/400,              j=1,2,3.                  (A)

Take two times of the SAME unknown physical system, in one axis. Suppose
Delta s_j=s_j(t2)-s_j(t1)>=0 for every prism, with at least one positive.
The straight effective-sine segment stays inside the proved independent
sine cube, while glass, distance, gap, beam and source are fixed along that
segment. Integrating (A) gives

    F(t2)-F(t1) > (3d/400) sum_j Delta s_j.             (B)

All eighteen hardware coordinates may remain unknown: the theorem is
uniform over their retained priors. It requires no speed separation and
permits collisions and zero wedges. Native distance can be replaced by any
proved lower bound d_lo, including 50. This concerns one axis at a time.

For deterministic per-row errors |Y_k-F(t_k)|<=eta_k, compatibility requires

    Y_2-Y_1+eta_1+eta_2 > (3d/400) sum_j Delta s_j.

Thus if a parameter cell proves Delta s_j>=delta_j>=0 with sum delta_j>0,
it is excluded whenever

    Y_2-Y_1+eta_1+eta_2 <= (3d_lo/400) sum_j delta_j.

If only nonnegative increments, including the all-zero case, are established,
use the corresponding weak necessary inequality and preserve equality.
Reversing the ordered endpoints gives the analogous decreasing test.
Only knowing that the SUM of increments is positive is insufficient: mixed
signs can cancel even for a linear response with every partial derivative
positive. This limitation is independently demonstrated by a free linear
counterexample. The old opposing-rotor blind families are not removed.

For an n-sample deterministic per-axis RMS bound eta, a particular observed
pair has error difference at most sqrt(2n)*eta by Cauchy-Schwarz; at n=200
this is 20*eta. RMS eta must not be used as a per-row eta without this
conversion. Grid, clock or stored-output discrepancy must likewise enter
the declared deterministic allowance when applicable. No such observations
or allowance evaluations are carried out here.

This corollary is a necessary exclusion condition only. No rotor cover,
native recovery, observed exclusion, noise threshold for wedge recovery or
full18 uniqueness follows from this audit.

Evidence is in
`experiments/seven_degree_response_ratios_independent_audit_2026_09_27.py`
and its source-hashed report under
`experiments/results/universal_attack_2026_09_27/`.
