> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Q_uniform_hardware_guarantee.md)

# Q. Deterministic accuracy from a declared hardware range and noise bound

2026-09-29. Theorems and an interval-verified implementation.

The promised accuracy is a worst-case native error epsilon, not exact
equality of continuous parameters at positive noise. There are two
different scopes:

1. P1 gives full-native-competitor confinement from its explicit long
   record and small-noise conditions. It does not require a calibrated
   hardware neighborhood, but its sufficient constants are conservative.
2. This note gives a usable uniform guarantee on a DECLARED hardware
   tolerance box. Every hardware vector and every allowed noise vector
   in that regime are covered. It does not exclude hardware outside
   that box, even if the outside hardware fits the same observations.

A box found around a fitted answer cannot simply be declared to contain
the truth. Its role must come from independent hardware constraints or
from a separate proof excluding all outside candidates.

## 1. What "every noise vector" requires

Let H be the allowed hardware set and F_K its two-axis K-sample map.
Write C(y,eta)={theta in H: ||F_K(theta)-y||_infinity<=eta}.
For scalar native target epsilon, a center (not necessarily compatible
with y) can enclose C(y,eta) within epsilon exactly when

    max_j [sup_{theta in C} theta_j-inf_{theta in C} theta_j]
        <=2epsilon.                                      (Q1)

The coordinate midpoints of these ranges supply such a center. A
compatible center is a stronger requirement and is not inferred here.

**Proposition Q1 (universal two-point criterion).** An epsilon-radius
center exists for every nonempty C(y,eta) if and only if

    ||F_K(a)-F_K(b)||_infinity<=2eta
       implies ||a-b||_infinity<=2epsilon, for all a,b in H. (Q2)

Proof. Any two compatible points have forward distance <=2eta, giving
(Q1). Conversely, if (Q2) fails, their midpoint observations are within
eta of both points; no epsilon-radius center can enclose them. QED.

Thus percentages of successful fits cannot establish the desired claim.
One must bound every pair in H or otherwise enclose the entire compatible
set. The strict bad-pair test is native distance >2epsilon: equality
is not an obstruction to a closed epsilon-radius guarantee.

**Proposition Q2 (positive noise cannot give exact continuous recovery).**
Suppose H contains a nonconstant continuous physical parameter path and
F_K is continuous on that path. For every eta>0 there are two distinct
path parameters compatible with one observation vector at allowance eta.

Proof. Choose two distinct sufficiently close path parameters so their
forward distance is <2eta, and take midpoint observations. QED.

This is consistent with a deterministic guarantee at every positive
epsilon when a sufficiently small allowance is provided. "100%" may
describe the quantifier over hardware and noise, not zero parameter error.

## 2. An explicit sufficient bound on a hardware box

Fix the closed convex box X={theta: |theta-c|<=r}, with r_j>0, in
physical order. All its sampled rays must satisfy the certified branch
guards. Let J(theta)=D F_K(theta). Pick any fixed real matrix C of size
14 by 2K. The implementation stores its binary64 entries as exact
coefficients; being a good approximate inverse is useful but not assumed.

Suppose an explicitly verified nonnegative matrix B satisfies

    |I-C J(theta)|<=B for every theta in X,               (Q3)

entrywise, and a positive vector w satisfies

    beta=max_j (B w)_j/w_j <1.                           (Q4)

Let kappa_j=sum_i |C_ji| and let p be any verified upper bound on
(I-B)^(-1)kappa. An explicit starting upper bound is

    p^(0)=w max_j(kappa_j/w_j)/(1-beta),
    p^(n+1)=kappa+B p^(n).                               (Q5)

Every iterate in (Q5) is a valid upper bound. This uses nonnegative
matrices and the convergent Neumann series, without a statistical norm.

**Theorem Q3 (uniform hardware/noise bound).** Suppose the unknown
truth theta* belongs to X and |y-F_K(theta*)|<=eta componentwise.
The projected iteration

    x_0=c,
    x_(n+1)=Pi_X[x_n-C(F_K(x_n)-y)]                       (Q6)

has one fixed point in X and converges from every point in X. Its
limit obeys the componentwise error bound

    |x_infinity-theta*|<=p eta.                          (Q7)

If each computed projected step differs from the exact step by at
most q_n componentwise, valid finite-step error bounds are

    e_0=r,
    e_(n+1)=B e_n+kappa eta+q_n,
    |x_n-theta*|<=e_n.                                  (Q8)

These statements hold simultaneously for every theta* in X and every
noise vector in [-eta,eta]^(2K). In particular (Q8) bounds the distance
to EVERY compatible member of X, not merely the generating truth.

Proof. The mean-value integral and (Q3) give
|[a-CF_K(a)]-[b-CF_K(b)]|<=B|a-b| on the convex set X.
Coordinate clipping is nonexpansive componentwise. Thus (Q6) contracts
in the w-weighted infinity norm by at most beta, maps X to itself,
and has a unique fixed point by Banach's theorem. At theta*, the
unprojected step differs from theta* by C(y-F_K(theta*)), bounded
componentwise by kappa eta. Since Pi_X(theta*)=theta*, induction
proves (Q8). Passing to the limit and using (I-B)^(-1)>=0 proves
(Q7). No optimizer basin or data-dependent initialization occurs. QED.

The fixed point need not itself fit every sample within eta. The
guarantee is its distance to all allowed compatible hardware. Its
sample residual can be checked separately if compatibility of the
reported representative is additionally required.

## 3. A finite iteration and precision prescription

For positive coordinate targets epsilon_j define

    epsilon_w=min_j epsilon_j/w_j,
    R=max_j r_j/w_j,
    eta_max=min_j epsilon_j/(4p_j),
    q_j=(1-beta)w_j epsilon_w/4.                        (Q9)

Choose N with beta^N R<=epsilon_w/4 and compute every step with
error <=q. If 0<=eta<=eta_max, then

    |x_N-theta*|<=epsilon/4+epsilon/4+epsilon/4
                =3epsilon/4 <epsilon.                 (Q10)

The three terms are initial uncertainty, accumulated measurement noise,
and accumulated arithmetic error. The remaining quarter is slack.

Proof. B^N r<=w beta^N R. The noise sum is at most p eta. Because
B w<=beta w, the arithmetic sum is at most
q/(1-beta)=w epsilon_w/4. Each is <=epsilon/4. QED.

The implementation bounds binary64 update errors using point interval
evaluations and outward matrix-product errors. If these exceed q it
reevaluates the step with arbitrary-precision outward intervals, doubling
precision until it meets the bound. Uniform strict physical margins make
the optical graph continuous and computable at each iterate, so these
interval widths tend to zero. The certificate also checks a sufficient
binary64 output-representation margin; inward clipping errors are included
in q. This makes the prescription executable for the target tolerances
accepted by that representation check.

Binary64 calculations use ivx's stated A-fp, A-libm and A-blas assumptions.
The precision fallback additionally assumes the outward-containment
contract of mpmath interval arithmetic. These are arithmetic assumptions,
not probabilities of a successful solve.

## 4. Bounding the whole box without discarding cancellations

Let J0 enclose J(c), and let H0 be the floating-point midpoint Hessian
at c, regarded as a fixed exact reference matrix. Interval second-order
AD over X gives |H(theta)-H0|<=R_H for every theta in X. For all theta
in X, the gradient mean-value identity gives

    J_ik(theta)=J_ik(c)+sum_l H0_ikl(theta_l-c_l)+rho_ik,
    |rho_ik|<=sum_l (R_H)_ikl r_l.

Consequently a sufficient matrix in (Q3) is

    B_jk=E0_jk+sum_l |sum_i C_ji H0_ikl| r_l
               +sum_i |C_ji| sum_l (R_H)_ikl r_l,        (Q11)

where E0 bounds |I-CJ(c)| including point-enclosure and product-rounding
errors. In (Q11), C H0 is formed before taking absolute values. This
preserves its cancellations. All final positive sums/products are
rounded outward. This is the same second-order principle used by the
existing deterministic certificate, now used to prove a UNIFORM
predeclared hardware regime and a convergent inverse algorithm.

The code may propose weights or a preconditioner numerically. It accepts
them only after the inequality beta<1 has been proved over the entire
box. A failed inequality returns unproved, not an impossibility claim.

## 5. Full native scope and the practical boundary

For the original fourteen full ranges, including zero wedges, no positive
noise threshold can give a universal epsilon=0.001 guarantee. P4 proves
exact ambiguities there. Excluding zero alone is insufficient for a
common positive threshold: P5 treats arbitrarily small nonzero wedges.
For a fixed finite record, O5 additionally excludes a uniform allowance
over arbitrarily slow nonzero speeds. These obstructions require explicit
regime conditions, not more successful POC trials.

With truth wedge floor |sin(ax_i)|>=1/a and the finite separation test,
P1/N2 already provide a full-native-competitor theorem at

    K>=K0(a,delta,epsilon), eta<=eta0(a,epsilon).

Those explicit constants, and the complete algebraic selector N3, supply
the original broad theoretical guarantee. The practical POC has not
implemented that global selector or proved full-prior confinement at
200 or 800 samples. Q3 supplies a distinct executable guarantee when X
is independently justified. It must never be substituted silently for
the original full fourteen-parameter prior.

Implementation: `risley_lattice/poc2_bounds.py`, with the shared interval
optical graph in `poc2_verify.py`. `experiments/poc2_hardware_bounds.py`
reproduces a declared uniform certificate and tests the implementation.

## 6. Executed finite-sample certificates

Two independently declared example boxes were certified at K=200 and
epsilon_j=0.001. Their exact centers, radii, preconditioners and interval
bounds are recorded in `experiments/results/poc2_2026_09_29/uniform_wide.json`
and `uniform_edge.json`; the full coordinate ranges and commands appear
in `experiments/POC2_HARDWARE_BOUNDS.md`.

The first has beta<0.164629, eta_max>1.33e-7 and sufficient iteration
count 6. The second has beta<0.416131, eta_max>3.23e-8 and count 13;
its wedge intervals touch +18 and -18 degrees. These numerical
inequalities are outward-rounded statements from interval AD over each
entire box. They are not inferred from recovery tests. Both require
independently known tight hardware tolerances, including speed and index
priors narrower than the target accuracy. They establish nontrivial
uniform recovery for the remaining uncertain coordinates, but do not
prove full-native-prior coverage at 200 samples.

## 7. Exact-arithmetic formal instance (September 29)

The new `formal/Risley/P2SevenRecovery.lean` is a closed Lean proof of
the finite projected inverse on the independently declared Wide box.
The theorem `P2Seven.recovery_from_200` assumes only that the truth belongs
to that box and every observed coordinate has error <=1/100000000. It
proves error <=1/1000 in every native parameter after twelve exact
projected steps, starting at the nominal hardware. It uses sample indices
0, 33, 66, 100, 133, 166 and 199 from the 200-sample k/20 record.

All optical branch guards, symbolic derivatives, Hessian enclosures,
second-order matrix bounds and finite error-budget inequalities are
proved in Lean. Rational reciprocal/root inequalities, proved pi bounds,
and Taylor bounds followed by checked angle doubling replace numerical
library contracts in this proof path. The final theorem prints only
propext, Classical.choice and Quot.sound. There are no additional axioms,
proof holes, native_decide calls or statistical assumptions.

This is a separate preconditioner and more conservative allowance than
the preceding binary64 example; it does not retroactively formalize that
implementation. `RationalStep.Run.Valid.recovery` separately proves the
soundness of a rational implementation with checked point evaluations
and step-precision inequalities. `P2SevenComputed.lean` now checks a
complete concrete rational run, with a closed theorem for its true
error and a theorem covering every compatible hardware in the box.
Its separately proved data/noise compatibility makes the control
nonvacuous. The endpoint-box formal instance `P2EdgeNineRecovery.lean`
has also passed Lean, including explicit +18 and -18 degree boundary
lemmas. It guarantees the same accuracy after fourteen steps for every
truth in that box and all coordinate errors <=1/1000000000, using
indices 0, 25, 50, 75, 100, 124, 149, 174 and 199. Its closure report is
`P2EdgeNine_closed.json`; its axioms are the same three listed above.
The formal
model is the strict mathematical transfer in `PrismChain.lean`, not a
proof of equivalence to every instruction in the Python forward program.

The hardware box retains all its previous restrictions, including speed
and index radii already below the target. No full-native-prior claim or
outside-box exclusion is introduced. Reproducibility and compiler evidence
are recorded in `formal/README.md` and
`experiments/results/lean_2026_09_29/P2Seven_closed.json`.

The checked corollaries `P2SevenOperational.lean` and
`P2EdgeNineOperational.lean` subsequently raise the common permitted noise
to 5e-8, using fourteen and twenty steps respectively. Their last error
table maxima are 0.000928842308 and 0.000977214159. They reuse the exact
same hardware boxes, optical enclosures, preconditioners and matrix bounds;
only the noise/iteration budgets change. Both print the same three standard
axioms, with separate matching `*_closed.json` and runnable `*_instance.json`
records. A failed sufficient budget at a larger allowance would not prove
impossibility or optimality.

## 8. Three-prism formal instance

The same certificate-to-recovery proof now has a fully checked P=3
instance, `formal/Risley/P3NativeRecovery.lean`. On the independently
declared eighteen-coordinate box in `experiments/POC3_FORMAL.md`, nine
selected times from the 200-sample k/20 record suffice for error <=0.001
after four projected steps, uniformly over all truths in that box and
all componentwise observation errors <=1e-7. The last integer error
table has maximum 0.000976530449. Lean also checks containment of the
entire box in the paper's native prior.

`P3NativeComputed.lean` checks a complete rational execution, including
the noncentral control truth's membership and noise compatibility.
That control uses observation errors at the allowed boundary, reserving
the certified reference-evaluation radius; its numerical maximum actual
parameter error is approximately 0.00055367321446. Its closed accuracy
theorem and the universal theorem use only the three standard axioms
listed above. Matching reports are `P3Native_closed.json` and
`P3Native_computed_closed.json` in `experiments/results/lean_2026_09_29/`.

All eighteen coordinates vary, while speed and glass-index priors are
already narrower than the target. This extension retains Q's independent
hardware-box hypothesis. It neither formalizes J1's full-native-competitor
quantifier nor establishes blind three-prism recovery over the full prior.
