> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_SOURCE_COVARIANCE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the source-covariance reduction

The mathematical reduction in `SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md`
is sound within its stated conditional fiber. No correctness defect was
found. Its source readout is proved monotone through seven degrees; the
actual canonical wedge covariance inequality is still an open obligation.
No optical value, point, record, expression, derivative box or contractor
was evaluated for this review. The independent script imports only general
exact algebra libraries and uses deliberately nonoptical examples.

## Moment, Schur and clipping checks

At fixed supplied outer hardware and rotors, source affinity gives
F=B+pG. With z=p/d and W=atan(beta+zG), the common atan denominator cancels
from W_v/W_z. Thus the ratio kappa=F_s/(d*c*F_p) has exactly affine source
dependence. It is important that the wedge scales c are fixed in this
fiber. The formula is not differentiation through a changing outer chart.

The X raw moments are a fixed invertible recombination of the four fitted
X coefficients. The Y raw mean is a replacement for the former fitted Y DC
feature, using the available full record. These two changes have different
data contracts, correctly distinguished in the author note. Positive sample
slopes do not imply a positive fitted-DC slope: an independent three-row
design has fitted-DC weights (5/6,1/3,-1/6), so positive slopes (1,1,10)
give derivative -1/2. Their raw average remains positive.

For weights S, let mu=<S>, a=<S*u>, and b=<S*e>. The eliminated derivative
is G_lambda+E_lambda, where

    G_lambda=<S*u*u^T>-lambda*a*a^T/mu,
    E_lambda=<S*u*e^T>-lambda*a*b^T/mu.

This is the exact Schur complement for an interior source and the
uncentered block for a saturated source. Intermediate lambda in [0,1]
describes the generalized derivative at a clipping transition. In
particular G_lambda=G_1+(1-lambda)*a*a^T/mu. Saturation cannot weaken the
baseline covariance floor. The cross-error may be nonsymmetric; only its
symmetric quadratic form matters for strong monotonicity.

The joint block made from u and e is positive semidefinite for every
lambda in [0,1]. This gives the stated correlated Cauchy inequality. The
raw design floor gamma/2 yields G_1 >= S_min*gamma/2 by minimizing the
weighted square in its constant coefficient. The operator upper bound
and ratio-window test follow from the same positive semidefinite form,
the moment cap h, and Cauchy-Schwarz. The exact crude threshold is indeed
sum r_j^2 < 48/(211*2^21). It does not establish useful actual ratio bounds.

The independent control constructs a different six-row rational design
with a certified raw Gram floor 1/1000 and unequal weights 1,2,3,5,7,11.
It checks exact Schur identities, clipping at lambda=0,2/5,1, all principal
minors of the joint Gram blocks, and cross-direction Cauchy inequalities.
This supplements the author's cube example rather than rerunning it.

If the actual covariance inequality and a finite Lipschitz upper bound
are eventually proved, the claimed projected-step contraction follows.
For line integration through clipping transitions, use the stated convex
generalized derivatives, or limits of parallel segments. Ambient almost-
everywhere differentiability alone should not be interpreted as a claim
that every particular segment avoids its exceptional set. The author's
lambda formulation supplies the required transition control.

## Source floor and deterministic noise scope

The lower gain uses B>1, R>1/5, outgoing vertical 0<v<=1, and T<n<29/16;
thus every gain exceeds 16/145. The existing all-prism upper bound 11/8
and absolute signed-position recurrences give an atan argument below 41.
The independently recomputed source floor is

    (16/145)^3/(1+41^2)=2048/2563893625 > 2^(-21).

The original branch theorem and native source/geometry ranges are necessary
premises. This is not a new estimate on an arbitrary optical source or a
new actual forward evaluation. The strict lower bound implies uniqueness
and Lipschitz continuity of the clipped raw-mean source inverse for fixed
wedges. Clipping a target outside the endpoint mean range is not fitting it.

For clarity, the floor also gives a deterministic error interpretation.
With the same supplied hardware and wedges fixed, per-axis coordinate
sup error eta, or deterministic per-axis RMS error eta, changes the raw
atan mean by at most eta/d. The first assertion uses |atan'|<=1; the RMS
version also uses Cauchy-Schwarz for the sample mean. Returning from z to
physical p cancels d, giving physical source perturbation at most
min(10,2^21*eta). Two independently eta-compatible records would instead
have the corresponding factor 2 before applying the width cap. Arithmetic
error in the transformed mean must be added to its mean-error allowance.
This large conservative factor is not a wedge stability, a noisy full18
recovery guarantee, or evidence that the floor is sharp.

## Determinant obstruction and scope

The generic countermodel has positive source and effective-wedge slopes,
but its origin covariance contains I+(7/4)A. An independent polynomial
calculation gives

    det(I+t*A)=(1+2t)^2*(1-t),

which is negative at t=7/4. At the other stated endpoint all local ratios
are one and the positive weighted design spans the wedge directions, so
the covariance is positive definite. The reciprocal-slope lower bound
kappa>=1/8 is verified by its exact square identity. A fixed nonsingular
preconditioner and positive definite metric cannot make both endpoint
symmetric parts positive: such a matrix has positive determinant, while
fixed multiplication preserves the change of determinant sign.

This obstruction is to a proposed proof from those generic assumptions.
It is not a canonical-prism counterexample, and the eight cube rows are
not asserted to be the native 200-time sinusoidal design. The actual
canonical relations could still enforce the missing covariance bound.
Neither the original full18 goal nor general seven-degree inversion is
settled by this reduction. The supplied hardware/rotor fiber, separated
absolute-frequency premise, full-record acceptance and deterministic
measurement contract remain necessary scope distinctions.

Evidence: `experiments/seven_degree_source_covariance_independent_audit_2026_09_27.py`
and its source-hashed report in `experiments/results/universal_attack_2026_09_27/`.
