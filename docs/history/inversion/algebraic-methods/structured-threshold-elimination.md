> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/STRUCTURED_THRESHOLD_ELIMINATION.md)

# Eliminate the last exit root before compiling the optical threshold

September 16, 2026. Exact symbolic construction; no archived case, optical
forward evaluation or inverse optimization is used.

## 1. Work with the last prism's threshold directly

Let M/L be the position at the last flat entry. Under the original prior and
the retained strict exit-radicand guards, L>0 by
[EXACT_SIMPLIFICATION_LEMMAS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_LEMMAS.md). Let X,H be the
incoming homogeneous direction quantities. For the last prism write

\[
 Q=\sqrt{1+W^2}>0,\quad B=\sqrt{n^2H-X^2}>0,
 \quad r=Q^2+V^2,
\]

\[
 A=QX+VB,\quad D=QB-VX>0,
 \quad R_E=rH-A^2>0.
\]

Use E=sqrt(R_E)>0 only in the proof. The construction below does not create
an E expression node. The outgoing components would be
X^+=QA-VE and Z^+=VA+QE>0. For the final gap G=d_W and an arbitrary real
threshold q, define

\[
 K=BM+3XL,\qquad u=GQ-qV,\qquad v=GV+qQ,
 \qquad P=rK-DvL.                                         \tag{1}
\]

The exact homogeneous affine transfer gives

\[
 \begin{split}
 C&=T_{\rm final}-qL_{\rm final}\\
  &=rBE M+\bigl[3rXE+D(GX^+-qZ^+)\bigr]L\\
  &=EP+ADuL.                                               \tag{2}
 \end{split}
\]

Since L_final=Z^+DL>0, sign(C) is exactly the sign of output-q.

## 2. A factored conjugate norm

Introduce two geometry expressions

\[
 Y=qDL-QK,\qquad Z_*=GDL-VK.
\]

Direct rotation algebra gives

\[
       P^2+D^2u^2L^2=r(Y^2+Z_*^2).                        \tag{3}
\]

Define the expression containing neither E nor its square root

\[
                N=A^2(Y^2+Z_*^2)-HP^2.                    \tag{4}
\]

Then the conjugate norm of (2) satisfies the exact factorization

\[
 \begin{split}
 (ADuL)^2-R_EP^2
  &=A^2(D^2u^2L^2+P^2)-rHP^2\\
  &=rN.                                                    \tag{5}
 \end{split}
\]

Because r>0, its sign is sign(N). This removes a known positive factor before
the expression reaches the generic root-elimination compiler. No cancellation
of H, D, A, u or P is asserted. In particular, A=0, u=0 and P=0 remain valid
possibilities.

## 3. Exact sign rule and eight-root construction

Let a=sign(Au), b=sign(P), and c=sign(N). Positivity of D,L means that a is
also the sign of the constant term ADuL in (2). Equation (5) and E>0 give

\[
 \operatorname{sign}C=
 \begin{cases}
 b,&a=0,\\
 a,&b=0\text{ or }a=b,\\
 ac,&\text{otherwise}.
 \end{cases}                                               \tag{6}
\]

**Proof.** The first two cases follow from addition of zero terms or terms of
the same sign. In the last case a and b are nonzero and opposite. The sign
depends on which term has larger magnitude; their squared-magnitude difference
has sign c by (5). Equality of magnitudes gives c=0 and C=0. Multiplying c by
a gives the correct sign in both opposite-sign orientations.

Formula (6) is the existing compiler's `quadratic_sign` truth table. Its three
inputs are now built directly from Au, P and N. The compiler does not need to
rediscover positivity of D and L or form the larger unfactored norm.

Only the first two prisms' six roots and the last Q and B roots are required.
The last strict transmission test R_E>0 remains explicit. Thus the expression
has **eight constructed roots per axis**, and retains exactly the original
threshold relation on the stated domain. Removing an expression root is not
removing its physical-domain condition.

The new builder is
[exact_threshold_axis.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_threshold_axis.py). It leaves
all physical unknowns free, retains the nineteen named guard slots expected by
the existing binder, and exposes the composed comparison sign directly through
an export of compiled sign predicates. It introduces no artificial arithmetic
variable standing for the comparison and changes no frozen implementation.

## 4. Forward versus backward affine transfer

The coefficient P also has a geometric form. In coordinates tangent and normal
to the exit plane, set

\[
 T_g=3QL+VM,\qquad
 \ell=Q(qL-M)+V(3+G)L.
\]

Then P=A T_g-D ell. This is the cleared tangential displacement balance through
the interface. The backward affine threshold is

\[
 q_{\rm prev}=\frac{D(vE-uA)-3rXE}{rBE}.                  \tag{7}
\]

The denominator in (7) is positive. Comparing M/L with q_prev yields exactly
(2), with the same direction of inequality. Backward propagation therefore
preserves the comparison, but by itself has no fewer radicals and introduces
positive denominators involving B and E. The direct rule (6) is the chosen
reduction because it eliminates E instead of carrying its reciprocal backward.

## 5. Exact controls and bounded construction record

[structured_threshold_check.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/structured_threshold_check.py)
checks six free-polynomial identities, including (2), (3), (5) and (7), using
exact rational coefficients. It also checks (6) in 75 generic rational sign
controls, including eleven exact-zero outputs. These are scalar algebra
controls, not optical parameter points. The results are saved in
[structured_threshold_check.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/structured_threshold_check.json).

Exactly one bounded compilation is attempted by
[compile_structured_threshold.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/compile_structured_threshold.py),
using the existing structural sign compiler, a 500,000 arithmetic-node budget,
42-second internal limit and a 55-second external watchdog. Its outcome is
recorded in
[structured_threshold.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/structured_threshold.json).

The single attempt completed in 13.922 seconds. The
saved template (outside the public snapshot)
contains 119,223 reachable arithmetic nodes, 14,945 sign nodes and 9,861
polynomial atoms; its polynomial degree upper bound is 16,896. It occupies
1,177,406 compressed bytes and has SHA-256
`92601bfadbdfdb3c650ca671fa8dd6f8c05671372dfccf6a7c5fe3a8237c90fd`.

Compared with the previous prior-specialized structural template, this removes
forty polynomial atoms and lowers the degree bound from 17,408 to 16,896, while
increasing arithmetic nodes and compressed bytes somewhat. The eight-root
relation is therefore a proved algebraic reduction with a modest measured
representation benefit, not evidence of a large complexity improvement.
No successful inverse decision, practical universal runtime, or archived-case
recovery follows from this construction.
