> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLASS_SOURCE_PROJECTION_INDEPENDENT_AUDIT_V23_2026_09_27.md)

# Independent audit of the finite glass/source projection obstruction

The author note, control and PASS51 report were read independently. No defect
was found. The audit uses a different all-order formal recurrence, exact
unrelated polynomial-node controls, and read-only source/report bindings.
It performs no numerical optical or physical-rotor calculation, constructs
no observations, and runs no author program or source compiler.

## 1. Independent formal proof

The original normal-incidence source factor is

    K=(1+z)*r/[r+(1+t)*z],
    r²=1−z*(2*t+t²), r(0)=1,

where t=n−1 is a formal contrast and z=x/(1−x). It is not a measurement
at n=1. Eliminating r gives the following equation for w=K−1:

    [1−z*(1+t)²]*w²−2*z*w−z²*(2*t+t²)=0.             (A)

Over the rational function field in z the branch w(0)=0 has a unique
formal solution, because the derivative with respect to w at t=0 is −2z.
For the physical node z=0 the original formula gives K=1 identically;
the polynomial coefficients below extend to that node without division.

Write w=sum_(j>=1) p_j(z)*t^j. Equation(A) gives

    2*z*p_j=(1−z)*sum_(a+b=j) p_a*p_b
          −2*z*sum_(a+b=j−1) p_a*p_b
          −z*sum_(a+b=j−2) p_a*p_b
          −z²*(2*1_(j=1)+1_(j=2)),                  (B)

where a,b are positive. First p_1=−z. Inductively each numerator is
divisible by z², so every p_j is a polynomial divisible by z. Its degree
is at most j. If l_j is its degree-j coefficient, then l_1=−1 and

    2*l_j+sum_(a+b=j) l_a*l_b=0, j>=2.

Therefore 1+sum l_j*u^j is the formal root sqrt(1−2u). Its coefficients
are the nonzero binomial coefficients stated in the author note. This
establishes the exact degree and leading coefficient at **all orders**;
the finite control through order12 is supplementary, not the proof.
This derivation does not use the author's divisibility argument at z=−1.

The resulting first-m polynomial evaluation matrix is a triangular change
of the Vandermonde matrix. Thus its determinant is the product of leading
coefficients times the ordered Vandermonde product. Repeated nodes factor
through their class-incidence matrix, giving exactly the claimed kernel
and dimension M−m. The zero node is retained. Opposite signed sines have
equal squares; source cancellation there is correctly allowed.

## 2. Analytic and fixed-weight quantifiers

For each fixed finite node list, the positive root and denominator are
analytic on a connected interval containing n=1 and the proposed open
glass interval. Every intermediate index between1 and a transmitted n
also satisfies n²*x<1. Hence an identity holding on the open glass interval
continues to n=1, where (A),(B) apply. No native calibration at n=1, complex
optical continuation, or evaluated derivative is assumed.

The equivalence with source independence requires the weights to remain
fixed as both source and glass vary over their stated intervals. It is
valid even if one first selects those weights using a fixed formal record,
provided the asserted cancellation is then an identity on the entire
candidate glass/source fiber with those selected weights unchanged.

In contrast, the nonlinear map y -> lambda(y) dot y may change its weights
as the physical record changes. The theorem does not address that map's
source derivative, which also contains derivatives of lambda. Likewise
candidate-dependent cofactors and moving Gram columns are outside the
fixed-weight premise. The author's wording correctly preserves these
exceptions. A generic two-function control explicitly demonstrates the
difference between fixed and moving annihilators.

The theorem rules out a universal nonzero fixed projector by exhibiting a
retained native stratum. It does not claim an all-active obstruction, a
physical inverse ambiguity, a uniform noisy rank bound, or full18 recovery.
Arbitrary extra restrictions on glass or source may invalidate its open
interval premises and must not be silently ignored.

## 3. Original clock and leakage scope

The native-clock example uses exactly t_k=k/20 and N3=1/80, so the phase
is pi*k/800. All200 coefficients are distinct and lie in[0,1/4). Strict
monotonicity of sine-squared and cosine-squared on this angular interval
gives200 distinct classes on each axis for every nonzero allowed amplitude.
The zero Y node causes no exception to the determinant proof. The two
sources are independent, so the two axes must each annihilate separately.

The rational sine envelope sin(7 degrees)<11/90 and the outward glass
bound n<1801/1000 prove transmission analytically. The two upstream wedges
are explicitly zero, retained in the native prior. The argument does not
evaluate any of these rotor angles or outputs. It does not transfer an
ideal-clock identity silently to rounded timestamps.

For the leakage inequality, beta=arcsin(ns)−arcsin(s) lies in[0,pi/2),
and rationalization gives

    beta'=(n²−1)/[(n*c+R)*R*c]>=n−1.

Consequently tan(beta)>=beta>=(n−1)s. The displayed derivative of K with
respect to x=s² is the sum of two nonnegative terms, each at least
(n−1)/2. The limit at zero is n−1, so integration covers zero endpoints
as well. This proves the author's two-row bound.

Multiplication by |Delta P| is a bound on the change due to that source
perturbation with the other arguments fixed. It is not a lower bound for
the total row difference or a jointly compensated physical parameter
change. The distance contribution can oppose the source contribution.
Coincident squares, zero amplitude and zero source perturbation correctly
give a zero lower bound.

## 4. Evidence and verdict

The independent control constructs the series from (A), rather than calling
or copying the author's root-series program. It checks twelve orders,
Vandermonde determinants, a different tied-node kernel including zero,
two independent axis blocks, fixed versus moving weight examples, the
free-algebra original coefficient identity, and exact clock/prior scalars.
Every author source binding is replayed. Author numerical optical and
rotor counters are verified to be exact integer zero.

The result is sound in its stated scope. It supports retaining shared
hardware-dependent source columns, but supplies neither useful finite-noise
conditioning nor observed-data confinement. Frozen files and author files
were not modified.
