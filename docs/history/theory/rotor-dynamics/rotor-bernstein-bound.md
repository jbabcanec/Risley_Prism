> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROTOR_BERNSTEIN_BOUND_2026_09_27.md)

# Preserving cancellation in a whole-speed rotor support

September 27, 2026. This is a nonoptical algebraic enclosure and necessary-cut
primitive. It does not establish reconstruction, optical contraction, or a new
wedge-angle guarantee. The existing conditional five-degree theorem remains
the broadest established inner inverse; the requested full18 endpoint remains
open.

## Why another enclosure is needed

The earlier rotor-cell checker bounds two components separately using a
first-derivative error. It preserves a common rotation but can still discard
cancellation between sample indices. The new
`risley_lattice/rotor_bernstein_2026_09_27.py` encloses the squared norm itself.
This is an application of rational Bernstein range bounding, with a direct
proof below. No novelty claim is made for Bernstein bounds.

For rows

\[
n_i(h)=R(-k_i\omega)(c_i,s_i),\qquad \omega=2\arctan h,
\]

and nonnegative exact weights, put
\(v(h)=\sum_i\lambda_i n_i(h)\). Combine equal sample indices first,
including exact cancellation. Let the resulting vector coefficients be
\(a_i=(x_i,y_i)\), ordered by increasing index. If their index span is \(D\),
then

\[
\|v(h)\|^2 = P(h)/(1+h^2)^D,\qquad \deg P\leq2D.
\]

Indeed, the cross term for \(m=k_j-k_i>0\) is

\[
2\left[(x_ix_j+y_iy_j)\cos(m\omega)
       +(x_iy_j-y_ix_j)\sin(m\omega)\right].
\]

Both trigonometric terms have numerator respectively the real and imaginary
parts of \((1+ih)^{2m}\), and denominator \((1+h^2)^m\). Multiplication
by the remaining positive denominator gives the exact rational polynomial.
Only relative indices occur, so translating every sample index leaves the
enclosure unchanged.

## Whole closed interval bound

On a leaf interval, transform both numerator and denominator into Bernstein
coefficients of the **same degree**. Denote these coefficients by \(p_j,q_j\).
When every \(q_j>0\),

\[
\frac{P(h)}{Q(h)}
=\sum_j \frac{q_j B_j(t)}{\sum_\ell q_\ell B_\ell(t)}\frac{p_j}{q_j}
\leq \max_j\frac{p_j}{q_j}.
\]

The displayed weights are nonnegative and sum to one, including at both
endpoints. Exact de Casteljau bisection produces a closed cover, with shared
endpoints retained. A leaf whose denominator coefficients fail the positivity
test uses the previously validated Lipschitz bound. The maximum of the leaf
bounds encloses the whole input interval. Taking its minimum with the original
whole-cell bound is therefore also valid.

Degree and rational-size caps return the original bound; they never authorize
an exclusion. Default limits are degree64, subdivision depth2, and16,384 bits.
The degree cap concerns the relative sample-index span; it is not a speed
resolution or a truncation of the true rotor function. Long-span supports may
receive only the old bound. No complexity or practical convergence guarantee
is claimed.

A separate scalar timing observation raised the cap to400 for two normals
at indices0 and199 over \([-1/10000,1/10000]\). The degree398 quotient was
enclosed in about11.9 seconds, with a squared bound about0.00158383 versus
the old0.00316808. This is one two-row calculation spanning the200-index grid,
not a full200-row or optical-graph benchmark. Its cost supports keeping explicit
resource caps rather than assuming long-span exact arithmetic is cheap.

If \(\|z\|^2\leq r^2\) and each original row obeys
\(n_i(h)\cdot z\leq b_i(p)\), Cauchy--Schwarz gives the necessary cut

\[
\sum_i\lambda_i b_i(p)\geq -\sqrt{r^2U}.
\]

An upward dyadic square root supplies \(\Gamma\), so the implemented lower
bound is \(-\Gamma\). The cut checker rebuilds the bound against the actual
rows, radius, interval and weights. Reported numerical bounds are not trusted.
RHS functions still require an independently justified relation to the graph.
Local source-cell and sign obligations remain those of the graph interface.

## Exact control showing material difference

For three adjacent indices with vector coefficients \((1,-2,1)\) on the
horizontal axis,

\[
\|v(h)\|^2=\frac{16h^4}{(1+h^2)^2}.
\]

On \([-1/100,1/100]\), the new enclosure equals the exact endpoint maximum
\(16/100020001\). The old bound is \(2/625\), a ratio of20,004.0002.
The norm itself improves by roughly141.4 times. This large factor belongs to
this cancellation control; it is not a measured optical-population improvement.

With all three RHS functions declared to be the same shared coefficient
\(p-2\), the cut is \(4p-8+\Gamma\geq0\). It narrows \(p\in[1,3]\)
to a lower bound within0.000101 of2 and excludes the entire cell
\(p\leq1.999\). The old support bound cannot exclude that cell. Seventeen
other shared coordinates remain present and unconstrained, and the compatible
zero-rotor value \(p=2\) is retained. This is an algebraic integration control,
not an optical hardware instance.

`experiments/rotor_bernstein_control_2026_09_27.py` passes2,418 checks:1,100
exact rational-point comparisons across100 random cells, polynomial identity
and enclosure checks, endpoint coverage, interior maxima, sign orientation,
common-index invariance, resource fallbacks, malformed or foreign certificates,
and the shared-cut control. Bounds improve strictly in74 of those100 synthetic
cells. Finite samples check the implementation; the whole-cell guarantee comes
from the identity and convex-combination proof, not sampling.

## Joint contraction without manually eliminating the shared nuisance variable

The separate integration control
`experiments/shared_rotor_lp_integration_2026_09_27.py` retains21 variables:
18 unknown shared coefficients and three sample RHS variables. Its equations
are

\[
b_0=p+t-2,\quad b_1=p-2,\quad b_2=p-t-2,
\]

with \(p\in[1,3]\), \(t\in[-1,1]\), and \(b_j\in[-2,2]\).
It supplies the new rotor inequality as \(b_0+2b_1+b_2+\Gamma\geq0\),
without replacing it by its manually simplified expression in \(p\).

Natural interval propagation reaches a fixed point with the full original
\(p\) interval, even after adding that cut. The LP without a rotor cut also
leaves it unchanged. Combining the old rotor cut with the independently
verified LP gives a shared lower bound about1.985857864376269. Combining the
new rotor cut with that same LP gives about1.999900009999. The latter excludes
the entire \(p\leq1.999\) cell by an exact residual-corrected negative upper
bound on the zero objective; the former does not exclude it.

All14 controls pass, including zero-budget preservation and absence of a
call-local cut on a later uncut call. The report includes actual LP witnesses
and exact bounds; these displayed decimals are summaries only. This is evidence
that the three components work together on a correlated algebraic network.
It is still not a test of optical hardware recovery or speed-cell selection
from an observed record.

## Research connection

Garloff, Schabert and Smith, *Bounds on the Range of Multivariate Rational
Functions*, PAMM (2012), DOI
[10.1002/pamm.201210313](https://doi.org/10.1002/pamm.201210313), explicitly studies
Bernstein expansions for rational-function range bounds over boxes. The
Crossref-deposited publisher abstract and bibliographic record were checked
September27; its full text was not used as a proof source here. The argument
needed by this implementation is proved completely above. This reference
suggests a useful established line of work rather than evidence of full18
recovery.
