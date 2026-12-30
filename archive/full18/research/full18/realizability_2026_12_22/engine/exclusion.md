# Necessary conditions across the full scanner prior

[exclude.py](exclude.py) can reject a workpiece before any parameter search.
The tests hold for every allowed scanner with all eighteen settings free.
A pass leaves feasibility open. No inference uses a distribution of
settings or requires physical clearance between exposures. The timing rules
are those of [the feasibility note](../Wedge_Solvability.tex).

To reproduce the numerical inequalities and structural tests from this
directory run the following command.

~~~powershell
python -S -B test_exclude.py -v
~~~

For supplied times we compare actual time differences, including for
negative and repeated times. Two rows at one time must have intersecting
coordinate bands. Intersect each group by comparing the extrema in each
coordinate, then for later necessary tests keep just one row per time.
For latent times a zero deadline precludes two distinct exposure instants.
The other exclusion rules are proved below.

## 1. Spatial bounds

Write \(q_j\) for the outgoing transverse ray momentum after stage \(j\)
and \(z_j=\sqrt{1-|q_j|^2}\). Use \(j=0\) before the stack. The nominal
lengths \(L_j\) of the three blocks are \(3+g,3+g,3+d\), bounded by
\(18,18,203\). Each is the sum of two positive axial travel lengths.

For December use the [uniform kick inequalities](../../positive_majorant_2026_12_13/README.md)
with slope magnitude \(U=.325\), maximum index \(N=1.55\), and
\[
 Q=(.05,.238,.445,.6935),\quad Z=(.998,.971,.895,.720),\quad
 K=(1.051,1.157,1.390).
\]
Here \(|q_j|\le Q_j,\ z_j\ge Z_j\), and the scalar Snell kick at stage
\(j\) is bounded by \(K_j(n_j-1)\). The checker repeats the proof
inequalities. In detail, for \(q=Q_{j-1}\) and \(k=K_j\) verify
\[
 2k(\sqrt{n^2-q^2}-Uq)>n+1+(1+U^2)k^2(n-1)
\]
at \(n=1,N\). Concavity proves it throughout. Substitution of
\(k(n-1)\) in the kick quadratic places it between the roots for \(n>1\).
At \(n=1\) the kick vanishes. The lower bound on axial momentum before
the kick exceeds \(k(N-1)\), and \(q+Uk(N-1)<Q_j\). These estimates
propagate the forward branch, including
\(|q_j-q_0|\le Q_j-Q_0\).

The entry position has norm at most \(7.4\). A slope in either part of
block \(j\) has norm at most \(Q_j/Z_j\). Hence every physical hit has
radius below \(7.4+\sum_j L_j Q_j/Z_j\le217\) mm.

There is also a stronger bound on the separation of two hits. During
block \(j\), write a slope as \(q'/h\), with
\(q'\in\{q_{j-1},q_j\}\) and \(Z_j\le h\le N\). Its distance to the
common vector \((1/Z_j+1/N)q_0/2\) is at most
\[
       (Q_j-Q_0)/Z_j + Q_0(1/Z_j-1/N)/2 .
\]
Subtract the fixed entry position and the sum of these three common
vectors weighted by \(L_j\). The residual lies in a disk of radius the
sum of the three bounds weighted by \(L_j\). Twice that radius is
**less than 395 mm**. Test pairs selected by coordinate and diagonal
extrema. Any violating pair suffices.

For October near-grazing rays make the December derivative argument
inapplicable. A deliberately loose radial bound still exists. The incident
slope has norm less than \(3/4\) using \(\tan t\le t/(1-t^2/2)\)
for \(0\le t\le25\pi/180\), so \(z_0\ge.8\) and entry radius is below
12. Put \(\nu=n^2-1\). On a physical ray the smaller kick root is
at most \(\sqrt{\nu}\) by the product of roots. Thus
\[
 z_j\ge\sqrt{z_{j-1}^2+\nu}-\sqrt{\nu}
     \ge\sqrt{z_{j-1}^2+1.5^2}-1.5.
\]
Induction gives lower bounds \(.2,.013,.000056\). The entry bound plus
\(\sum_j L_j/Z_j\) is below 4,000,000 native units. Only the time
contract, repeated-row and absolute radius checks apply in October.

## 2. Uniform temporal derivatives for December

Represent the spot as one complex number. Its analytic extension on all
three phase circles has Fourier coefficients \(F_a\), \(a\in\mathbb Z^3\).
Sections 1–3 of the [positive majorant proof](../../positive_majorant_2026_12_13/README.md)
give a series \(M\) with nonnegative coefficients \(M_a\ge |F_a|\).
The analytic extension follows the exact tilted ray at physical
orientations, and uses the same algebraic expression if an intermediate
flight length becomes negative between readings. Only the sampled values
must be physical.

For \(j\) even define
\[
 C_j=\max_{\sigma\in\{-1,1\}^3}
   j!\,[s^j]\,M(e^{\sigma_1s},e^{\sigma_2s},e^{\sigma_3s})
 = \max_{\sigma}\sum_a M_a (a\cdot\sigma)^j .
\]
All operations here converge near zero. The positive evaluation at
\(s=0\) has strict root and denominator guards. Continuity gives a
neighborhood on each of the finitely many rays. These exponential
moments dominate every differentiated sum. For any normalized speed
vector \(v\in[-1,1]^3\), convexity of the even power gives
\(\sum_a M_a |a\cdot v|^j\le C_j\), by expressing \(v\) as a convex
combination of corners. Opposite corners have equal even moments.
For odd \(j\), Cauchy–Schwarz bounds this sum by
\(\sqrt{C_{j-1}C_{j+1}}\). The actual speed bound is 3.5 turns/second and
\(2\pi\cdot3.5<22\). Therefore multiply each bound by \(22^j\) to bound
\(\sup_t |F^{(j)}(t)|\). Cancellations or collisions of motor frequencies
are immaterial.

The checker [test_exclude.py](test_exclude.py) computes ordinary series
coefficients through order 24 using integer intervals at scale \(10^{60}\).
It substitutes \(Ue^{\pm\sigma_i s}\) in the positive recursions of the
linked proof, using the exact product \(U^2\) within a rotor. Multiplication
is convolution. Division solves \(b c=a\) in increasing order, and roots
solve \(c^2=a\) using the positive constant term. Every operation rounds
both ends outwards, including the initial square root by integer square
root. The stored array is compared with the recomputed integers. In
particular, for the entire December prior,
\[
       |F'(t)|\le7747\ {\rm mm/s},\qquad
       |F''(t)|\le269017\ {\rm mm/s^2}.
\]
Write \(D_j\) for the corresponding integer bounds at all orders.

## 3. Supplied timestamps

On a uniform clock of step \(h\), a forward difference of order \(k\)
is the integral of \(F^{(k)}\) over a \(k\)-cube of side \(h\), evaluated
at the start time plus the sum of the integration variables. Its norm
is at most \(D_k h^k\). A coordinate allowance \(r\) grows to
\(2^k r\). Test through order 24.

On an irregular clock propagate \(k!\) times the Newton divided
differences, taking adjacent differences of the previous array and
multiplying by \(k/(t_{i+k}-t_i)\). For errors replace subtraction
by addition. The resulting true vector has norm at most \(D_k\).
Indeed project onto its unit direction and use the scalar divided
difference mean value theorem. The implementation caps this pass at
order six for cost. With minimum spacing \(h_0\) and center diameter
bounded by the bounding rectangle diagonal \(B\), normalized center
differences are also at most \(2^{k-1}B/h_0^k\) by the same recurrence.
If this already lies below \(D_k\), testing order \(k\) cannot reject.

## 4. Unknown times and a finite deadline

For every order, a pair with minimum separation \(d\) requires at least
\(d/D_1\) seconds. For an unordered record, select occupied square cells of
side \(h\) greedily with no two selected cells equal or adjacent, including
diagonal adjacency. Any two selected centers have a coordinate separation
of at least \(h\). After coordinate error \(r\), a path through \(J\)
such cells has length at least \((J-1)(h-2r)\) for \(h>2r\), in any
order. Test at most 18 dyadic scales. A scalar key for the cells may
discard extra candidates on collision, which can only weaken the bound.

For an ordered record, sum adjacent minimum travel times. For each
consecutive triple one also has a curvature constraint. The true middle
spot has distance at most \(D_2 T^2/8\) to the segment through its
neighbors, where \(T\) is the elapsed time across the triple. This is
the linear interpolation error on the time interval, projected onto the
error direction. The observed distance to the segment can decrease by at
most \(2\sqrt2 r\), allowing both the middle spot and its interpolant to
move. A prefix recursion chooses the best sum of these lower bounds
over subpaths with disjoint time interiors.

Another duration bound uses alternating excursions in either coordinate.
Retain a subsequence of turning points. If \(k+1\) of them alternate above
and below two levels separated by \(\delta>0\) after error, their first
and last times must span
\[
                T^k \ge k!\,\delta\,4^{k-1}/D_k .
\]
To see this, subtract the level midpoint. The degree-at-most-\(k\)
interpolating polynomial \(P\) alternates at magnitudes at least
\(\delta/2\). Its leading coefficient has magnitude at least
\((\delta/2)2^{2k-1}/T^k\). Otherwise the rescaled degree-\(k\)
Chebyshev polynomial with the same leading coefficient has norm less
than \(\delta/2\) on that interval. Subtracting it leaves a polynomial
of degree at most \(k-1\) with \(k\) sign changes, impossible. The scalar
divided difference theorem bounds the leading coefficient by \(D_k/k!\).
Maximize a sum over disjoint spans by prefix recursion, independently
for each coordinate, and use the largest of the resulting lower bounds.
This proof permits any increasing times within each span.

## 5. Arithmetic, cost and replay

Rounding an observed center down to a multiple of \(10^{-12}\) native
units and rounding its allowance up plus one such unit preserves every
possible fit. For a displacement vector \((x,y)\) with coordinate
allowance \(r\) the squared norm is at least
\((|x|-r)_+^2+(|y|-r)_+^2\). All norm comparisons use this expression
or conservative integer bounds. Lower duration estimates in picoseconds
use integer square roots or a downward integer power test. Ties are
checked on the original fractions. A negative certificate is obtained
by deterministic recomputation. An inconclusive answer carries no
evidence either way.

For fixed derivative order and scale count, these checks use linear
storage and linear work apart from sorting supplied times. The packing
routine uses expected constant-time set operations. Sorting costs
\(O(m\log m)\) comparisons in general. Rational bit costs depend on
the encoded numbers. The divided-difference windows have bounded size.
The Taylor proof is separate from the per-record path and only the
certified constants are used during search.
