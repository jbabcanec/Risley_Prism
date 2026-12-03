# Existence at a specified workpiece tolerance

For 200 timed screen positions \(y_k\) on the ideal \(k/20\) clock, let \(P\) be the original eighteen-coordinate prior with strict transmission and physical traversal at each sample. The question is whether there is a \(\theta\in P\) such that

\[
E(\theta;y)=\max_{k,j}|F_{kj}(\theta)-y_{kj}|\le\epsilon .
\]

One certified parameter vector answers YES. A proof that every prior point fails answers NO. The optical parameter error, rank and number of explanations have no part in either test.

## Three ways to close the existence question

1. A numerical fit supplies a candidate. Rationalize the algebraic rotor, tilt, glass and geometry coordinates, check the native prior, trace the physical transmitted branch and enclose every output. If all lower physical guards are positive and every output enclosure is inside its measurement interval, return that scanner. For positive residual slack an arbitrarily fine rational approximation and sufficient arithmetic precision preserve the verdict.
2. An exact construction can certify equality at the noise boundary. The flat and rotating constructions below include exact fits of rational nonconstant records at \(\epsilon=0\).
3. A support inequality valid over the complete physical prior can rule out all possible fits at once. Two directly evaluated inequalities appear below. A candidate with excess residual and a failed local search give no global lower bound. [Executable constructive and exclusion tests](impossibility_checks.py)

### When a complete search will succeed

The existing physical compactification identifies \(W=\overline P\), gives a continuous extension \(\bar F\), and proves the weak closure equals the closure of strictly physical systems inside the prior interior. Thus

\[
e_*=\min_{\theta\in W}\|\bar F(\theta)-y\|_\infty
    =\inf_{\theta\in P}E(\theta;y).
\]

If \(\epsilon>e_*\), some strictly physical point has \(E<\epsilon\). In the chart its strict inequalities persist on a neighborhood. The relatively open prior has dense rational points, so a rational physical point with strictly positive residual slack exists. One can dovetail candidate evaluation and outward precision on a dense sequence, stopping at the first YES. Dovetailing matters because an exceptional point on a critical or active residual surface might never be resolved by intervals. The theorem promises termination for strictly positive slack, without a uniform useful search budget.

One can reduce the theoretical enumeration from eighteen to fourteen dimensions. At a fixed optical chart point the screen coordinates, as well as the internal and subsequent external traversal inequalities, are affine in \((b_x,b_y,g,d)\). Search the optical chart densely, checking its direction guards. At each optical candidate use the finite system of linear inequalities for the shared geometry. A practical inner solve maximizes common positive slack. For a rigorous terminating variant bracket all affine coefficients at successively higher precisions, use the known geometry box to charge each coefficient error against the appropriate row, and solve these inward-tightened rational linear inequalities exactly. With strict slack a nearby rational optical point and rational geometry remain feasible after sufficiently tight coefficient enclosures. A checked full trace of the harvested point is the deliverable. This theoretical fallback has high cost; the record-driven proposal generators avoid this enumeration on their successful runs. [Affine geometry reduction](../theory/reduced_algebraic_inverse_addendum.md)

For \(\epsilon<e_*\) there is a strictly positive global separation. Verified global lower bounds or the existing exact feasibility decision can prove NO. At \(\epsilon=e_*\), existence depends on whether at least one minimizer is strictly physical. A nonphysical minimizer on a critical surface does not suffice. Exact sign and feasibility elimination covers those endpoint cases in principle. Approximation alone can converge to exactly the requested allowance on either side of the existence decision. [Physical compactification](../theory/global_boundary_compactification.md) · [Exact finite decision](../theory/global_inverse_completeness.md)

## A rational scanner for an entire square of near-constant workpieces

Intersect the 200 measurement intervals separately on each transverse axis. If both intersections meet \([-116,116]\), take a rational \(p\) in their product nearest the origin coordinatewise. The following construction maps every rational \(p\) in this square to an exact, strictly physical scanner with \(F_k=p\) for all \(k\).

Choose three parallel-sided prisms, \(g=15,\ d=200\), and let \(t_i\) be \(p_i/242\) clipped to \([-23/50,23/50]\). These rational launch slopes are inside \(\pm25^\circ\). Set

\[
s=t_x^2+t_y^2,\qquad n=1+12/(24+25s),\qquad k=(36+35s)/(24+25s).
\]

Then \(k^2=n^2+(n^2-1)s\), with \(1.3<n\le1.5\) and \(7/5<k\le3/2\). Use index \(n\) in all prisms. Refraction at each flat exit restores the incident air direction. The glass transverse slope is \(t/k\), so the total transverse displacement is \(Gt\), where \(G=236+9/k\). Set \(b=p-Gt\). For unclipped coordinates the offset magnitude is below \(0.2\), since \(242\le G<242+3/7\). For clipped coordinates within the stated square it is less than 5, since \(116-242(23/50)<5\). All three glass crossings and positive air gaps are traversed in the physical order. This yields a rational witness even for zero tolerance and non-dyadic screen positions. The implementation also accepts any larger intersection for which the same construction actually fits the native source bounds.

## A nonconstant exact inverse on centered circles

Suppose the observed complex screen positions are \(y_k=R e^{i\phi}\lambda^k\), allowing a signed amplitude \(R\). Consider the class where \(0<|R|\le52\) is rational, the signed initial direction has rational half-angle tangent \(p=\tan(\phi/2)\) with \(|p|\le3/20\), and the spin step has rational half-angle tangent \(v\) with \(|v|\le3/5\). These angle ranges fit the native phase and speed priors. From the first spot obtain \(|R|=\sqrt{x_0^2+y_0^2}\), choose its sign matching the horizontal coordinate, and read \(p\) from the normalized first direction. For a finite nonreversing step, its half-angle tangent is

\[
v=\frac{x_0 y_1-y_0 x_1}{|R|^2+x_0x_1+y_0y_1}.
\]

Place the source on axis, flatten the first two wedges, and choose the last glass \(n=9/5\). Set

\[
\tau=R/400,\qquad d=200(1-\tau^2),\qquad
r_3=\frac{2\tau}{(n-1)+(n+1)\tau^2}.
\]

The last air unit direction has signed transverse component \(B=2\tau/(1+\tau^2)\) and axial component \(Z=(1-\tau^2)/(1+\tau^2)\). Indeed \(B=r_3(n-Z)\) is tangential momentum continuity for axial entrance. For \(|\tau|\le0.13\) this formula gives \(|r_3|<0.31<\tan18^\circ\), \(Z>0\), and \(Z-r_3B>0\). The last exit hits the axis at its vertex; the screen radius is exactly \(dB/Z=R\). Earlier parallel faces preserve the axial ray. The spin chart \(v\) and phase chart \(p\) rotate that spot through all 200 samples. The verifier independently computes \(Z=(r_3^2n+\sqrt{1-r_3^2(n^2-1)})/(1+r_3^2)\) when the radical is a rational square and checks every predicted component against the error strips. It also accepts compatible perturbed records if the first two readings produce an admissible proposal. No detector completeness is claimed for arbitrary positive-noise circular data.

## A full-prior infeasibility test using the initial orientation

At the zeroth sample the signed wedge slopes point within \(18^\circ\) of the horizontal axis or its negative. Write \((X_j,Y_j,Z_j)\) for the external unit directions after each prism, \(j=1,2,3\), and index 0 for incidence. Let \(H_j=\sqrt{n_j^2-X_{j-1}^2-Y_{j-1}^2}>83/100\) be the axial glass momentum. The vector Snell identity gives a transverse kick of norm \(<K=93/200\) at any stage: its size is at most \(\sqrt{n_j^2-1}\sin18^\circ\). At the zeroth sample the vertical kick is at most \(K\sin18^\circ<29/200\). Since \(\tan25^\circ<47/100\), the incident direction has each transverse component bounded by \(43/100\) and \(Z_0>4/5\). It follows that

\[
 |Y_1|<23/40,\quad |Y_2|<18/25,\quad |Y_3|<173/200 .
\]

Fix \(a=7/4\) and let \(e\in\{-1,1\}\) have the sign of the final \(X_3\), with either choice at zero. Then \(eX_3\ge0,\ eX_2\ge-K,\ eX_1\ge-2K\). In any external segment with \(eX\ge0\), \(|Y|-aeX\le aZ\): the vertical bound \(173/200<a/\sqrt{1+a^2}\) implies \(|Y|\le a\sqrt{X^2+Z^2}\le a(eX+Z)\). In stage 2 with \(eX_2<0\), one has \(|X_2|\le K\), hence \(Z_2>1/2\) by the bound on \(|Y_2|\). For stage 1 in either direction \(Z_1>1/5\). This follows from the previously proved \(Z_j\ge\sqrt{\nu+Z_{j-1}^2}-\sqrt{\nu}\) and \(\nu=n_j^2-1<(3/2)^2\).

For either vertical sign \(\sigma\), bound \((\sigma Y-a eX)\) divided by the axial momentum in each segment. Each prism block has one glass and one air segment, of nonnegative axial lengths summing to \(3+\ell\). Its combined contribution is at most \(3+\ell\) times the larger of its two slope bounds. With \(y_0=43/100,\ y_1=23/40,\ y_2=18/25,\ h=83/100\), valid bounds are

\[
\begin{split}
B_1&=\max\{(1+a)y_0/h,\ (y_1+2aK)/(1/5)\},\\
B_2&=\max\{(y_1+2aK)/h,\ a,\ (y_2+aK)/(1/2)\},\\
B_3&=\max\{(y_2+aK)/h,\ a\}.
\end{split}
\]

Take \(\sigma\) equal to the sign of the final vertical screen coordinate, use \(eF_x\le |F_x|\), and add source, first air flight, and the three prism blocks. Every physical system satisfies

\[
 |F_y(0)|-a|F_x(0)| <
 C=(1+a)(5+6(47/100))+18 B_1+18 B_2+203 B_3
   =1348889/2075 .
\]

Therefore the measured support \(|y_{0,y}|-\epsilon-a(|y_{0,x}|+\epsilon)>C\) is a global NO. For example, a first reading of \((0,700)\) rules out every scanner even with component error 1. This certificate uses only one reading and concerns unusually large vertical scans.

There is also a coarser reach bound at every timestamp. The same axial recurrence gives \(Z_1>1/5,\ Z_2>1/76,\ Z_3>1/17500\), using \(z^2+3z<z_{\rm prev}^2\) at the latter two proposed floors. The initial position norm is less than 13; the internal slopes have norm below \(100/83\). The lengths of the three glass/air blocks are at most \(18,18,203\). Hence \(\|F_k\|_2<13+18(5)+18(76)+203(17500)=3553971\) for every physical scanner. A hard-error square disjoint from this disk certifies NO directly. The large radius reflects the weakness of the uniform axial lower bounds. [Original weak-domain axial theorem](../theory/global_boundary_compactification.md) · [Positive kick bounds](../global_2026_11_18/positive_radius.md)

The standard-library replay checks the trigonometric bounds with outward rational enclosures, verifies the displayed numerical inequalities, and exercises exact flat and spinning fits with positive and negative controls.

~~~powershell
python -S -B research/full18/feasibility_2026_11_18/impossibility_replay.py
~~~
