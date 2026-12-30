# Strictly feasible rational drawings can require exponentially many turns

Research draft, 22 December 2026. This strengthens [the nonattainment argument](closure.md) to a statement about finite encodings. It uses the coupled December hardware box, an unknown translation, a continuous window, arbitrary real constant rates and **at most two active wedges**. It gives a lower bound on necessary physical advances. It does not give a time lower bound for symbolic decision.

## Result

There is a fixed positive rational tolerance \(e\), a fixed integer \(K\), and a bounded sequence of planar targets \(P_j\) with at most \(K\) points and dyadic rational coordinates, such that

1. Their total ordinary binary description length is \(O(j)\).
2. Each has a strictly valid design of two-sided error **strictly less** than \(e\).
3. Every design of error at most \(e\) with at most two active wedges has total advance norm greater than \(2^j\) turns for all sufficiently large \(j\).

A polynomial cutoff in the bit length of the drawing therefore cannot suffice. Since the rates are bounded, the required physical durations also grow exponentially. Storing the advances in binary or using a different mathematical representation is compatible with this result. The construction is existential. It does not identify a small worst-case drawing, quantify typical performance, apply to a third allowed active wedge or rule out a fast exact decision.

The proof first obtains a quantitative form of nonattainment. For one fixed real-coordinate drawing \(P\), the best error achievable with advance norm at most \(B\) lies between

\[
                 e+c B^{-a}\quad\hbox{and}\quad e+C/B
\]

for all sufficiently large \(B\), with finite positive constants independent of \(B\). Use an infimum for the best error. The lower bound allows weak travel. The upper bound uses strict travel. We use no transcendence hypothesis.

## 1. Uniform support geometry

Use [Sections 5.1 through 5.3](closure.md) with any **fixed** number \(r\) of positive directions in a short closed angle interval \(I\) of positive length strictly inside the stated cluster. Include their negatives. For each tuple maximize the sum of the \(r\) widths with independent weakly feasible phases and common hardware. Those estimates are independent of the number of directions. The trial gives the same lower bound for the mean width, and the difference between any two widths is controlled by the diameter times the angular separation. The derivative and travel arguments then apply to each selected pair.

Write \(\theta\) for the static data without starting phases, rates and translation. For each slot placement, \(F_\theta\) is the analytic continuation of the spot map to the two-torus, \(J_\theta\) its phase Jacobian and \(f_\theta=\det J_\theta\). All derivatives used below are uniformly bounded by compactness and the angular margins. Both active slots are genuine at every maximizer. The selected phases have strict travel and nonzero second Jacobian column. The band of relative phase angles from \(-\pi/2\) through \(\pi/2\) is strictly valid throughout and its image \(S\) has interior. Let the selected spots be \(X_i^\pm\) for normals \(n_i\).

The compact set of maximizing tuples gives uniform versions of these statements. Indeed the maximum of a continuous objective over the same compact set of weak settings and independent phases is continuous in the normals. The maximizing graph is closed. A uniform open phase neighborhood of each selected phase has strict guards, and the second column there is bounded away from zero. The same holds for tuples whose objective deficit is sufficiently small. The bands themselves depend continuously on the settings in the Hausdorff metric.

There is a number \(d>0\) such that **no** translated critical image of **any** hardware covers any of these bands' spot images within \(d\). Here the critical image is the image of all phases with \(f_\theta=0\), using the analytic extension even for physically invalid rays. Otherwise take convergent subsequences of maximizing tuples and alternate hardware. Translations stay bounded because all spots do. Every point of the limiting band image would belong to the translated limiting critical image by compactness of the phase torus. The latter has area zero by the critical-square argument in [Section 5.4](closure.md), whereas the former has interior.

Fix a rational \(0<e<d/4\). A band image has an \(e/2\)-net of points in it of uniformly bounded cardinality, by covering a fixed bounding square with small cells. Let \(P\) consist of such a net and the paired external points \(X_i^\pm\pm e n_i\). The band image has Hausdorff error \(e\). Smaller error contradicts maximality of the summed widths. Advancing one phase \(N\) turns while sweeping the relative phase linearly through the band samples it to distance \(O(1/N)\). For any desired progress one can match the first phase exactly within \(1/N\) in progress, including at an endpoint. The uniform Lipschitz bound for the spot map gives the asserted upper bound.

## 2. Any near solution has near critical contacts and a noncritical visit

Suppose a finite weakly valid line fits these data at \(e+\delta\). Its hits on the external disks give paired widths at least the selected paired widths minus \(2\delta\) each. Thus their sum is within \(2r\delta\) of the unrestricted maximum. For small \(\delta\) we are in the uniform strict neighborhoods above. The deficit of any one signed support relative to the best phase on this **same** hardware is at most \(2r\delta\), since that one phase could be independently replaced in the auxiliary maximum.

At a positive hit phase \(z_i\), a step of length \(\sqrt\delta\) in the unit direction of the support gradient is admissible in that auxiliary problem. Taylor's inequality and the deficit bound give
\[
 \|n_i^{\mathsf T}J_\theta(z_i)\|\le C_r\sqrt\delta.
\]
Thus \(|f_\theta(z_i)|\le C_r\sqrt\delta\), and \(n_i\) is within \(C_r\sqrt\delta\) of one of the two unit normals to the second column. The latter column has norm at least a fixed \(b>0\).

At some other visited phase \(z\) we must have \(|f_\theta(z)|\ge b_0>0\), uniformly for all small \(\delta\). If this failed along a sequence with \(\delta\to0\), take limits as in Section 1. Every point of the limiting band image would lie within \(3e/2\) of a translated critical image, using the net and then a line hit. This contradicts \(3e/2<d\). A stationary motion cannot have both properties when \(\delta\) is sufficiently small.

## 3. A finite derivative bound for long lines

Parametrize the phase line by length \(s\) in radians. Its direction \(v\) has unit norm. Absorb \(2\pi\) into the constants so the length is at most \(2\pi B\) when the total advance norm in turns is at most \(B\ge1\). At a phase \(z\) use the directional derivatives
\[
        f,\ D_v f,\ \ldots,\ D_v^m f .
\]

There is a common finite \(m\ge1\) such that vanishing of this list forces \(f\) to vanish along the entire extended line. Here is an algebraic proof. Use sine and cosine coordinates, the static variables, direction coordinates and auxiliary variables for all the positive radicals and reciprocal denominators in the analytic ray map. Rotation differentiation acts polynomially on each circle pair with coefficients \(v_j\). Differentiating a radical uses its reciprocal and the differentiated radicand. Differentiating a reciprocal uses its square and the differentiated denominator. Thus the entire triangular construction is closed under polynomial differentiation along the flow on this finite lifted graph. In particular \(f\) and its iterated directional derivatives are represented by polynomials there. The ascending chain of ideals generated by initial segments stabilizes by the polynomial basis theorem. Vanishing of a finite list therefore implies vanishing of every derivative. Real analyticity along the line proves the assertion. Take the maximum over the finite slot placements. The bound \(m\) depends on the optical model alone, independently of \(r\).

Let \(Z\) be the common zero set of this list in the compact domain of static hardware, phase circle coordinates and unit directions. A trajectory that attains \(|f|\ge b_0\) must stay at state-space distance at least \(c/B\) from \(Z\) at **every** time. Otherwise compare at that time with a nearby state in \(Z\). For parameter displacements up to \(2\pi B\), differences of circle coordinates are bounded by their initial differences plus that length times the difference of directions. Uniform Lipschitz continuity would make \(|f|<b_0\) on the whole segment. This uses the analytic continuation, so no travel condition is needed on the comparison line.

Consequently at every visited state
\[
           \max_{0\le j\le m}|D_v^j f|\ge c_1 B^{-a_1}=\lambda .
\]
For clarity, the minimum of the left side on states at distance at least \(t\) from \(Z\) is a positive semialgebraic function of small positive \(t\). If \(Z\) is empty there is a positive constant bound. Otherwise real projection gives the graph of this minimum. A nonzero polynomial vanishes on the graph, since a sign cell of a finite polynomial description with all signs strict is open and cannot belong to a graph. Take the product of the nonzero polynomials in the description and remove powers of the value variable. The constant term in that variable is now a nonzero polynomial in \(t\). For a bounded positive root its magnitude bounds the root below up to a constant, by moving the positive powers to the other side. For sufficiently small \(t\) this gives a positive constant times an integer power of \(t\), as required.

## 4. Counting possible normals without counting windings

Put \(\eta=\sqrt\delta\). The following constants may depend on the fixed \(r\). Cover the compact initial state space of \((\theta,z_0,v)\) with cells of diameter at most \(\eta/B\), using at most \(C(B/\eta)^D\) cells for a fixed ambient dimension \(D\). Translation disappears from the support conditions. Choose a **representative actual near solution** in each occupied cell if one exists, extending its phase line analytically to \([0,2\pi B]\). Its noncritical visit makes the derivative bound valid on this entire interval. At equal parameter lengths all lines in the cell have values of \(f\) and their second columns within \(C\eta\) of the representative. No synchronization of their disk hits is assumed.

For a representative, partition the length interval into at most \(C B/\lambda+C\) intervals of length at most \(c_2\lambda\). On each interval at least one derivative of order \(j\le m\) has magnitude at least \(\lambda/2\) throughout, using the bound at one endpoint and the uniform next-derivative bound. Consider times with \(|f|\le C_r'\eta\), choosing the constant to include the cell perturbation. If \(C_r'\eta<\lambda/2\), an interval with \(j=0\) contributes nothing. For \(j>0\) the sublevel times are covered by at most \(j\) intervals of length \(C_m(C_r'\eta/\lambda)^{1/j}\). Indeed \(j+1\) such times separated by more than a sufficiently large multiple of this length would give a divided difference smaller than \(\lambda/(2j!)\), contradicting the derivative bound. A maximal separated set gives the cover, absorbing a factor two into the constant.

At useful times the representative's second column has norm at least \(b/2\). Its unit normal, up to sign, changes by at most a constant times the separation between any such times, by the Lipschitz bound on the column and the lower norm bound at both times. We conclude that the set of possible directions for **one** positive support hit from this cell has angular length at most
\[
                          C B^{a_2}\eta^{1/m}.
\]
This includes both signs and the \(O(\eta)\) angular uncertainty. All \(r\) normals must belong to that same set, even if they use unrelated times. The total outer volume of tuples with a near solution of norm at most \(B\) is bounded by
\[
                 C_r B^{D+r a_2}\eta^{\,r/m-D}.
\]

Choose \(r>mD\) once and for all, then take \(\eta=B^{-A}\) with a sufficiently large integer \(A\). This makes the smallness conditions valid and the volume bound summable over dyadic \(B\). The sum over a sufficiently late dyadic tail is smaller than \(|I|^r\). One tuple thus avoids every bad set in that tail. The argument was uniform over maximizing tuples and nets. Choose any one for the surviving directions. This fixes \(P\). At every sufficiently large dyadic \(B\), no such line fits it at \(e+B^{-2A}\). Monotonicity in \(B\) gives the claimed lower estimate for arbitrary large \(B\), changing the constant. There is no need to interchange a limit with the choice of the maximizing hardware.

## 5. Strict rational inputs

For \(B=2^j\) set \(h=B^{-2A}/4\). Move each external point to \(X_i^\pm\pm(e-h)n_i\) and keep the net fixed. Round every coordinate to a dyadic grid of spacing at most \(h/4\). Each rounding displacement has norm below \(h/4\) with nearest rounding. The new target \(P_j\) is within \(5h/4\) of \(P\) in Hausdorff distance. Its distance from the selected band image is at most \(\max(e/2+h/4,e-3h/4)<e\). A sufficiently long **finite** sweep of the strictly valid band now works with strict slack.

If a scanner of norm at most \(B\) worked at \(e\), it would work on \(P\) at \(e+5h/4<e+B^{-2A}\), a contradiction. The number of points and coordinate magnitudes are bounded independently of \(j\), and nearest rounding on the grid of spacing \(2^{-2Aj-4}\) uses \(O(j)\) bits. This proves the result.

Moving the same external points **outward** by \(h\) before rounding instead gives nearby rational NO inputs at the same tolerance. The projection of each paired width would have to exceed its maximizing value, contradicting the summed-width bound. These conclusions concern the exact two-way distance on the continuous path. They require neither timing data nor a prescribed direction.

## Short descriptions and large integer directions

The same family forces every feasible rational direction to have primitive integer representative of norm greater than \(B\). A scan along a smaller primitive vector either spans less than one period or can be shortened to its first period with the identical image and valid travel. Either alternative would give a forbidden short scan.

Conversely there are **short binary witnesses** on this very family. Choose initial turns \((1/8,-1/8)\) and advances \((M-1/4,M+1/4)\). Their mean phase travels \(M\) turns and their relative phase sweeps the specified band. Matching the mean phase within \(1/M\) of the desired progress gives a band approximation of error \(O(1/M)\). Choose an integer \(M\) of order \(1/h\) large enough to cost less than \(h/4\) in the spot plane. Its integer direction \((4M-1,4M+1)\) is primitive because the two odd entries differ by two. Take duration \(4M\) seconds and divide the advances by that duration.

Strict travel on the fixed compact band persists under small changes in the static data. Uniform bounded derivatives let us round the static entries inward to rationals with error \(O(h)\) small enough to cost less than another \(h/4\) on the screen. Retain flat faces as flat and keep both active wedges genuine. The shift is zero. This gives a strictly feasible rational scanner described in \(O(j)\) bits despite its long path.

If desired force the input length to be \(\Theta(j)\) even after reducing fractions. Use the finer step \(2^{-2Aj-6}\) and round one chosen coordinate to the nearest **odd** multiple of the step. Its error is at most one step, still safely inside the rounding budget. The reduced denominator then has \(2Aj+7\) binary digits. For this version the necessary and sufficient numerical heights are both exponential on the scale of the input length, with potentially different constants in the exponent.

## Computational interpretation

Any complete approach based on trying all turns through a cutoff polynomial in the binary input size misses some strictly feasible inputs, even with an arbitrarily generous polynomial and fixed point count. No conclusion about the bit complexity of a symbolic solver follows. The [bounded integer-direction theorem](compiler.md) measures its cost in inverse precision, which can be exponential in precision bits. The argument here is consistent with that theorem. It also leaves open the existence of rational inputs with **unattained** infimum over all two-active hardware. The constructed rational inputs deliberately have strict slack.
