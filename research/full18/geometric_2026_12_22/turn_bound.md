# A finite turn bound for untimed curves with slack

**Research draft.** The target is an ordered rational polygonal path \(P\) in the plane. Use the December coupled three-prism model, free initial phases, and signed rates up to 3.5 turns/s with no lower bound on a nonzero speed. All rays on the entire scan must transmit and travel forward. A match of width \(e\) is a pair of continuous nondecreasing surjections from a common interval to the path parameters, with Euclidean separation everywhere at most \(e\). Pauses are allowed. This is the order-preserving continuous Fréchet convention. No timestamps, scan duration or turns are given.

**Claim.** For every rational \(\eta>0\), a match of width \(e\) along any finite scan implies a match of width \(e+\eta/2\) in which every motor turns at most a computable polynomial in \(1+1/\eta\), the vertex count and the path length. The new scan can use slightly contracted wedge tangents. If the original motor phases returned to their initial values, integer total turns can be preserved as a property, though their values can change. The result for open arcs allows arbitrary real rate ratios.

The construction below leads to a polynomial bound for the *additive gap* decision in these numerical quantities and the rational input length. The degree and constants are too large for this to be the practical algorithm. This does not bound the winding needed for exact contact at zero extra error.

## 1. Finite frequency data control an entire linear arc

Use turns in \(\mathbb T^3=\mathbb R^3/\mathbb Z^3\) and the maximum of the three wrapped distances. Fix \(0<\delta<1/2\). Set

\[
 M=\lceil 2/\delta\rceil,\quad H=M^3,\quad L=1024H,\quad A=128H,\quad K=\lceil256H/\delta\rceil .
\]

For each integer \(k\) with \(\|k\|_\infty\le K\), label the real number \(k\cdot u\) by one of the following closed intervals containing it. Use the rays \([A,\infty),(-\infty,-A]\) and the grid intervals of length \(1/L\) partitioning \([-A,A]\). At a tie either choice works.

If \(k\cdot u'\) belongs to the same chosen interval for every such \(k\), then the two arcs \(\{t u:0\le t\le1\}\) and \(\{t u':0\le t\le1\}\) on the torus have Hausdorff distance at most \(\delta\).

To prove this, average each Fourier character over uniform \(t\). For the bounded labels the two averages differ by at most \(2\pi/L\). For the tails, direct integration bounds their difference by \(2/(\pi A)\). Both are less than \(1/(128H)\).

At any point \(y=t_0u\) of the first arc, put the product tent
\[
 B_y(x)=\prod_{j=1}^3(1-\|x_j-y_j\|_{\mathbb T}/\delta)_+.
\]
Its integral along the first arc is at least \(1/(32H)\). Indeed, divide the torus into \(H\) equal cubes. For independent uniform \(s,t\in[0,1/2]\), the probability that \(su,tu\) lie in one cube is at least \(1/H\) by Cauchy-Schwarz. The random variable \(|s-t|\) has density at most 4. Thus a set of offsets of length at least \(1/(4H)\) returns within \(\delta/2\) of zero. Add these offsets to \(t_0\) if it is at most \(1/2\), otherwise subtract them. The tent is at least \(1/8\) there.

The one-dimensional tent is the convolution of the indicator of \([-\delta/2,\delta/2]\) with itself divided by \(\delta\). Its coefficients are \(\delta\) at zero and \(\sin^2(\pi j\delta)/(\delta\pi^2j^2)\) otherwise. They sum to 1 by absolute convergence and evaluation at zero. Translating only changes phases. The total absolute weight outside the frequency cube for the product is at most \(6/(\pi^2\delta K)<1/(\delta K)\). Thus the two tent averages differ by less than \(1/(128H)+2/(\delta K)\le1/(64H)\). The second arc meets the tent. Interchanging the arcs proves the claim. In fact only the full interval is needed below.

## 2. Keep one direction across all pieces

Write the phase advances of successive pieces as \(u_i=d_i v\), where \(d_i\ge0,\ \|v\|_\infty=1\). Such normalization is possible for any nonstationary constant-rate scan. Retain zero advances as zero. For the positive pieces pick the labels of Section 1. We seek a single new \(v'\) in the unit cube, fixing the same signed unit coordinate as \(v\), and provisional advances \(u'_i=v'/w_i\) with \(w_i>0\).

Each finite label \([l/L,h/L]\) requires only
\[
 l w_i\le Lk\cdot v'\le h w_i .
\]
A tail requires the corresponding one-sided inequality. Add \(w_i\ge s\), \(0\le s\le1\), and maximize \(s\). The original data make a positive \(s\) feasible. Eliminate each \(w_i\) by pairing its upper and lower bounds, retaining zero-coefficient rows. No constraint connects two different \(w_i\). If there is no upper bound, any sufficiently large \(w_i\) suffices.

In the remaining four variables \(v',s\), integer coefficients and right sides have magnitude at most
\[
 B=2\max(LK,LA+1)^2.
\]
Indeed each pairing subtracts two products of original coefficients. The resulting polytope is compact. At an optimal vertex a positive rational \(s\) is at least \(1/(24 B^4)\) by Cramer's rule and the four-by-four determinant expansion. Hence every provisional duration is at most \(24B^4\), independently of the number of pieces.

For each \(i\), the old terminal phase \(u_i\bmod1\) lies within \(\delta\) of some point \(\lambda_i u'_i\) with \(0\le\lambda_i\le1\). Retain just that prefix of the provisional arc. It is crucial that changing its duration preserves the direction \(v'\). At the start of piece \(i\) the cumulative phase discrepancy is at most \((i-1)\delta\). Every point of the retained prefix therefore lies within \(i\delta\) of some phase in the original piece, including its starting offset. This argument does not require a monotone nearest-point map inside the piece.

## 3. Return to physical optics

Subdivide the target along its edges into \(m\ge1\) pieces of Euclidean length at most \(\eta/4\), using the rational one-norm to round the subdivision count upward. Constant targets need just one piece. Use the original correspondence to cut the scanner at those same target parameters. Pauses at a cut can be assigned to either neighbor, with the full scan covered. Let
\[
 \rho=\min(1/100,\eta/80000),\qquad
 \delta=\rho/(14m).
\]
Apply Sections 1 and 2. If motor closure is required and the old total advance was integral, the new total differs from an integer vector by at most \(m\delta\) per coordinate. Round it to that integer vector, distributing the correction linearly over the new normalized parameter. The motion remains a single straight line in phase space. If all retained durations are zero use a constant path. In every case each new phase lies within \(2m\delta\) turns per coordinate of an old phase on the associated piece. The unit-vector chord error is at most \(4\pi m\delta<\rho\).

Use the [December transfer bound](../realizability_2026_12_22/Wedge_Solvability.tex), pages 8–9, with [rational checks](../realizability_2026_12_22/check_transfer.py). A single contraction of the three wedge tangents by factors \(1-5\rho,1-32\rho,1-50\rho\) gives strict physical traversal at every such new phase and changes the spot relative to its associated old spot by at most \(20000\rho\) mm. The bounds are uniform and pointwise, so the same contraction works for the whole continuum.

Traverse each new piece and target piece together in order. Even if the old near phase was at a different place inside this piece, its matched target is within the piece diameter of the new target. Thus the separation is at most \(e+\eta/4+20000\rho\le e+\eta/2\). A zero-duration piece means a pause on the scanner side. A constant scanner can be held for positive time with all rates zero. For a stationary original scan apply the same contraction with no phase change. The final turn cap per motor is
\[
                 W=1+24mB^4 .
\]
A common duration of at least \(W/3.5\) seconds meets the speed bound, with no change of shape. Shorter durations are possible. The cap does not preserve a specified ratio, motor count of nonzero rates, a primitive cycle, an external deadline or an assigned motion history.

## 4. From a cap to a decision with an explicit allowance

Here is an elementary exhaustive algorithm. It either proves impossibility at \(e\) or finds a continuous fit within \(e+\eta\). Either answer is allowed when the best possible error lies in between. Euclidean distance is used throughout. The same argument works per coordinate.

Use the two normalized travel guards at each stage,
\[
 1+u\cdot p/3,\qquad 1-u\cdot(p/G+(1+3/G)q/H_g),
\]
where \(H_g\) is the glass axial momentum. The transfer proof bounds the normalized guard losses before contracting the current wedge by \(C_j\rho\), with \(C_j\) the larger of the two expressions compared with \(\lambda_j\) on page 9 of the source. Contracting the current wedge by \(1-\lambda_j\rho\) puts each guard at least \((\lambda_j-C_j)\rho\) above zero, since it is affine in that wedge and is 1 at zero slope. Direct rational substitution gives \(\lambda_j-C_j>1/20\) for all three stages. This gives a uniform clearance for the compressed scan.

Let \(D\ge1\) be a fixed Lipschitz constant for the six normalized guards and Euclidean spot as functions of static settings and instantaneous phases in turns, in the maximum input norm. It exists for the analytic continuation over the entire compact December domain. To compute one, propagate interval derivatives through the three optical steps with the lower bounds on the radicals, incidence and outgoing axial components in the transfer proof. Equivalently, subdivide a fixed compact box until these signs are certified on each surviving part and bound the derivatives there. Use no travel test in this continuation. This is a finite problem independent of the input. The dynamic variables in what follows are total turns, distinct from the instantaneous phases used to define \(D\).

Put \(b=\min(\rho/400,\eta/64)\), \(h=b/(4D)\). Take an inward rational net with covering radius \(h\) in each static parameter, initial phase and total turn count in \([-W,W]\). Use the algebraic endpoint caps to round inward. If motor closure is required enumerate integer counts instead. A neighboring scanner differs in instantaneous phase by at most \(2h\) over normalized progress \(s\in[0,1]\), so its guards and spot differ by at most \(b/2\). The net has polynomial size in \(W,1/b\) because the number of parameters is fixed.

Use a uniform scanner mesh of size at most \(b/(DW)\) on \([0,1]\). Each guard and the spot then change by at most \(b\) inside a cell. Mesh the polygon in order with edge lengths at most \(b\), retaining original vertices. Compute certified enclosures of width at most \(b\) for the guards and each Euclidean distance at the mesh pairs. Rational phase reduction, a Taylor remainder on a fixed quadrant, and outward square roots suffice. All divisions have prior-wide positive lower bounds, so polynomial bit cost in the input lengths and \(\log(1/b)\) suffices, using extra bits for large coordinates if necessary.

Accept a pair if all its guard lower bounds exceed \(2b\) and the distance upper bound is at most \(e+3\eta/4\). Find a monotone lattice path of accepted pairs from start to finish, allowing one step on either axis or both. Interpolation along the path keeps the guards positive and adds at most \(2b\) to the distance. Conversely, for a true fit at \(e\), take the contracted match from Section 3 and its neighboring net scanner. Round the two progress parameters down to mesh indices. Continuity and monotonicity give an allowed lattice path, including diagonal steps for simultaneous crossings. The guard lower bounds are at least \(\rho/20-b/2-b-b>2b\). Distance upper bounds are at most \(e+\eta/2+b/2+2b+b<e+3\eta/4\). Thus failure on every net point proves nonexistence at \(e\).

The count is polynomial in the rational input length, total path length and \(1+1/\eta\), with the last two measured numerically. For a fixed screen range the length itself is at most a constant times the vertex count. This result concerns finite curves with unspecified durations and no lower bound on a nonzero motor rate. It does not require a number-theoretic conjecture. The enormous constants make it a completeness bound. The working fitter uses local search and continuous verification instead of enumerating this net.
