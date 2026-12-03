# How to certify a whole workpiece one reading at a time

For the coupled three-prism scanner, the question is whether **one choice of hardware** can satisfy every timed measurement band. There is a way to disprove this using independently checkable statements about **one reading each**. It works for any finite rational schedule and any inclusive rational coordinate tolerance, including zero. Uniqueness plays no role.

Give reading \(i\) a score \(p_i\) depending on the shared hardware. In a direct proof, establish that every scanner capable of producing reading \(i\) within its band scores at least zero. If the scores sum to \(-1\) identically, no single scanner can make all the readings. A feasible scanner would have to score both at least zero and exactly \(-1\).

The substantive assertion is the converse. **Every infeasible workpiece has a rowwise proof** if the verifier can also use a proven existence-preserving guard floor. In that version the scores apply only to rows surviving the floor. A separate theorem guarantees that any feasible original workpiece has at least one entire scanner surviving it. Each score can be affine in the four geometry settings. There is also a piecewise form in which each optical box needs at most five readings and each score has just five rational coefficients. A feasible workpiece still has a directly verifiable scanner. [Strict-boundary construction below](#keeping-strict-rays-and-closed-measurement-bands-exact)

The October report already proved the four-dimensional geometry reduction, the five-constraint Helly bound, and optical-box exclusion with sparse dual weights. The new steps here are a complete normalized polynomial identity with independently verified one-reading terms, the finite cover version for the existence-preserving domain, and the zero-variance characterization of exact agreement. The earlier total decision procedure allowed a generic contradiction coupling all rays. [Original geometry reduction](../REPORT.md) · [Earlier sparse adaptive algorithm](../theory/certified_adaptive_inverse_algorithm.md) · [Original decision and input contract](../total_decision_2026_11_18/README.md)

The most computationally useful form takes a conflict near one optical setting and turns it into **globally reusable inequalities**. Each inequality is affine in geometry plus one squared optical distance. A simple exact coefficient tells how large an optical ball the conflict excludes. For every NO input, a finite set of such inequalities suffices. Once the single-reading proofs are checked, a nineteen-variable linear program and a verified optical cover can complete the exclusion using rational arithmetic. The work left is finding inequalities strong enough to cover the prior at practical cost. [Quadratic construction and proof](#fixed-degree-cuts-with-an-explicit-exclusion-radius)

## The row sets and the physical structure

Write \(x=(v_{1:3},r_{1:3},p_{1:3},n_{1:3},t_x,t_y)\) for the fourteen native optical chart coordinates. Write \(q=(b_x,b_y,g,d)\) for the launch position, common gap and screen distance. For reading \(i\), let \(K_i\) consist of the native settings in the full prior whose physical ray reaches the closed coordinate box about that reading. Each \(K_i\) uses its actual timestamp and the same speed and phase convention. A single-row graph may have its own common tick. The uniquely selected principal clock root gives exactly the same physical orientation at that timestamp as the full graph. Consequently joint feasibility is precisely \(\bigcap_i K_i\ne\varnothing\), including repeated timestamps. An empty record has a flat witness.

Fix \(x\). At a prism let \(h\) denote transverse position at entry, \(w\) the incoming transverse momentum, \(H\) the glass axial component, \(u\) the rotated wedge slope, and \((w',Z)\) the outgoing air direction. The two flights and next position are

\[
 l=\frac{3+u\cdot h}{H-u\cdot w},\qquad
 h_e=h+l w,\qquad a=\frac{G-u\cdot h_e}{Z},\qquad h'=h_e+a w',
\]

where \(G=g\) at the first two prisms and \(G=d\) at the last. On a physical ray both denominators are positive. All directions and denominators depend on \(x\) alone. The first position is \((b_x,b_y)+6(t_x,t_y)\). Induction makes every position and flight affine in the **same four** coordinates \(q\). The allowed set of \(q\)'s at fixed \(x\) is therefore convex. At positive guard clearance it is a compact polytope or empty. Arbitrary clocks, collisions of rotor speeds, and inclinations equal to zero preserve this argument. [Actual ray graph](../total_decision_2026_11_18/optical_graph.py)

## Compact rows give sparse full-prior proofs

First consider compact \(K_i\) with the convex fibers just proved. Extend them by empty fibers outside the optical prior to a rational cube containing it. The native cube \([-2,2]^{14}\) suffices. Let \(Q\) be the compact prior box for geometry.

**Local alternative.** Fix \(x_0\). If the geometry fibers have empty intersection, Helly's theorem in four dimensions gives a subfamily \(I\) of at most five with empty intersection. An empty fiber works alone with score \(-1\). Otherwise the product of these compact convex fibers is disjoint from the diagonal subspace in \((\mathbb R^4)^{|I|}\). Strict separation from the diagonal gives normals \(w_i\) with \(\sum_i w_i=0\) and \(m=\sum_i\min_{q\in K_i(x_0)}w_i\cdot q>0\). Indeed, a linear form bounded on the diagonal must vanish on it. For \(k=|I|\), the functions

\[
 L_i(q)=\frac{2}{m}\left(w_i\cdot q-\min_{K_i(x_0)}w_i\cdot q\right)+\frac1k
\]

sum to \(-1\) and are strictly positive on their respective fibers. Approximate all but the last affine form by rational coefficients, set the last by the exact identity, and use bounded \(Q\) to preserve strict positivity. The empty-fiber case persists on a neighborhood because its graph has compact projection. In the other case each strict margin persists on a neighborhood: a violating sequence with \(x\to x_0\) would have an accumulating \(q\) in the closed fiber at \(x_0\). Thus the *same rational coefficients and same at-most-five indices* rule out an open optical neighborhood.

**Global alternative.** If the workpiece is infeasible, these neighborhoods cover the optical cube. A finite subcover has a positive Lebesgue number. Sufficiently fine cyclic dyadic bisections put every leaf inside one neighborhood. Conversely a certified binary cover of the entire optical prior rules out every scanner, since both children include their common split face. The five indices can change from leaf to leaf. A small conflict around a fitted scanner says nothing about the other leaves.

**A constructive way to choose the constraints.** For a candidate optical box \(B\), form the four-dimensional convex sets

\[
 H_i(B)=\operatorname{conv}\{q:\exists x\in B,\ (x,q)\in K_i\}.
\]

Every feasible scanner in \(B\) gives a point in all of these sets. If they have empty intersection, Helly and separation produce the leaf proof above. Every linear support query on \(H_i(B)\) is an optimization over just one physical ray, since taking a convex hull preserves the maximum of a linear function. Membership in \(H_i(B)\) can alternatively be expressed by at most five one-row witnesses and convex weights (Carathéodory). One can add row constraints to a four-dimensional feasibility problem as they are needed. At a compact NO, sufficiently small boxes always succeed by the neighborhood argument. A common point of all the hulls is only permission to continue: different rows may use different optics. A YES receipt must exhibit shared optics. This identifies exactly where adaptive refinement is needed.

## One set of polynomial scores for the entire prior

The finite cover can be compressed into globally defined polynomials

\[
 p_i(x,q)=a_i(x)+\sum_{j=1}^{4} b_{ij}(x)q_j,\qquad a_i,b_{ij}\in\mathbb Q[x],
 \qquad \sum_i p_i\equiv -1.
\]

Here is an explicit gluing argument. Include omitted rows with score zero in each local tuple. For \(k\) total input rows, replace each score by \((k+1)L_i+1\). The sum stays \(-1\) and all rows have margin at least one on their respective local sets. Map the optical cube rationally to \([0,1]^{14}\). Choose \(\rho>0\) so that around any point of the cube a relative ball of radius \(\rho\) is contained in a single valid neighborhood. Let \(M\ge1\) bound all absolute scores of this finite collection on \(Q\). At every tensor-grid vertex \(v/n\), select one tuple valid on its \(\rho\)-ball. Weight the tuples by the multivariate Bernstein basis of order \(n\) in each coordinate. These polynomial weights sum exactly to one and have rational coefficients. The identity is preserved everywhere.

For \(V_j\) independent binomials of parameters \((n,x_j)\) in the rescaled cube, the weights are the probabilities of \(V=v\), and \(\Pr(\|V/n-x\|_\infty\ge\rho)\le14/(4n\rho^2)\). At any point of row \(i\), nearby tuples contribute at least one and far tuples at least \(-M\). Thus \(n>14(1+M)/(4\rho^2)\) suffices for all rows. The proof gives finite degree with no assumption of transversality, scanner identifiability, or measurement slack. Neither \(\rho\) nor \(M\) is a uniform practical constant.

For a chosen optical degree \(h\), write \(\Phi_h\) for the features \(x^\alpha\) and \(q_jx^\alpha\), \(|\alpha|\le h\). There are \(m_h=5\binom{14+h}{14}\), including the constant. A degree-\(h\) proof exists exactly when the compact convex hulls of the individual \(\Phi_h(K_i)\) have empty intersection. This follows by separating their product from the diagonal, shifting by the individual minima as above, and putting the affine offsets on the constant feature. Strict separation permits rational coefficients. Conversely any normalized proof separates the hulls. Helly bounds the number of contributing rows at that degree by \(m_h\), since the constant feature puts the hulls in an affine space of dimension at most \(m_h-1\). The first three feature counts are 5, 75 and 600. Choosing a sparse basis reduces the coordinator size; failing at that basis gives no decision about the workpiece.

## A fixed-size characterization of YES and the remaining global search

There is also an exact test with **nineteen shared numbers**, independent of the length of the workpiece. Lift each single-row set by \(\Psi(x,q)=(x,q,\|x\|^2)\in\mathbb R^{19}\). Intersect its convex hulls over the rows and call the result \(C\). Write a member as \((m,\bar q,t)\). Then

\[
 \text{a scanner exists}\quad\Longleftrightarrow\quad
  \exists (m,\bar q,t)\in C\quad t=\|m\|^2.
\]

Every representing convex combination has \(t-\|m\|^2=\sum_j\lambda_j\|x_j-m\|^2\ge0\). At equality, every positive-weight optical setting is exactly \(m\) in every row. Convexity of each geometry fiber then puts the **same** \(\bar q\) in each original fiber. Thus \((m,\bar q)\) is a scanner. The reverse implication uses that scanner as a one-point combination per row. The argument uses finite convex combinations and holds even for the original strict fibers if one takes actual convex hulls. Compact guarded rows additionally ensure attainment. For those rows, \(C\) empty or \(\min_C(t-\|m\|^2)>0\) is equivalent to NO. Each linear support calculation for an individual lifted hull still needs only one ray. A bound on the minimum over the intersection requires global optimization.

This also quantifies one obstruction to fast decisions. In an optical box of center \(c\) and Euclidean radius \(R\), every lifted point from that box obeys \(t-2c\cdot m+\|c\|^2\le R^2\). If the full common hull has minimum gap \(\gamma>0\), then its members all obey \(t-2c\cdot m+\|c\|^2\ge\gamma+\|m-c\|^2\). Boxes with \(R^2<\gamma\) can therefore be excluded using the lifted row hulls. This radius statement concerns the nineteen-dimensional lift. The smaller five-row geometry-only cover has its own Lebesgue number. We have no useful general lower bound on either quantity for this scanner. Optics can be represented by many different mixtures at individual readings even when no physical scanner fits the workpiece.

### Fixed-degree cuts with an explicit exclusion radius

There is a constructive simplification. **A finite optical cover needs only degree-two globally valid row cuts, all using the same squared norm feature.** At a rational optical center \(c\) with an empty common geometry fiber, take the at-most-five normalized affine forms \(L_i(q)\) from the local alternative. Their validity persists on a ball of some radius \(r>0\) around \(c\), where here validity means \(L_i(q)\ge0\) on each contributing row. Choose \(M_i=\max(0,-\min_{q\in Q}L_i(q))\), which is obtained by choosing one corner of the known geometry box. For a rational lower bound on \(r^2\), set \(\lambda_i=M_i/r^2\). Then

\[
  P_i(x,q)=L_i(q)+\lambda_i\|x-c\|^2\ \ge 0 \quad\text{on the entire row }K_i .
\]

Inside that ball the affine term already suffices. Outside it the penalty pays for the greatest possible negative affine score. An empty center fiber uses the constant \(L_i=-1\) and an empty neighborhood. Equivalently, one can propose a penalty, then verify the inequality directly over its entire physical row. All coefficients are rational. For any scanner satisfying all the contributing observations, summing the inequalities requires

\[
     \left(\sum_i\lambda_i\right)\|x-c\|^2\ \ge 1 .
\]

This excludes the open ball of **squared radius \(1/\sum_i\lambda_i\)** for every permitted geometry. If the sum vanishes, it excludes the entire prior. Equality is allowed on the sphere. To see that enough rational balls exist even around an irrational optical point \(x_0\), take its local tuple and a neighborhood of radius \(2r\) where it is valid. Choose rational \(r^2>0\) sufficiently small for that neighborhood and compute the penalties. Then take a rational center sufficiently close to \(x_0\) that its radius-\(r\) neighborhood lies inside and \(x_0\) lies strictly inside its exclusion ball. Compactness gives a finite subcover. All uses of compactness for physically open boundaries refer to the authorized guard floor below.

Thus degree growth in a *single* normalized polynomial sum can be traded for the number of balls. Each cut uses just an optical center, a geometry plane and a scalar penalty. The proof says exactly how that penalty controls the optical territory the cut can exclude. The simpler geometry-only Helly leaf validates a local row within its cell; the quadratic construction makes each participating cut reusable over the entire prior. The checker can take a one-ray affine proof on a rational optical box containing the center, compute the squared distance to the nearest face, and validate the penalty on the entire complement by the geometry prior alone. This avoids a second nonlinear proof over distant optics. [Rational cut construction and replay](anchored.py)

In the nineteen-number lift each \(P_i\) is a linear inequality. It can enter a single pool of global row cuts, with each row proof replayed once. At a cell centered at \(m_0\) with Euclidean radius \(R\), the secant and tangent of the squared norm bound the discrepancy from the true squared norm by at most \(R^2\). If an entire sufficiently small cell lies strictly inside one excluded ball, its outer linear program is infeasible: the sum of that ball's cuts would require the lifted squared distance to its center to be at least \(1/\sum_i\lambda_i\), while the secant gives at most the maximum true squared distance over the cell plus \(R^2\). Compactness and strict interior coverage yield a finite dyadic tree. Every leaf has a rational nonnegative linear-combination contradiction (Farkas' lemma). In the resulting global receipt expensive optical ray checks occur **once per distinct support cut**, and all subsequent cell checks use only rational linear arithmetic on nineteen variables. The number of cuts, their discovery cost and the subdivision depth can still be large. [Lifted cover verifier](agreement_cover.py)

For an anchored family the linear contradiction can even be written down directly. In a box \([l,u]\), the maximum squared distance to \(c\) is \(D_B^2=\sum_j\max((l_j-c_j)^2,(u_j-c_j)^2)\). With \(\Lambda=\sum_i\lambda_i\), the box is covered if \(\Lambda D_B^2<1\). Add the contributing cuts once each, add \(\Lambda\) times the secant inequality, and use the box endpoint inequalities to cancel the remaining linear optical coefficients. The constant is \(-1+\Lambda D_B^2\). Divide by \(1-\Lambda D_B^2\) to obtain exactly \(-1\). The cover builder accepts these groups, computes the multipliers directly, and can use the general linear solver where several groups interact.

These are finite, enumerable receipt formats. On a NO workpiece a fair enumeration of rational centers, affine forms, local boxes, penalties, row refutations and binary covers will eventually find one. The effective guard floor handles the strict-boundary case. Racing this construction against the existing algebraic scanner search is a two-sided decision in principle. The implemented bounded synthesis and cover builders make no termination promise at a supplied budget.

## Keeping strict rays and closed measurement bands exact

The native physical graph rejects grazing and zero flight. Simply taking the closures of the measured row sets can turn NO into YES. For a proposed certificate one may always verify the inequalities directly on the original strict rows. For **completeness** there is a legitimate compact reduction, including when the optimum is approached only at a nonphysical limit.

Introduce one common rational clearance \(s>0\). At each timestamp impose \(\ge s\) on the incident axial component and on each prism's glass axial component, incoming normal, outgoing normal, outgoing air axial component, glass flight and air flight. These are the original nineteen named guards in their native units. Leave the closed measurement bands, closed hardware endpoints and principal clock selectors as given. With this clearance the row graphs project to compact sets. Indeed the angular cap lifts are continuous bounded gates, and the principal clock root is unique with its cosine tests uniformly positive on the speed cap. The direction variables are bounded by their norm equations. Each transported position and flight is bounded successively using denominators at least \(s\). Limits preserve the closed conditions, and strict principal clock choices persist. At fixed optics the shifted flight inequalities remain affine in \(q\).

An **input-dependent, effectively computable** positive floor \(s_*\) preserves existence. To see this, take the rational joint graph with these same shifts, adjoin \(0\le s\le1\), and clear each polynomial's denominators by a positive integer. Let \(D\ge1\) bound total degree and \(H\ge2\) bound the integer coefficient 1-norm. For each eliminated variable update the bounds by

\[
 D'=8D^2,\qquad H'=(4D)!\,(2D H^2)^{4D}.
\]

A sign-invariant cylindrical projection with these bounds can retain all coefficients of each polynomial and each pair product and all square minors of the Sylvester matrices of their positive-degree truncations and their derivatives in the eliminated variable. Coefficient signs handle nullification and degree drops. At constant actual degree, ranks of the corresponding Sylvester matrices fix the number of distinct complex roots. Roots as multisets depend continuously on coefficients at fixed degree. Locally each distinct root persists in its own disjoint disk; conjugacy preserves real sections. The pair products ensure sections cannot newly meet or separate on a connected base cell. The ordered sections and intervening sectors therefore give a sign-invariant lift, including over lower-dimensional cells. Each minor has order at most \(4D\), entries of degree at most \(2D\) and norm at most \(2DH^2\), giving the displayed bounds. Repeat until just \(s\) remains. The joint existential statement is constant on each resulting open interval.

With final bound \(H_*\), each nonzero positive projected root is at least \(1/(1+H_*)\) by the reciprocal Cauchy bound after removing powers of \(s\). A strict physical witness exists exactly when the joint system admits every sufficiently small positive \(s\): one witness has a positive minimum of finitely many guards. Hence every \(0<s\le1/(2+2H_*)\) preserves existence. A negative proof on the resulting compact guarded rows is a genuine full-prior NO. Choosing a convenient larger floor can discard the only valid scanner. The verifier computes the bound from the actual graph format with saturated integer arithmetic when a positive clearance is requested. This fallback is of theoretical size. Direct strict-row receipts require no floor calculation. [Clearance authorizer](clearance.py) · [Row graph and proof checker](row_oracle.py)

## What the proof costs

For a workpiece with N readings, Any Refinement can use an exclusion proof built by validating one ray at a time. The four geometry variables appear linearly in each row score. A positive witness must satisfy all N measurement bands. A fixed-basis master has at most N coefficient blocks and its row implications can be checked independently. A cover trades polynomial degree for the number of optical cells. The cost of finding a sufficient cover remains open. [Any Refinement algorithm](../total_decision_2026_11_18/README.md)

There is a concrete reason to avoid claiming a universal low polynomial degree from convex geometry alone. Consider two optical variables and singleton geometry. In \([-1,1]^2\) let \(S=\{x\ge0\text{ or }y\ge0\}\) and \(T_h=[-1,-h]^2\) for rational \(0<h<1\). These compact disjoint row sets have strict polynomial separators. If a fixed degree sufficed as \(h\downarrow0\), normalize each separator's coefficient vector to unit length and pass to a convergent subsequence. A nonzero limit \(P\) is nonnegative on \(S\) and nonpositive on the negative quadrant. It vanishes on the negative half of the line \(x=0\). Write \(P=x^jR\) with \(R(0,y)\) not identically zero. At generic negative \(y\) the sign change requires odd \(j\). At generic positive \(y\) the same sign on both sides requires even \(j\). This contradiction applies already to two bounded low-description-complexity rows. It is a limitation of the general separation argument. A scanner-specific speed theorem would need additional restrictions on the actual Snell row sets.

## Running the proof tools

The exact rational linear master fits scores to a supplied finite set of candidate points. Such scores are proposals. The row verifier instead rebuilds the physical graph at the original timestamp and proves it has no point with negative score. The recorded certificate contains the original row ordinals, rational polynomials, and a replayable proof for each contributing row. Sparse omissions mean score zero. Clearance zero selects the actual strict rows. [Finite master](master.py) · [Certificate assembly and optical cover replay](separation.py)

From the repository root, assemble row proofs for a proposed score list and replay the result through the ordinary workpiece command.

~~~powershell
python -B research/full18/global_separation_2026_11_18/separation.py workpiece.json scores.json --output decision.json
python -B research/full18/total_decision_2026_11_18/decide_workpiece.py workpiece.json --verify decision.json
~~~

The assembler accepts a bare array of rows carrying **row** (zero-based index) and **terms** (the polynomial). A term is a rational coefficient followed by a sorted list of variable/exponent pairs. The empty list denotes the constant monomial. The binary cover format uses kind **geometry_helly_cover_v1**, **clearance**, and **tree**. An internal node contains **axis**, **cut**, **left**, **right**. A leaf contains **rows**. The verifier reconstructs both child domains from the original prior and each exact split. A finite budget passed through **--steps-per-row** ends proof discovery without a verdict when exhausted. A failed proposal, common relaxed moment vector, and timeout do not certify a scanner.

The fixed-basis coordinator can take the workpiece directly. Degree zero uses only affine scores in geometry. Degree one also uses the fourteen optical coordinates and their products with the four geometry coordinates. The same command accepts a sparse basis, an optical box and selected original row ordinals. Those scopes are retained in the output. One can export the quantified formula or request a timed search for rational coefficients. [Synthesis interface](synthesize.py)

~~~powershell
python -B research/full18/global_separation_2026_11_18/synthesize.py workpiece.json --degree 0 --smt2 rows.smt2
python -B research/full18/global_separation_2026_11_18/synthesize.py workpiece.json --degree 1 --search-seconds 10 --prove --steps-per-row 1000 --output result.json
~~~

In the second command a successful result is a standard full-workpiece NO receipt. A bounded search or proof attempt can instead return its search status; this command is a research accelerator. The ordinary two-sided decision remains available for any record.

The agreement implementation also exposes single-row support queries, a rational linear outer problem in the nineteen shared variables, and independent replay of its nonnegative multiplier identity. Bound the optical mean in \([l_j,u_j]\) and replace the square by its secant upper bound. The total excess is at most \(\sum_j(u_j-l_j)^2/4\). A contradiction in this outer problem excludes that mean box once the contributing row supports are verified. An explicit twenty-copy convex-hull encoding per row is available as a mathematical reference. [Agreement and support API](agreement.py)

To build the linear cover from reusable supports, supply a JSON object with **clearance** and **cuts**. Each cut carries the original **row**, a sparse lifted **direction**, an upper **bound**, and the **nonnegativity** proof for that bound. An optional **balls** list names each group's full rational optical **center** and up to five zero-based **indices** into the cut array. The program builds a binary optical cover, replays every contributing inequality against the workpiece and checks the linear identities before writing a decision.

~~~powershell
python -B research/full18/global_separation_2026_11_18/agreement_cover.py workpiece.json cuts.json --max-depth 16 --max-nodes 1000 --output decision.json
python -B research/full18/total_decision_2026_11_18/decide_workpiece.py workpiece.json --verify decision.json
~~~
