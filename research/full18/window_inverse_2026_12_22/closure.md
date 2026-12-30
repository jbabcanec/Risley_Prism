# Escape, attainment and exact contact in the unordered inverse

Research draft. This note treats finite windows, completely free durations and constant signed motor speeds. Its results are mathematical. They do not require a training distribution, integer rates, an orbit closure assumption, an empirical turn cutoff or calibration of the image origin.

**Main conclusions**

- All limits of straight phase arcs are precisely rational subtori swept along one residual straight arc. This gives an attained minimum in a compactified model. The original problem still asks whether a finite scanner realizes that value.
- For two motors and algebraic inputs, whether turns can escape to infinity at limiting error at most the requested tolerance is an **exact real-algebraic decision**. If escape is impossible it produces a **hard turn cap at the requested tolerance**. Three motors reduce to finitely many additional bounded analytic decisions.
- A strictly traversable saturation can be realized at its exact error whenever all but at most two target disks admit strictly interior hits, subject to a time-separation condition. More generally a finite congruence test suffices for prescribed commensurate contact times.
- The distinction is necessary. Under the December prior with at most two active slots, including arbitrary launch, arbitrary translation and unknown optics, there exist **real-coordinate finite targets whose optimal error is approached but never achieved**. A simpler obstruction already has rational data and fixed rational optics. The general exact decision for all boundary configurations is still open.

## 1. What escapes to infinity

Use the flat torus in turns, with the Euclidean quotient metric. An initial phase is denoted by \(\phi\). The image of a finite scan in phase space is

\[
 A(\phi,u)=\{\phi+t u\bmod\mathbb Z^d: 0\le t\le1\}.
\]

The vector \(u\) gives signed total turns. A sufficiently long positive duration brings all rates within the December cap. A rational subspace \(V\subset\mathbb R^d\) is spanned by integer vectors. Its compact connected image in the torus is denoted by \(H_V\). Define

\[
 U(\phi,w,V)=\phi+[0,1]w+H_V,\qquad w\in V^\perp.
\]

The addition is in the torus. In particular a whole subtorus may be swept, or only a translated point if \(V=0\).

### Theorem 1. Exact phase compactification

The Hausdorff closure of the finite phase images consists precisely of the sets \(U\) above. The limits obtainable along \(\|u_j\|\to\infty\) are precisely the ones admitting such a representation with \(\dim V\ge1\).

**Proof.** Extract a subsequence on which the initial phase converges to \(\phi\), and by diagonal selection every \(k\cdot u_j\) for \(k\in\mathbb Z^d\) has a limit in the extended real line. The group \(L\) of integral rows with finite limits is saturated. Indeed, finiteness passes to sums and negatives, and if \(n k\) has a finite limit for an integer \(n\ne0\), so does \(k\). Put \(V=(\operatorname{span}L)^\perp\). Then \(L=\mathbb Z^d\cap V^\perp\). Projection of \(u_j\) onto \(V^\perp\) converges to some \(w\), as is seen by taking dot products with a basis of \(L\). This already puts the whole phase image within a vanishing distance of \(U\).

For the reverse inclusion, push uniform measure on \([0,1]\) through each arc. Its Fourier coefficient, using the positive sign convention, is

\[
 e^{2\pi i k\cdot\phi_j}\int_0^1 e^{2\pi i t k\cdot u_j}\,dt.
\]

For \(k\notin L\) this tends to zero by direct integration. For \(k\in L\) it tends to the coefficient of the residual arc. This is exactly the Fourier data of uniform progress on the residual arc convolved with Haar probability on \(H_V\). Trigonometric polynomials are uniformly dense among continuous torus functions, giving weak convergence. The limiting probability has support all of \(U\), since each relatively open preimage of a neighborhood is nonempty and has positive product measure. Every ball about a point of \(U\) is therefore visited eventually. A finite cover by smaller balls gives Hausdorff convergence. If \(V=0\), the original advances on this subsequence are bounded.

Conversely, take an integer basis \(b_1,\ldots,b_m\) of the lattice \(V\cap\mathbb Z^d\). Use advances \(w+\sum_{i=1}^m n^i b_i\) as \(n\to\infty\). For any integer row not annihilating \(V\), the dot product diverges in absolute value by the leading term. The same argument gives the desired limit. Importantly, **every approximating arc lies inside the specified saturation**. For \(m=0\) use the constant sequence. ∎

### Transfer to actual optics

Use the [coupled December equations](../realizability_2026_12_22/engine/bounds.py). The angular quantities admit uniform strict margins throughout the prior, even for analytic continuation across zero travel. This follows from the rational inequalities in [the transfer calculation](../realizability_2026_12_22/check_transfer.py). The only guards to close are the two physical travel inequalities at each stage. For incoming position \(p\), transverse momentum \(q\), glass axial momentum \(h\), face vector \(a\) and following gap \(G\), their signs equal those of

\[
 3+a\cdot p,\qquad G-a\cdot p-(3+G)a\cdot q/h.
\]

These are affine in the current face vector with strictly positive constants. A **weak** ray allows equality in these two guards. The spot map \(F_\theta\), including any tilt and displacement but excluding the camera translation, extends continuously over the whole compact parameter and phase domain.

Fix one choice of \(d\) allowed active positions in the three-slot model. Flatten any other index-one tilted slot, retaining all parallel glass plates. Propagation in a slot of index one combines to straight travel, so this preserves every valid spot and improves that slot's guards. The closed parameter box allows slopes to vanish and glass indices to reach one. Count ceilings use the finite union over allowed positions.

**Corollary.** For a nonempty finite target \(P\) the infimum over finite scans with at least one and at most \(d\) active slots equals the attained minimum of

\[
 d_H\big(P,c+F_\theta(U(\phi,w,V))\big)
\]

over weakly valid saturations and a single translation \(c\). A bounded error sublevel bounds \(c\) by comparison to any fixed target point and the global spot bound. If the advances at the available slots are required to escape in norm along a sequence, use only \(\dim V\ge1\). Slopes or contrasts of escaping slots may tend to zero. This definition deliberately admits such degenerations.

For one direction take subsequences of hardware and translations and apply Theorem 1. Weak signs pass to the limit, and uniform continuity gives convergence of the spot sets. For the other direction, weak travel can be made strict uniformly on the saturation. Contract the three successive face vectors by factors \(1-s^4,1-s^2,1-s\) for sufficiently small \(s>0\). At the first slot the two signs gain at least the corresponding positive constants times \(s^4\). At the second the incoming state changed by \(O(s^4)\), while contraction supplies margin of order \(s^2\). At the third the incoming change is \(O(s^2)\) and the new margin is of order \(s\). Uniform derivative bounds follow from the angular margins and compactness. Any zero slopes or zero contrasts in the designated positions may now be perturbed into the active range by an arbitrarily smaller amount since the new guards are strict on a compact set. Theorem 1 then supplies finite arcs contained in the valid saturation. Their spot images converge to the proposed limit.

This argument computes a closure, not a rule that turns an equality in the closure into an affirmative answer. A stationary point is allowed and a stationary active wedge still counts. If a minimum is sought over fewer slots, a weak limit losing some active slots need not require any additional motor.

## 2. Deciding escape and producing a cap

For a tolerance \(e\ge0\), **escape** means there is a sequence of strictly valid scans with unbounded advances tending to infinity in norm, and limsup of their two-way errors at most \(e\). This is a limiting statement. At any fixed positive excess there are arbitrarily long scans within the enlarged allowance. There need not be any exactly feasible finite scan at \(e\).

### A closed saturation test

For a family of candidate saturated phase sets \(U\), test whether some allowed \(\theta,c,U\) satisfy

1. Every phase in \(U\) has weak travel and lands within \(e\) of some target point after translation.
2. Every point of \(P\) lies within \(e\) of such a spot from \(U\).

A useful relaxation \(R(\rho)\) modifies item 1 as follows. For every phase in \(U\), some phase **in the same \(U\)** within unit-circle chord distance \(\rho\) in each coordinate has weak travel and lands within \(e\) of \(P\). Keep item 2, requiring weak travel of its witnesses. If a finite arc is contained in \(U\) and is \(\rho/7\)-dense there in torus distance, feasibility of that arc implies \(R(\rho)\), since \(2\pi<7\).

For compact families continuous in the Hausdorff metric, failure at zero implies failure at some positive rational \(\rho\). To see this, take limits of any putative sequence of solutions with \(\rho\to0\), using the boundedness of the translation and convergence of witnesses. Each phase of the limit has approximating phases in the moving sets. The argument works with allowances \(e+o(1)\) as well. Thus positive separation can be found by a dyadic loop when the relevant decisions are available.

The full torus and the family of strips for a fixed primitive row \(m\) are algebraic families in unit-circle coordinates. A strip has the form

\[
 U=\{\xi:\cos(2\pi m\cdot \xi-\alpha)\ge a\},\qquad -1\le a\le1.
\]

Represent \(\alpha\) by its unit vector. This includes a single fiber and the entire torus. It describes exactly a circle-valued quotient swept along a free finite interval. The fibers are connected because the row is primitive. Both the zero test and \(R(\rho)\) are first-order real polynomial predicates using complex powers, the coupled optical graph, sign guards and the common translation. Compactness of the family follows also by the parametrization with a free initial phase and a quotient displacement in \([-1,1]\).

### A quantitative saturation lemma

Suppose \(V\) is rational of dimension \(1\le j\le3\). Write \(u=w+a\) with \(w\perp V\), \(a\in V\). Set \(h=\max(1,2\|w\|/\delta)\), \(0<\delta\le1\). If the original arc is not \(\delta\)-dense in \(\phi+[0,1]w+H_V\), then there is a primitive vector \(\ell\) of the dual of \(V\cap\mathbb Z^d\) with

\[
 0<\|\ell\|\le4/\delta,\qquad |\ell\cdot a|\le4h .
\]

Here primitive refers to the dual lattice. This is the covering step of [arc.py](arc.py). For completeness, take the centered ellipsoid in \(V\) with shape matrix \(B=(\delta/2)^2 I+aa^\top/(4h^2)\). If there is no such short vector, every nonzero dual vector has squared length above four in the metric \(B\). Take a size-reduced basis satisfying the LLL inequalities at parameter \(3/4\) in this metric. Its Gram–Schmidt squared lengths are above \(4,2,1\), truncating at \(j\). The reversed reciprocal basis in the primal lattice transformed by \(B^{-1/2}\) has Gram–Schmidt squared lengths the reversed reciprocals. Successive rounding gives covering radius squared at most a quarter of their sum, below \(7/16\). Hence the ellipsoid covers \(V\) modulo its lattice.

For a desired slow time \(t_0\) choose an interval of length \(1/h\) in \([0,1]\) containing it, centered at \(t_*\). Given a fast position \(y\), the discrepancy \(y-t_*a\) modulo the lattice has the form \((\delta/2)p+sa/(2h)\), with \(\|p\|^2+s^2\le1\), by the ellipsoid cover. Time \(t_*+s/(2h)\) gives fast error at most \(\delta/2\) and slow drift at most \(\|w\|/h\le\delta/2\). This proves the lemma by contraposition. Dividing a nonprimitive witness by its content preserves the bounds.

### Theorem 2. Exact escape decision in dimension two

For algebraic inputs and the December prior, escape at the requested error for at most two designated active slots is decidable by **finitely many real-algebraic tests**. In the absence of escape the procedure returns a finite turn cap for every feasible scanner in this two-slot problem at the original allowance. The inactive positions are normalized as above.

First test the whole two-torus at zero relaxation. Success implies escape by Theorem 1 and the optical corollary. On failure find a positive rational \(\rho_0\le1\) for which \(R(\rho_0)\) fails, and put \(\delta_0=\rho_0/7\). By the lemma any exactly feasible scan must have a primitive integral resonance row

\[
 \|m\|\le4/\delta_0,\qquad |m\cdot u|\le4 .
\]

The same conclusion holds eventually on any escaping sequence by compactness. Indeed, an infinite subsequence \(\delta_0\)-dense in the full torus would give \(R(\rho_0)\) at the limit.

Test each of these finitely many rows for a weak strip at zero relaxation. Any success implies escape. Otherwise find a common positive rational \(\rho_1\le1\) excluding \(R(\rho_1)\) for every row and put \(\delta_1=\rho_1/7\). For an exactly feasible arc with one of these resonances let \(w\) be its projection onto the row, \(a=u-w\). The swept strip is exactly \(U(\phi,w,\ker m)\). The primitive circle in \(\ker m\) has circumference \(\|m\|\). If \(\|a\|\ge4/\delta_1\), one full fast sweep takes at most \(\|m\|\delta_1/4\) units of normalized time. To ensure this fits the available time even for large \(\|m\|\), require also \(\|a\|\ge\|m\|\). From any desired slow time, an interval of one sweep containing that time then gives every fast phase with slow drift at most

\[
 \|w\|\|m\|/\|a\|=|m\cdot u|/\|a\|\le\delta_1 .
\]

That would imply \(R(\rho_1)\), a contradiction. Since \(\|w\|\le4\), a common hard cap on \(\|u\|\) is

\[
 4+\max(4/\delta_0,4/\delta_1).
\]

An escaping sequence also contradicts this argument by passing to a fixed row and convergent strips. Alternatively, Theorem 1 applied to that subsequence forces a saturated feasible strip because its finite-limit rows have rank one. This proves the decision. One motor uses just the full-circle test for escape, and every finite arc can already be represented by at most one turn.

### Three motors reduce to a bounded residual problem

Repeat the test in dimension three through the first row \(m\) and the rejection of all plane-fiber strips. If a feasible scan remains, the lemma inside \(V=\ker m\) now supplies a second projected row \(\ell\) with

\[
 \|\ell\|\le4/\delta_1,\qquad |\ell\cdot u|\le4H,\qquad H=1+8/\delta_1 .
\]

The dual lattice here is the projection of \(\mathbb Z^3\), since a homomorphism from the primitive integer kernel to \(\mathbb Z\) extends to the whole lattice. Lift \(\ell\) to an integer \(m_2\), subtracting a multiple of \(m\) to leave parallel component of length at most \(\|m\|/2\). Thus there are only finitely many possibilities. The nonzero integer cross product gives \(\|\ell\|\ge1/\|m\|\). The projection \(w_2\) of the advance onto the span of these rows satisfies

\[
 \|w_2\|\le B_m=4+4H\|m\|.
\]

For each pair of rows test the saturation with \(V_2=\ker m\cap\ker m_2\), \(w_2\in V_2^\perp\), \(\|w_2\|\le B_m\), and free starting phase. Each fiber is a circle parametrized by powers of a unit complex number with exponents given by a primitive integer kernel vector \(b\). Only the residual factor \(\exp(2\pi i s w_2)\) requires bounded analytic functions. With an exact bounded restricted-sine decision these tests decide escape. A successful saturation yields escape. Conversely on an escaping sequence the finite rows can be held fixed on a subsequence, \(w_2\) converges, and the winding along \(b\) diverges. The limit is precisely one of these saturations.

If all tests fail, use the same relaxation with \(\delta_2=\rho_2/7\). A full fast sweep in the kernel gives a hard cap for each pair of rows

\[
 \|u\|\le B_m+\|b\|\max(1,B_m/\delta_2).
\]

The first two levels need only algebraic tests. The third level and the bounded arbitrary-rate exact decision use the bounded analytic theory discussed in the [December decision note](../realizability_2026_12_22/README.md), subject to that note's hypotheses, including the transcendence input to its use of Miller. This is a reduction, with no claim here of an unconditional bounded analytic decision or of an implementation of these quantified tests. All finite row lists can be extremely large.

**An algebraicity consequence.** For algebraic data and at most two available slots the infimum of limiting errors along escaping sequences is itself algebraic. Choose a sequence of scans with norms tending to infinity and errors tending to that infimum by diagonal selection. Theorem 1 and weak compactness realize it on a whole torus or a strip for some fixed primitive integer row. For that family the remaining minimum is semialgebraic over the real algebraic numbers and hence algebraic. This is a structural statement. It gives neither a complexity bound for finding the responsible row nor an algebraicity claim for a nonescaping optimum.

### The infimum decision

In particular the **closed comparison** \(\inf H\le e\) is decidable under the bounded analytic hypotheses for \(d\le3\). If escape is possible the answer is affirmative. Otherwise use the computed cap and ask for a finite **weak** arc of error at most \(e\) inside it, retaining the closed parameter box. The cap arguments above use only weak travel and apply to such arcs as well. If the infimum is at most \(e\), take a minimizing sequence. With no escape its advances are bounded, and a subsequence gives such a weak arc. Conversely the contraction argument realizes any weak arc in the limit. The bounded formula requires one universally quantified progress variable for coverage of the image by the target disks and one existential progress per target disk for the reverse direction, with a common scanner and translation. All trigonometric arguments are bounded.

In the absence of escape, replacing weak by **strict** physical signs and requiring a positive active count gives the original exact decision under the same analytic hypotheses. Even if escape is present, a strict comparison \(\inf H<e\) implies a finite strict witness by definition. The unresolved logical branch is equality at an escaping threshold without an attainment certificate. Neither a successful escape test nor a successful weak-arc test alone proves attainment.

## 3. When a limiting answer gives an exact finite scanner

Suppose a saturated configuration \((\theta,c,\phi,w,V)\) is strictly valid everywhere and its two-way error is at most \(e\). Call a disk **tight** when its center \(p\in P\) has distance exactly \(e\) to the spot image of the saturation. In particular this refers to the data-to-curve direction of the comparison. Even if the curve-to-data direction is tight over infinitely many phases, **all** finite arcs chosen inside this saturation are safe in that direction.

**Theorem 3.** If there are at most two tight disks, and when there are two their contacts can be chosen at different slow times, the requested error is attained by a finite scanner. More generally prescribe a contact \((s_i,y_i)\in[0,1]\times H_V\) for each tight disk so that its landing phase is \(\phi+s_iw+y_i\). Suppose the time differences are commensurate, \(s_i=s_1+n_i\tau\) with integers \(n_i\), \(\tau>0\). It suffices to have some \(z\in H_V\) satisfying

\[
 n_i z=y_i-y_1\qquad\text{for all }i.
\]

For these specified contacts this congruence is also necessary for a trajectory of the form \(\phi+y_0+s(w+a)\), \(a\in V\), to hit them at those times.

**Proof.** For no tight disks use Theorem 1 directly. For one, adjust the initial fast phase to hit it. For two at different times choose the earlier as time \(s_1\), use the time difference as \(\tau\), and set \(z=y_2-y_1\). In the general case take a lift \(A\in V\) of \(z\) and put

\[
 a_N=\frac{A+\sum_{j=1}^{\dim V} N^j b_j}{\tau},\qquad
 y_0=y_1-s_1a_N\bmod\mathbb Z^d .
\]

Then every tight contact is hit exactly. The arcs lie in the saturation and become dense there by the same Fourier proof, uniformly in a changing fast initial shift since all characters nontrivial on \(H_V\) have vanishing integrals. Every other disk has positive interior margin and there are finitely many, so all are hit for large finite \(N\). Necessity follows by taking \(z=\tau a\bmod\mathbb Z^d\). For fixed integer differences, the test reduces to one torus equation and finitely many checks. If \(g=\gcd_i n_i>0\), take integers \(a_i\) with \(\sum a_i n_i=g\). The required checks are \(y_i-y_1=(n_i/g)\sum a_j(y_j-y_1)\), using surjectivity of multiplication by \(g\). If every \(n_i=0\) all \(y_i\) must agree. ∎

For a whole fast torus without slow drift, contact times are entirely free. For a swept strip with nonzero drift they need not be. For three specified times with an irrational ratio of differences, at most one fast advance can solve the congruences in \(V\). The difference between two solutions multiplied by each time difference belongs to the integer lattice, which forces it to vanish by the irrational ratio. This explains why arbitrary multi-contact transfer cannot be inferred from density alone.

## 4. A rational obstruction with fixed optics

This construction uses rational coordinates, tolerance and optical settings. It concerns two **prescribed** active elements and arbitrary finite motion with unknown translation. The next section drops the prescription at the cost of allowing real target coordinates.

Take centered normal launch and active slots one and two. Use gap 10 mm, screen distance 50 mm and a third slot of index one with zero slope. Put

\[
 (p,z_1)=\left(\frac{2t}{1+t^2},\frac{1-t^2}{1+t^2}\right)_{t=1/40},
 \qquad
 (q,z_2)=\left(\frac{2t}{1+t^2},\frac{1-t^2}{1+t^2}\right)_{t=1/20}.
\]
\[
 n_1=3/2,\quad r_1=p/(n_1-z_1),\quad
 n_2=(3+p^2/3)/2,\quad h_2=(3-p^2/3)/2,\quad
 r_2=(q-p)/(h_2-z_2).
\]

These give outgoing momenta \(p,q\) at alignment and positive outgoing normal components \(z_1-r_1p,z_2-r_2q\), selecting the physical roots. All phases travel strictly by the small slopes and the 10 mm gap. The first entry position is zero and the second lies at radius \(10p/z_1<0.51\). The [two-wedge radial theorem](../geometric_2026_12_22/closed_curves.md) shows that the maximal radius \(R\) is reached only at alignment. It is rational by substitution of the aligned momenta in the flight equations. The minimal radius is strictly smaller. By rotational equivariance and continuity, the full phase torus maps onto the closed annulus between those radii.

Take a positive rational \(e\) less than a quarter of the annular width. Use a sufficiently fine finite rational interior net for the annulus, covering it to within \(e/2\) and including a point of radius below \(R-2e\). Add three rational points

\[
 (R+e)(1,0),\qquad (R+e)(-1,0),\qquad (R+e)(3/5,4/5).
\]

The annulus has error exactly \(e\). The farthest antipodal pair forces every scan of error at most \(e\) to have translation zero and to hit both antipodes at radius \(R\), by equality in the diameter bound \(2R\). It also forces the lower bound \(e\) on every fit. The third disk can now be hit only at its own radial contact. Equal rates have constant radius and fail the interior net. With unequal rates, the alignment angles in turns belong to one progression \(\alpha+j\beta\bmod1\), since the alignments occur at integer values of the relative phase. A progression containing both zero and one half has rational step and hence consists of rational angles. The third direction is impossible. If \((3+4i)/5\) were a root of unity, its sum with its inverse, \(6/5\), would be a rational algebraic integer, a contradiction. Theorem 1 gives approximating finite arcs. The infimum is therefore \(e\), unattained.

## 5. Nonattainment with the full December two-active prior

**Theorem 4.** There are finite targets with real coordinates and rational \(e>0\) whose infimum over all scanners with at most two active wedges in the December prior is \(e\), yet no such finite scan achieves \(e\). Both source angles, source position, translation, optical slots, slopes, glass indices, screen and gap are free. There is no cap on total turns.

This theorem is existential. The generic directions in the proof are real. It neither establishes the same statement for rational targets in this full prior nor excludes designs with three active wedges. The construction uses supporting directions to enforce many exact contacts simultaneously, then uses the dimension of the contact family to rule out finite scans. All decimal constants below are rational bounds. [Arithmetic checks](test_closure.py) cover the estimates.

### 5.1. A high-width family of simultaneous contacts

Choose sixteen unit directions \(n_j\) each within \(10^{-4}\) of the positive horizontal direction. They will be chosen generically at the end. For one common hardware setting maximize the sum of sixteen widths

\[
 \sum_{j=1}^{16} n_j\cdot (X_j^+-X_j^-).
\]

Here the \(X_j^\pm\) may be **independent weakly valid phase spots** from that hardware. There is no trajectory constraint in this auxiliary optimization. Translation cancels. A maximum exists by compactness, allowing vanishing slopes and inactive parallel glass plates. An index-one slot is flattened. At a maximizing tuple each selected spot attains the appropriate signed support among all weakly valid spots.

The centered trial with first two slopes \(0.3249\), indices \(1.55\), gap 15, screen 200 and third slot pure air gives aligned radius above \(93.60\) mm. It supplies width above \(187.20\) in every direction. We next show that every maximizing tuple has two genuine kicks, that its gap and screen are maximal, and that all selected relative angles lie strictly between \(-\pi/2\) and \(\pi/2\).

Use optical order of the active slots. Write \(q_0\) for incident transverse momentum, \(q_i\) for momentum after the \(i\)-th kick, \(z_i=\sqrt{1-|q_i|^2}\), \(V_i=q_i/z_i\). Let \(u_i=r_i e_i\) be its transverse face vector with \(e_i\) a unit direction, and \(b_i=r_i k_i\) the kick magnitude. Thus \(q_i=q_{i-1}+b_i e_i\). For active glass index \(N_i\), put

\[
 H_i=\sqrt{N_i^2-|q_{i-1}|^2},\quad I_i=H_i-u_i\cdot q_{i-1},
 \quad S_i=z_i-u_i\cdot q_i,\quad k_i=(N_i^2-1)/(I_i+S_i).
\]

The first two angular bounds of the [transfer calculation](../realizability_2026_12_22/check_transfer.py) apply regardless of the positions of flat slots. In active order they give

\[
 \begin{aligned}
 &r_i<.325,\qquad |q_0|<.050,\quad |q_1|<.238,\quad |q_2|<.445,\\
 &z_0>.998,\quad z_1>.971,\quad z_2>.895,\qquad
 |V_i|<(.051,.246,.498)_i,\\
 &k_1\le1.051(N_1-1),\quad k_2\le1.157(N_2-1),\qquad b_1<.188,\ b_2<.207,\\
 &I_1>.981,\quad I_2>.893,\qquad S_1>.893,\quad S_2>.750 .
 \end{aligned}
\]

The initial position at slot one has norm below \(7.37\) from the source bounds. Use the signed support direction \(n\), either \(n_j\) or \(-n_j\). Subtract a common baseline consisting of the initial position and undeflected travel at slope \(V_0\) across the full axial length. Each transverse displacement is a sum of slopes with nonnegative axial weights, totaling at most 239 mm. Glass propagation with incoming momentum \(q_i\) has slope a factor in \([0,1]\) times \(V_i\). Its projected excess over \(V_0\) is bounded by the larger of \(.051\) and \(n\cdot(V_i-V_0)\). The first and second outgoing projected excesses are bounded respectively by

\[
 .188/.971+.05(1/.971-1)<.196,\qquad
 .395/.895+.05(1/.895-1)<.448 .
\]

Consequently the diameter is at most \(2\cdot239\cdot.448\). Widths of the same hardware in the chosen directions differ by less than that diameter times \(2\cdot10^{-4}\). Each maximizing width thus exceeds \(187.15\). The single-kick bound cannot reach it. Since the opposite support contributes at most \(239\cdot.448\), each chosen ray has

\[
 n\cdot(V_2-V_0)>.335,\quad
 n\cdot(q_2-q_0)>.895(.335-.006)>.2944 .
\]

In particular \(n\cdot V_2>.284,\ n\cdot V_1>.037,\ b_1>.087,\ b_2>.106\). If \(e_1\cdot e_2\le0\) the momentum change has norm at most \(\sqrt{.188^2+.207^2}<.28\), a contradiction. For active slots 2 and 3, the first passive slot cancels exactly. The two remaining stages span at most 221 mm, with the first contributing at most \(18\cdot.196\) in its signed direction and the other at most \(203\cdot.448\). Subtracting that opposite-ray bound from \(187.15\) and dividing by 221 improves the projected excess after the second kick to above .419. It gives \(n\cdot V_1>.112\) for that placement.

### 5.2. A strictly valid swept band

For any phases with \(e_1\cdot e_2\ge0\), projection of position onto \(e_2\) at the second active entrance is at least \(-7.37-36\cdot.05/.971\) whenever the preceding flights are valid. Only the initial momentum can contribute a negative projection. Thus the minimum glass height is positive since \(.325(7.37+36\cdot.05/.971)<3\). At the first active entrance the position norm is below \(8.3\), and at the second below \(16.23\), by the same length bounds. The respective exit position norms are below \(8.6\) and \(18.5\), from

\[
 E_i=X_i+\frac{3+u_i\cdot X_i}{I_i}\,q_{i-1}
\]

where \(X_i\) is the entrance position. In particular an air gap of 15 or a screen distance of at least 20 always clears these exits.

We check that increasing the common gap up to 15 preserves weak validity and strictly increases every selected signed support. At fixed directions and fixed other parameters the slopes do not change. For one stage its axial glass length and position update are

\[
 L_i=(3+u_i\cdot X_i)H_i/I_i,\qquad
 X_i^{\rm next}=X_i+(3+G_i)V_i+L_i(q_{i-1}/H_i-V_i).
\]

A dot now denotes differentiation with respect to the common gap. The correction to propagation of the entrance derivative plus \(\dot G_i V_i\) has norm bounded by \(C_i\|\dot X_i\|\), with

\[
 C_i=\frac{.325}{1-.325 A_i}\frac{K_i}{Z_i}(.325+A_i),
 \quad A=(.051,.246),\quad K=(.579,.637),\quad Z=(.971,.895).
\]

Indeed \(|\dot L_i|\le .325\|\dot X_i\|/(1-.325 A_i)\), and the glass-minus-air slope equals \(-k_i(u_i+q_{i-1}/H_i)/z_i\). Passive plates have no correction. For the first active element, \(\|\dot X_1\|\le.051\), with zero if it comes first. Its correction is below .004. The second active entrance derivative has norm below .492 for every placement. Thus \(|\dot L_i|<1\) at both stages, so the axial clearance \(3+G_i-L_i\) increases whenever \(G_i\) is the common gap. Final-screen clearance is already strict. These estimates and the preceding entrance-height bounds preserve validity throughout the increase.

For slots 1 and 2 the signed derivative is at least \(.037+.284-.246 C_2>0\). For slots 1 and 3 it is at least \(2\cdot.037-.492 C_2>0\). For slots 2 and 3 it is at least \(-.051+.112-.004-.301 C_2>0\), using the improved first-kick bound. Thus the gap is 15 at every maximum. Screen differentiation gives \(n\cdot V_2>.284\), so the screen is 200 as well. At these settings **the entire closed band of relative angles between \(-\pi/2\) and \(\pi/2\) is strictly valid**. This is a saturated set with fast diagonal circle and a slow sweep of the relative angle. Every selected spot is in the interior of this band.

### 5.3. The band has interior in the image plane

We need two differential facts. At every selected contact the phase Jacobian has rank at least one. Somewhere in the band it has rank two. Here are uniform estimates proving both.

The kick bounds at the chosen contacts imply \(b_1>.073,\ b_2>.080\) at **all** phases of the same hardware. Indeed \(I_i+S_i\le N_i+1+.325(.238+.445)\) yields \(k_i\ge.899(N_i-1)\), and the upper kick bounds give the other direction. In this subsection derivatives are with respect to the two face angles measured in radians. Scale the two derivative columns by \(1/b_1,1/b_2\), with the factors evaluated at the point of differentiation.

From the kick quadratic \((1+r_i^2)k_i^2-2 I_i k_i+N_i^2-1=0\) we have \(dk_i=-k_i\,dI_i/S_i\). Differentiating the momentum after the second kick, its two scaled columns differ from \(e_1^\perp,e_2^\perp\) by less than .18 and .104 respectively. For the first column the bound is

\[
 \frac{.325\cdot.05}{.893}+
 \frac{.207}{.750}(.325+.246)\cdot1.019<.18 .
\]

The first term is the first kick's relative derivative error. The second uses \(|d I_2|\le(.325+.246)\|d q_1\|\) for variation of angle one. The second column error is at most \(.325\cdot.238/.750<.104\). Thus at perpendicular phases the smaller singular value of this scaled momentum derivative exceeds .79.

The final spot equals

\[
 E_2+(D-u_2\cdot E_2)V_2+d_0\,q_2/\sqrt{N_0^2-|q_2|^2}.
\]

Here \(D\ge200\) is the downstream air length between nominal planes. A downstream flat plate has \(d_0=3\) and index \(N_0\), or take \(d_0=0,N_0=1\) in its absence. The derivative through \(q_2\) multiplies the momentum columns by a symmetric positive matrix with least eigenvalue above \(200-.325\cdot18.5\). This follows from the positive derivative of \(q/\sqrt{N^2-|q|^2}\), which dominates the identity when \(N=1\).

The remaining position and exit-height terms are small enough even after scaling. For angle one, the derivatives of first exit position and first exit elevation have norms below .143 and 2.85, since
\[
 E_1'=(u_1'\cdot E_1)q_0/I_1,\qquad (u_1\cdot E_1)'=(u_1'\cdot E_1)H_1/I_1.
\]
From there the flight to the second entrance spans at most 36 mm, with the slope derivative norm bounded by \(.971^{-3}\) times the momentum derivative. Thus
\[
 \|X_2'\|/b_1
 \le(.143+2.85\cdot.246)/.073+36\cdot.971^{-3}\cdot1.019<53 .
\]
Differentiating the second exit expression gives
\[
 \|E_2'\|/b_1\le
 (1+.238\cdot.325/.893)53+
 \frac{3+.325\cdot16.23}{.893}
 (1+.238\cdot.571/.893)1.019<70 .
\]
Hence the first scaled remainder column has norm below \((1+.325\cdot.498)70<82\). For angle two, the entrance state is fixed. The second scaled remainder is bounded by
\[
 \frac{.325\cdot18.5}{.080}
 \left((1+.325\cdot.498)\frac{.238}{.893}+.498\right)<62 .
\]
The second column cannot vanish anywhere on the band because its momentum contribution alone has norm at least \(200-.325\cdot18.5\), using its unit component along \(e_2^\perp\). At perpendicular phases the least singular value of the main part exceeds \(.79(200-.325\cdot18.5)>\sqrt{82^2+62^2}\). Rank two persists into the open band by continuity. The inverse function theorem gives nonempty interior in the spot image.

### 5.4. A generic obstruction and a finite target

Choose the sixteen directions in the stated open cluster outside the following null set. A finite two-active trajectory has 15 continuous parameters relevant here. There are two slopes, three indices, two distances, four source parameters, two starting phases and two advances. Translation does not enter the derivative. Slot placement is a finite choice. Let \(J\) be the two-by-two phase Jacobian of the analytic continuation and \(f(t)\) its determinant along that trajectory.

If \(f\) is **not identically zero**, every zero on \([0,1]\) has finite multiplicity. At a selected positive support the contact lies inside the strictly valid band, hence \(n_j^\top J=0\) by local unrestricted maximization over the two phases. The second column is nonzero by Section 5.3. Therefore the normal is determined up to sign by that column. At a zero of multiplicity \(a\), the equation \(f^{(a-1)}(t)=0\) has nonzero derivative in \(t\). For sixteen selected times of fixed multiplicities the sixteen equations have invertible diagonal derivative in the sixteen times, including contacts at endpoints by analytic extension. Locally, all those times are smooth functions of the 15 parameters. This gives a countable cover for the stratum of fixed multiplicities by second countability. The joint set of possible sixteen normals is contained in a countable union of smooth images of subsets of dimension 15 in a 16-dimensional angle box, hence has measure zero by local Lipschitz covering. Take the union over multiplicities, signs and slot choices. This is still null and is independent of the maximizer chosen. Select a direction tuple outside it, then select one maximizing tuple of spots and hardware.

Let \(B\) be the image of the whole closed band for this maximizing hardware. It is compact and has interior. For **any** hardware setting \(\theta\) in a two-slot placement let \(C_\theta\) denote the image of all critical phases of its analytic continuation, including the whole phase torus if the determinant is identically zero there. Each \(C_\theta\) has planar measure zero. One elementary proof covers the torus by squares of side \(s\). A square containing a critical point maps into a rectangle of length \(O(s)\) and width \(O(s^2)\) by Taylor expansion at that point and rank at most one there. The sum of the areas tends to zero. The graph of these compact sets is closed by continuity, compactness of phases and the determinant condition.

There is a constant \(a>0\) such that no translated \(C_\theta\) comes within \(a\) of every point of \(B\). Otherwise take a convergent subsequence of hardware and translations, bounded because all spots are bounded. Closedness would put all of \(B\) inside one translated critical image. Choose a rational \(0<e<a/3\). Take a finite \(e/2\)-net of points **in** \(B\), and add the 32 points
\[
 P_j^+=X_j^+ + e n_j,\qquad P_j^-=X_j^- - e n_j.
\]

The saturated band fits these data within \(e\). Theorem 1 supplies finite scans approaching this value. Conversely, every finite scan fitting at \(e\) must realize each of the sixteen signed widths at least as large as in the maximizing tuple by projecting the paired target-disk constraints. Translation cancels. Since the sum is maximal, equality holds in every projection and all selected phases are support contacts for another maximizing tuple. A smaller error would strictly improve the sum. The generic normal choice rules out trajectories with \(f\) not identically zero. The remaining trajectories lie entirely inside a translated \(C_\theta\), and their \(e\)-coverage of the net would put all of \(B\) within \(3e/2<a\) of that critical image. This is impossible. ∎

The universal consequence is that simply closing the phase family, taking non-strict travel, or driving a sequence of gap tests to zero cannot settle exact attainment in general. An additional contact argument is essential. The theorem does not assert undecidability, a lower bound for a particular exact algorithm, or nonattainment for every tolerance.
