# Exact contact inside a specified safe region

[Arithmetic kernel](contacts.py) · [Tests](test_contacts.py) · [Limits of finite scans](closure.md) · [Earlier finite exposure lemma](../realizability_2026_12_22/finite_phase.md)

**Research draft, 22 December 2026.** A dense scan can miss an isolated phase forever. A smooth surface crossing has a different behavior. A long line with the correct limiting direction is forced to hit the surface exactly. We can combine these facts into a finite test.

## The question and the conclusion

Fix the optical settings other than phases and rates, and fix one camera translation. Let the allowed phase region be the whole torus in dimension \(d=2,3\), or a strip

\[
 U=[0,L]\times\mathbb T^{d-1},\qquad 0\le L<1,\quad\mathbb T=\mathbb R/\mathbb Z.
\]

The strip is expressed after a unimodular integer change of phase coordinates and rotation of the left endpoint. Every proper strip defined by a primitive integer character has this form. A nontrivial quotient sweep through a full turn gives the entire torus. All data are real algebraic in optical, screen and circle coordinates, including the endpoints. An endpoint **in turns** need not be algebraic.

Assume every phase in \(U\) has strict physical travel and its spot lies in the union of the closed tolerance disks. These assumptions can be tested by real algebraic quantifier elimination. For each target disk form the semialgebraic set

\[
 B_i=\{u\in U:\|F(u)+c-p_i\|_2^2\le e^2\}.
\]

An empty set gives immediate failure. The question is whether **some finite constant-velocity line segment entirely inside this region** meets all the \(B_i\). This gives the two directions of Hausdorff coverage at the original tolerance, with no allowance for excess error.

**Theorem, subject to the independence hypothesis below.** In dimension two there is a finite decision for this question. In dimension three the same holds whenever each nonempty \(B_i\) is finite or has dimension at least two. A strip of width zero reduces directly to the full torus of one lower dimension, with no extra dimension condition. The result allows time reversal, an arbitrary start, real rate ratios and any finite duration. Physical rate caps are met by time rescaling.

A negative answer excludes motion confined to this one region for these settings. It does not exclude other settings or trajectories allowed to leave the region. The theorem does not quantify over unknown hardware. An algebraic feasible family can contain transcendental choices, so testing one algebraic sample in each cell is unjustified.

## A chart for the isolated phases

For each finite hit set select one element. There are finitely many selections, obtained by algebraic decomposition of the same equations for every target. An answer is positive if any selection works. No enumeration of motor directions or winding numbers is needed. Only the finite sets force specific points. The infinite ones are retained intact.

Relative to the first selected point, express every coordinate difference in turns in a common rational basis
\(1,\gamma_1,\ldots,\gamma_s\). For a strip, unwrap the first coordinate on its specified interval **before** taking differences. The remaining coordinates can have any consistent lifts. The basis may be taken from the lifted turns and 1. Its unit exponentials are algebraic. The multiplicative relation lattice of the algebraic circle coordinates gives the rational linear relations modulo integers as in the [finite exposure lemma](../realizability_2026_12_22/finite_phase.md). For each lattice generator, certified approximations to the chosen arguments recover the exact integer in the relation by rounding inside a radius less than one half. This suffices by rational elimination.

The hypothesis used below is algebraic independence of the \(\gamma_j\) over the rationals. The same external complex Schanuel statement as in the finite exposure lemma implies it. Apply that statement to \(2\pi i\) and \(2\pi i\gamma_j\). All exponentials are algebraic, so the inputs have transcendence degree \(s+1\). This forces the desired independence. The torsion test, successful constructions and the proportional slow-time test do not require this transcendence input.

The program accepts the **coefficient chart**. It does not implement the preceding algebraic projection or chart construction. The first entry of a tuple is the coefficient of 1. Equality modulo one means that all nonconstant coefficients vanish and the constant coefficient is integral.

### A smaller external input suffices

For completeness of the tests it suffices to assume the **four exponentials statement** in [the verification report, FourExponentials](https://math.mit.edu/~drew/schanuel/#fourexponentials). This is an external input to this research draft. No part of the optical argument has been formally verified by that report.

Indeed, for any lift of the selected points, let the rates be \(v_j\) and the relative times \(t_i\). All \(\exp(2\pi i v_jt_i)\) are algebraic. A pair of rationally independent rates and a pair of rationally independent times would contradict the statement applied to \(2\pi i v_j\) and \(t_i\). Either the rates are rationally commensurate or the times are. In the strip use the rates \((1,\beta)\) and slow differences as times. In the torus a commensurate factor gives a primitive rational line. Its nonconstant coefficient rows or columns recover that line whenever they are present, by rational linear independence alone. Torsion is handled separately. This proves the same alternatives as the polynomial proof below.

Two useful reductions even without this input follow from [Waldschmidt, Theorems 8 and 10](https://webusers.imj-prg.fr/~michel.waldschmidt/articles/pdf/SurveyTrdceEllipt2006.pdf). If the entry differences use only one nonconstant basis turn, that turn is transcendental by Gelfond–Schneider applied to its logarithm ratio with a full turn. The polynomial proof then holds directly. Also, the six exponentials theorem forces commensurability on one side whenever the other has rational rank at least three. In particular three independent slow differences suffice on a strip. On a torus a lower bound on the rational rank of the rates is the row rank of the horizontal concatenation of all nonconstant coefficient matrices. Any rational rate relation annihilates each such matrix. The column rank of their vertical stack likewise bounds the time rank from below. Beyond these arguments the only problematic pair of ranks is two and two.

## The strip

For constant first coordinate \(x\), the whole remaining torus is safe. In two dimensions a full turn meets every hit set with a point over that same \(x\). This is a single semialgebraic fiber test. In three dimensions, if a finite selection is present, all its slow coordinates must coincide and fix \(x\) to an algebraic circle value. Apply the two-dimensional torus test on that fiber, retaining the selected points as singleton constraints. When no finite set is present and \(L>0\), the crossing construction below always works under the dimension hypothesis. Width zero is just the lower-dimensional torus problem. These steps include stationary lines.

A nonconstant first coordinate cannot wrap through the missing arc. Reverse time if needed. A line can be extended to the entire interval, preserving safety. It has fast coordinates

\[
                       y(x)=\alpha+\beta x\pmod1.
\]

For the chosen points subtract the first, giving real slow differences \(d_i\) and fast differences \(f_i\) modulo one. Fitting the points is equivalent to \(\beta d_i=f_i\bmod1\). The first point fixes the intercept once \(\beta\) is chosen.

1. **All slow differences vanish.** The fast differences must vanish modulo one. If they do, slopes are unrestricted. The same freedom holds without selected points.
2. **The slow differences span one rational dimension.** Write \(d_i=n_i\tau\) with a primitive integer vector \(n\). Choose integers \(a\) with \(a\cdot n=1\) and put \(z=\sum_i a_i f_i\). The exact test is \(f_i=n_i z\bmod1\) for every \(i\). Necessity follows by summing the equations. On success every \(\beta=(z+h)/\tau\), \(h\in\mathbb Z^{d-1}\), works for the selection.
3. **The slow differences span at least two rational dimensions.** For a fast coordinate every possible real slope \(b\) satisfies \((f_i+k_i)d_j=(f_j+k_j)d_i\) for integers \(k_i\). Interpret each entry as a rational linear form on \(X=(1,\gamma_1,\ldots,\gamma_s)\). Independence implies a homogeneous polynomial identity, since setting the first variable to 1 is injective on homogeneous polynomials of fixed degree. Two independent slow forms are relatively prime. The identity forces the corresponding fast form plus \(k_iX_0\) to be a constant rational multiple of its slow form, with the same multiple for all entries. Thus \(b\) is fixed by one nonconstant coefficient ratio. Check the entire congruence with that rational value. Apply this to each fast coordinate.

The first two successful branches give a family dealt with below. The last branch leaves **one rational-slope graph**. Check every remaining \(B_i\) on that graph. This is algebraic. For common positive denominator \(q\), set \(x=qt\) with \(0\le t\le L/q\). The fast slopes in \(t\) are integers. Use complex powers on the unit circle, selecting the \(q\)-th roots corresponding to division of the specified unwrapped arguments by \(q\). Ordered circle sectors distinguish the roots, including the convention of zero argument at 1. The intercept is algebraic by the same operation.

## The entire torus

Let \(F\) now denote the \(d\)-by-\(n\) matrix of the selected relative turn coordinates. A line hits these points exactly when some integer matrix \(N\) makes \(F+N\) have rank at most one. Negative or repeated elapsed times cause no difficulty. Enlarge the interval to contain zero and all chosen times, then move the start to its left endpoint.

Write \(F=A_0+\sum_j\gamma_j A_j\) with rational matrices. Independence applied to the homogeneous two-by-two minors implies that **every** linear combination of \(A_0+N,A_1,\ldots,A_s\) has rank at most one. Such a space has a common row line or a common column line. Indeed, the sum of two rank-one outer products with independent left factors and independent right factors has rank two. Fix a nonzero product. Every other product shares one of its lines, and two products sharing only opposite lines with that product would have rank-two sum with one another.

If any nonconstant coefficient occurs, the following two tests exhaust the possibilities.

- For a common row line take the primitive integer vector \(n\) parallel to any nonzero row of any \(A_j\), \(j>0\). Use the same Bézout calculation as for the strip to test \(F_{\cdot i}=n_i z\bmod1\). Success gives integer times and velocities \(z+h\) for all integer vectors \(h\).
- If that fails, the only possible column line is the primitive integer direction \(m\) of any nonzero column of any \(A_j\), \(j>0\). Apply the transposed Bézout calculation to check \(F_{\cdot i}=m t_i\bmod1\). Success leaves exactly one circle coset through the first selected point. Its entire turn is safe. Test the remaining hit sets on it by integer powers and real algebraic projection.

**Rational differences.** Let \(D\) be the least common denominator of the entries of \(F\), \(R=DF\). An integer lift of rank at most one exists exactly when \(R\equiv v w^{\mathsf T}\pmod D\). A rank-one integer matrix is the product of a primitive integer column with an integer row, which proves necessity after scaling. Sufficiency follows from velocity \(v/D\) and integer times \(w\). The all-zero residue case is immediate.

There is a short test over the possibly composite modulus. Construct a row \(w^{\mathsf T}\) in the row span of \(R\) primitive modulo \(D\). Start with the first row. For each following row \(r\), put \(g=\gcd(D,w_1,\ldots,w_n)\). Start \(t=D\) and repeatedly divide by \(\gcd(t,g)\) until coprime. Replace \(w^{\mathsf T}\) by \(w^{\mathsf T}+t r\) modulo \(D\). At every prime divisor where the old row is already nonzero it is unchanged modulo that prime. Else the new row is nonzero modulo that prime whenever \(r\) is. Minimality of \(D\) therefore gives a primitive final row.

Find \(a\) with \(w^{\mathsf T}a\equiv1\pmod D\). Test just \(R\equiv(Ra)w^{\mathsf T}\pmod D\). If \(R=v b^{\mathsf T}\) modulo \(D\), then \(w^{\mathsf T}=c b^{\mathsf T}\) and \(c(b^{\mathsf T}a)=1\) modulo \(D\), proving necessity. The test itself supplies sufficiency. No residue search or prime decomposition is used by the kernel.

## Why the families hit all remaining sets exactly

In a full torus, each remaining semialgebraic set of dimension at least \(d-1\) contains a regular hypersurface patch. For a positive-width strip an interior patch can be chosen with a transverse **fast** vector unless the relevant patch is confined to a fiber. To see this, an open subset allows a freely chosen patch. On a smooth hypersurface where all fast vectors are tangent everywhere the slow coordinate is locally constant. A hypersurface lying in a fiber contains an open subset of that fiber. This also deals with patches on either end of the strip.

In the fiber case a strict disk hit implies a relative neighborhood by continuity, giving an interior patch. Otherwise the squared distance equals \(e^2\) on an open subset of that fiber. It is analytic on the whole connected fiber by strict traversal and the angular margins. It is identically \(e^2\) there. Every crossing graph therefore hits the disk. This use of optics matters for boundary contacts.

For the other finitely many sets choose one interior regular patch each. In the fast space of dimension \(r\) choose linearly independent integer vectors \(b_1,\ldots,b_r\) with \(b_r\) transverse to each chosen patch at one point. This avoids a finite union of proper hyperplanes. For the whole torus all coordinates are fast. In the families above take

\[
                   h_N=\sum_{j=1}^r N^j b_j.
\]

The selected finite contacts are retained exactly. If there are none, or just an unrestricted anchor, use the same velocity perturbation about any fixed slope with an appropriate intercept. On every fixed interior parameter subinterval the fast coordinates become uniformly distributed in the weak sense. For a nonzero fast Fourier character the velocity dot product diverges in absolute value by the leading nonzero term. The integral tends to zero even with a moving intercept. On a strip this gives product measure with ordinary slow progress by the same integration for characters involving the slow coordinate. Use a padded time interval for the full torus, so all chosen integer times and zero are included in its interior.

Weak convergence guarantees visits near each patch in the interior. To upgrade proximity to actual incidence, shrink a patch about its transverse point. In a local lift, all lines through a sufficiently small open ball there, in directions sufficiently near the limiting unit direction, cross the patch within a fixed small distance either forward or backward. This follows from the nonzero normal derivative and opposite signs of a local defining function on the two ends of a short segment. The normalized velocities converge up to sign to the chosen fast direction and their norms diverge. Visits in a fixed interior subinterval thus allow that displacement without leaving the observation interval. There are finitely many patches. One sufficiently large finite \(N\) hits them all.

This is a terminating yes/no argument. It gives no practical uniform bound on \(N\). A one-dimensional contact curve in a three-dimensional torus can be missed by nearby lines, so the transverse argument does not resolve that situation.

## What the code returns

The functions **strip** and **torus** in [contacts.py](contacts.py) take selected isolated contacts in a shared coefficient chart. For an empty selection they return unrestricted family status. The caller knows the ambient dimension. The strip function concerns only graphs with changing slow coordinate.

| Result | Meaning for that selection |
|---|---|
| FAMILY | The isolated points are compatible with the dense family construction. The remaining sets must satisfy the dimension and safety hypotheses. |
| DIRECTION | Only a rational slope graph or one circle coset remains. Its intersection with the other sets still needs checking. |
| INCOMPATIBLE | There is no lift of the specified kind for these selected points. |

The finite tests of nonemptiness, dimension, algebraic point extraction, vertical alternatives and remaining graph intersections are mathematical reductions. The arithmetic code alone cannot certify a new image. The [rational nonattainment example](closure.md) illustrates why DIRECTION matters. Its required phase points force the diagonal coset, which misses an interior target disk.
