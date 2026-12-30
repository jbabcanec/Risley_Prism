# Recovering the relative clock from an unordered record

December 13, 2026. Research argument conditional on the [seventeen-position theorem and its algebraic proof](../passive_uniqueness_2026_12_13/README.md). The new determinant below checks a local algebraic fact. The other steps are written proofs.

## 1. Statement

Use the coupled three-prism vector Snell model from the [report](../REPORT.md). For each rotor the instantaneous signed face slope is
\[
 u_j(k)=a_j e(\phi_j+k\omega_j),\qquad
 e(x)=(\cos x,\sin x).
\]
Here \(a_j\) is the signed tangent of the wedge angle. Positive magnitude with a full phase circle is equivalent away from zero after absorbing the sign. The step \(\omega_j\) is in radians per tick. All three phase and step variables may range over full circles. Restrictions of the earlier priors are allowed. The optics are checked only at the observed ticks.

**Theorem.** Fix two lists \(k_1,\ldots,k_m\) and \(l_1,\ldots,l_m\) of distinct integer ticks with \(m\ge18\). The record from the first clock, in the displayed row order, generically cannot be explained on the second unless
\[
                         l_i=A+B k_i,\qquad B\ne0 .             \tag{1}
\]
When (1) holds, the sampled face vectors and nonrotating optics are generically unique. An alternative must implement those same faces at the matched ticks. Clock aliases and any applicable phase or speed restrictions must still be checked.

The same conclusion holds simultaneously against any **finite** list of proposed clock patterns, including arbitrary permutations of one clock pattern. Generic means outside a set of dimension at most 17 in an 18-dimensional model, in algebraic coordinates. For a countable list, such as integer gaps without a bound, one gets a countable union of exceptional sets of measure zero, with no finite search guarantee.

**Corollary.** A generic exact *unordered* set from at least eighteen consecutive, equally spaced exposures determines the order up to reversal. An affine bijection of \(\{0,\ldots,m-1\}\) is either the identity or \(k\mapsto m-1-k\). Marking the first point removes that reversal. With full initial phases and symmetric motor limits reversal itself is feasible. Restricted initial phases can sometimes rule it out. No claim is made that eighteen is minimal.

If gaps are known only to be integer multiples of a clock tick, normalize by subtracting the least tick and dividing by the greatest common divisor of all differences. The normalized gaps are generically determined up to reversal, within the same finite or countable comparison convention. Unknown real gaps without a common clock are a different question.

## 2. A single tick over the quadratic tower

Use \(p_0,q_0,H_1,G_2,G_3,g,d\) for entrance point, transverse direction cosine, first axial glass momentum, the next two squared indices, common gap and screen distance. In particular \(G_1=H_1^2+q_0^2\). Include the three slope magnitudes and three phase and step pairs in circle coordinates. Let \(K\) be the complex field of rational functions of these hardware coordinates, before adjoining sample roots. Squared norms use the bilinear dot product when complexified.

At one tick put
\[
 X=(I-(q_0/H_1)u_1^T)^{-1}(p_0+3q_0/H_1),\qquad
 M=q_0+H_1 u_1 .
\]
These are the first exit point and the transverse tangential invariant. The fourteen effective coordinates are
\[
       \mathcal A=(X,M,u_1,u_2,u_3,g,d,G_2,G_3).               \tag{2}
\]
They are algebraically independent. Indeed at fixed nonzero \(H_1\) and given \(M,u_1,X\) one can solve for \(q_0\) and \(p_0\) directly. Each slope has free magnitude and instantaneous angle. The missing coordinate of the fifteen instantaneous inputs is a genuine single-tick freedom.

Set \(D=1+u_1^2,\ c=M\cdot u_1\). The first stage gives
\[
 E_1^2=c^2+D(1-M^2),\quad Z_1=(c+E_1)/D,\quad
 q_1=M-Z_1u_1,\quad p_1=X+(g-u_1\cdot X)q_1/Z_1 .
\]
These follow from \(q_1+Z_1u_1=M\) and unit length. The remaining stages use the [ordinary optical equations](../passive_uniqueness_2026_12_13/optical_rigidity.md). The five successive roots
\(E_1,H_2,E_2,H_3,E_3\)
give a degree-32 field \(L_i\) over \(K\) by [independence of the roots](../passive_uniqueness_2026_12_13/independent_roots.md). To see why the shared first root fits that lemma, start with \(G_1,q_0\), adjoin \(H_1\), then use \(H_1\) instead of \(G_1\) as a free coordinate. A subfamily of ticks has the product degree \(32^{\#\text{ticks}}\) over this same \(K\).

**Differential lemma.** If a variation of (2) with coefficients in \(K\) gives zero screen differential as an **element of \(L_i^2\)**, then the fourteen variations all vanish. Evaluating a single real point in the plane does not give fourteen independent observations. The lemma concerns algebraic identities over the hardware field.

For the proof, expand each output derivative in the 32 squarefree monomials in the indicated roots, ordered by the binary exponents with \(E_1\) the low bit. This gives a \(64\times14\) matrix over \(K\). The minor of the first fourteen rows of the horizontal component is generically nonzero. [check_instantaneous.py](check_instantaneous.py) proves this by the following exact specialization in the coefficient ring:
\[
 (X_x,X_y,M_x,M_y,u_{1x},u_{1y},u_{2x},u_{2y},u_{3x},u_{3y},
                      g,d,G_2,G_3)=(2,3,\ldots,15)\pmod {1009}.
\]
The determinant is \(627\bmod 1009\). This is an algebraic substitution into a rational determinant. There is no need to realize a scanner with these numbers.

For each new root \(R^2=b\), multiplication in the doubled basis is represented by
\[
             [R]=\begin{pmatrix}0 &[b]\\ I&0\end{pmatrix}.
\]
Before later doublings this matrix is repeated on the diagonal. Derivatives are coefficient vectors, with \(\partial R=[2R]^{-1}\partial b\). Products use \(\partial(xy)=[x]\partial y+[y]\partial x\), and quotients solve the differentiated product equation. In particular one differentiates the algebraic elements, not the entries of a varying multiplication table. The code checks each root relation and every required inverse in this algebra, which need not be a field after reduction. All matrices use signed 64-bit integers, entries are reduced after each operation, and each matrix product sums at most 32 products of residues below 1009. The determinant is therefore the reduction of a defined rational specialization, proving nonvanishing in characteristic zero. The generic basis remains independent over \(K\) by the product degree above.

## 3. Removing a row prevents dependence on its root signs

Suppose that a full-dimensional ambiguity exists between the two clocks. Outside lower-dimensional images of boundary faces and Jacobian defects, the [rank argument](../passive_uniqueness_2026_12_13/clocks.md) gives a local analytic correspondence of open parameter sets with identical records. Indeed on any smooth stratum of equal-record pairs the two parameter projections have injective differentials because both record Jacobians have rank 18. A stratum of dimension 18 therefore gives local diffeomorphisms on both sides. It suffices to argue on such a germ. Semialgebraic stratification is available in the circle charts because both clocks use integer powers.

Delete row \(i\). At least seventeen distinct ticks remain on **both** sides. From those output coordinates, the [rational reconstruction theorem](../passive_uniqueness_2026_12_13/README.md) on the alternate clock recovers
\[
    p'_0,\ r'_1,\ G'_1,G'_2,G'_3,\ g',d',\quad
                  u'_j(l_b)\quad(b\ne i)
\]
as rational functions on a dense open. The denominators can be taken nonzero simultaneously because only finitely many deletions are involved, and each side of the correspondence ranges over an open set. Thus these quantities belong to \(L_{-i}\), the compositum over \(K\) of all *other* tick fields. This works even if the retained tick differences have a common divisor.

Use squared slope magnitudes and the displayed nonrotating variables as local core coordinates on the alternate side. They are dimension twelve since \(r'_1=q'_0/H'_1\). For each retained nonzero face the differential of its angle is
\[
   d\phi'_j+l_b\,d\omega'_j
      = [u'_j(l_b),du'_j(l_b)]/(u'_j(l_b)\cdot u'_j(l_b)),
\]
where square brackets are the planar determinant. Two retained ticks give \(d\phi'_j,d\omega'_j\) by subtraction. This avoids selecting any global root of a step rotation. Differentiation in true parameters preserves \(L_{-i}\) by the differentiated root equations. Thus the Jacobian of the correspondence, and its inverse, have entries in \(L_{-i}\) for every \(i\). Angular derivatives in the true coordinates are the usual rotation vector fields, rational in the circle variables.

The simultaneous squarefree basis proves
\[
                         \bigcap_i L_{-i}=K .
\]
In each omitted-field expansion all monomials using that tick's roots have zero coefficient. Omitting every tick leaves only the constant basis element. In particular the true parameter tangent vectors \(V_j,W_j\) obtained by varying only alternate phase \(j\) or alternate advance \(j\) have coefficients in \(K\). This is where the eighteenth observation enters.

## 4. How the clocks are related

Fix one pair \(V,W\) of these tangent vectors. At row \(i\) the alternate phase and advance derivatives are proportional with factor \(l_i\). Hence the true screen derivative in direction \(W-l_iV\) is zero. This holds as an algebraic germ in \(L_i\), because the variation has coefficients in \(K\) and the identity holds on an open parameter patch. The differential lemma now gives
\[
                     d\mathcal A_i(W-l_iV)=0
                          \quad\text{for every }i.              \tag{3}
\]

The distances and \(G_2,G_3\) are fixed by both variations, by using two distinct \(l_i\). The same holds for each slope magnitude by taking squared norms of the faces. Differentiating \(M\) gives
\[
       dq_0(W)-l_i dq_0(V)=
       -\big(dH_1(W)-l_i dH_1(V)\big)u_1(k_i).
\]
If the scalar affine in \(l_i\) is nonzero as a polynomial, all but at most one of the vectors \(u_1(k_i)\) lie on an affine line. In fact a vector affine in \(l\) divided by a scalar affine in \(l\) ranges in such a line. A real circle of nonzero radius meets a line in at most two points. The first faces are generically distinct, so the scalar must vanish identically. Both \(H_1\) and \(q_0\) are fixed by both variations. Using \(X\) in (3) then fixes \(p_0\) as well.

Consequently in the inverse local correspondence the true core depends only on the alternate core. Write its invertible angular Jacobian in \(3\times3\) blocks
\[
  \frac{\partial(\phi,\omega)}{\partial(\phi',\omega')}=
              \begin{pmatrix}A&B\\ C&D\end{pmatrix}.
\]
The angle part of (3) is
\[
                  B+k_iD=l_i(A+k_i C).                         \tag{4}
\]
For each matrix entry, these are the same scalar linear equations in four unknowns. A nonzero solution \((a,b,c,d)\) gives \(l_i=(b+d k_i)/(a+c k_i)\). A denominator vanishing at one \(k_i\) would force both affine polynomials to vanish there and thus proportionality, inconsistent with the distinct \(l_i\). Likewise \(ad-bc\ne0\). Any two solutions are proportional since two fractional linear maps agreeing at three distinct points agree everywhere. Choose a fixed rational generator of this one-dimensional space, possible since the equations are integral. It follows that
\[
                (A,B,C,D)=(aJ,bJ,cJ,dJ)
\]
for some invertible three-by-three matrix \(J\) varying on the germ.

Apply the inverse of the scalar two-by-two matrix to the true angular coordinates, in local radians. Their new derivative in the alternate angles is block diagonal with identical blocks \(J\). Independence of the two groups of variables forces \(J\) to depend only on the alternate core. Integration makes the original angular change affine with those blocks at fixed core. As in the [phase argument of the rank bridge, §5](../passive_uniqueness_2026_12_13/rank_bridge.md), the block entries are rational numbers. Indeed the correspondence in circle variables is locally semialgebraic, and a nonzero constant times \(z^\alpha\) algebraic on a germ forces \(\alpha\in\mathbb Q\) by linear independence of distinct powers. Continuity makes these matrices constant on a connected patch.

At row \(i\) the instantaneous true angles therefore have the form
\[
        \phi+k_i\omega=(a+c k_i)J(\phi'+l_i\omega')+\gamma_i
\]
with \(\gamma_i\) fixed at fixed alternate core. The [optical rigidity lemma](../passive_uniqueness_2026_12_13/optical_rigidity.md) applies to this identity on a three-angle germ. It forces \((a+c k_i)J=I\) and equality of the actual faces and nonrotating settings at that row. Two distinct \(k_i\) force \(c=0\). This proves (1) and the claimed equality of sampled optics. Conversely (1) permits the same sequence by a phase change and speed rescaling when those changes obey the constraints. All actual speed representatives must still respect the prior and the [clock aliases](../passive_uniqueness_2026_12_13/clocks.md).

## 5. Scope and replay

A full-dimensional stratum of counterexamples is impossible by the proof. Taking the relative closure of the remaining bad record image preserves the dimension bound of 17. Finite unions over competing schedules preserve that bound. This is an exact generic identification theorem. It supplies neither a fast sorting algorithm nor a uniform separation between permutations under noise.

Run the arithmetic check from the repository root with Python and NumPy.

~~~powershell
python -B research/full18/clock_invariance_2026_12_13/check_instantaneous.py
~~~
