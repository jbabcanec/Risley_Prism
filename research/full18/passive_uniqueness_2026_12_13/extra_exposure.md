# Nine positions and a tenth exposure at a freely chosen time

December 13, 2026. A timing consequence of [the seventeen-position theorem](README.md). This argument gives a small **number** of observations. The separation in position space can be arbitrarily small.

## Theorem

Use the same three-prism physical model and either prior in Theorem 1. Measure both coordinates at **any nine fixed distinct real times**. In any fixed bounded time interval, **all but finitely many choices of one additional timestamp** make the ten-position experiment generically globally identifying. In particular one may choose the tenth time after the first nine. The exceptional choices of time are independent of the unknown scanner. For each good choice the exceptional scanners may depend on that choice.

Here and throughout, admissibility is required at the measured times. No transmission is presumed between them. For the tenth exposure **one generic fixed scalar projection** of its position also suffices, with a possibly different finite set of exceptional times. This last statement uses a generic projection chosen before the time. In contrast, fewer than nine paired samples cannot be generically identifying since a map from an 18-dimensional open domain to fewer than 18 coordinates cannot be locally one-to-one there.

The proof leaves the finite bad set unspecified. Whether ten consecutive equally spaced readings suffice remains open. For a fully specified schedule the seventeen-position theorem is the direct statement. The [fold argument](fold.md) shows why nine alone cannot give generic global uniqueness.

## 1. Nine paired positions leave only finitely many candidates generically

The [Taylor determinant for nine arbitrary times](clocks.md) proves generic rank 18 of the first-nine map \(F_9\). On the original clock there is also a direct check. In the notation of [the rank proof, §§1–2](rank_bridge.md), take the first 18 rows of \([U,DP]\). Its determinant is \(651\bmod 1009\), checked by [the same rational script](check_rank_bridge.py). At the specified normalized amplitudes the three phase variations are exactly columns 7 through 9 of \(U\) in zero-based numbering, so \(DP\) consists of columns 22 through 24 of the larger matrix. These are precisely the scaled ordinary Jacobian columns for the three advances.

The map is definable in the structure described in §3. Removing the images of the rank-deficient locus, prior faces and any other fixed lower-dimensional definable parameter defects leaves discrete definable fibers, hence finite ones. The removed images have dimension at most 17 and so do their preimages on the regular locus by local invertibility.

## 2. Two different candidates cannot agree at every possible extra time

An important issue here is that a scanner transmitting at the first nine times could fail at other times. Use the seventeen **auxiliary** ticks \(k/20,\ 0\le k\le16\), irrespective of when the actual nine exposures occurred. We temporarily use the *complex algebraic* continuations, without interpreting them as physical rays. No auxiliary positions are measured.

Fix the entrance point \(p_0\), direction \(q_0\), shared \(H_1\) and other hardware. At any further tick there are five successive quadratic roots. The [independence lemma](independent_roots.md) implies that, at a generic hardware point, **every combination** of root choices at the seventeen ticks belongs to the same irreducible algebraic graph as the physical germ. In particular root choices at earlier rows can be held fixed when extending a record. For this assertion use the independent coordinates \(q_0,p_0,G_j=n_j^2\) of that lemma. The physical parameter chart maps onto a real open set in these coordinates, and the first axial glass root is shared.

We may remove a fixed lower-dimensional set of hardware so that all the following hold simultaneously at those seventeen ticks.

- Every root choice has nonzero divisors in the explicit ray formulas.
- Every lift lies where the rational inverse of Theorem 1 is defined and the three initial slope vectors are nonzero.

Indeed the bad set in the irreducible graph is a proper algebraic subset. Its projection has dimension at most 17. The root tower is monic and finite before the divisions. The various denominators are generically nonzero since they are so on the physical germ. This removal applies even when later real transmission fails. Remove the corresponding first-nine images as in §1, so *all* candidates of a retained record satisfy the two conditions.

Take two different physical first-nine candidates \(\theta,\theta'\). At some auxiliary tick \(k\in\{0,\ldots,16\}\), the two finite sets of possible complex screen vectors, with \(H_1\) fixed for each candidate, must be disjoint. Otherwise choose a common vector at each of the seventeen ticks. They give identical seventeen-row records on the algebraic graph. The polynomial identities of Theorem 1 force identical face vectors, distances, squared indices, first internal slope and entrance position. The physical sign and alias conventions on the auxiliary 20 Hz clock then give \(\theta=\theta'\), a contradiction.

For that pair choose a real linear functional \(L\) separating the two disjoint finite sets of complex vectors at this one tick. Only finitely many projective directions are forbidden. At variable real time \(t\) form the product
\[
 R(t,L)=\prod_{\alpha,\beta}
   \left(
       L(A_\alpha(t))B'_\beta(t)-L(A'_\beta(t))B_\alpha(t)
   \right).
\]
Here \(A/B\) is the screen vector after clearing denominators, \(\alpha\) ranges over all 32 sign choices of the five roots for the first candidate and \(\beta\) over those of the second. The shared \(H_1\) is held fixed. The root radicands in [optical equation (1)](optical_rigidity.md) use only the constant divisors \(1+a_j^2\) after \(H_1\) is fixed. Position denominators can all be cleared in \(A,B\). Taking each pair of signs from the outermost root inward therefore gives a polynomial in the instantaneous face components, with fixed coefficients depending on the two candidates. Equivalently this is a product of quadratic norms. It remains defined where individual branches are singular.

Thus \(R(t,L)\) is real analytic on the entire time axis, a finite sum of exponentials. It is nonzero at the separating tick, where all divisors are nonzero. Any common physical position at an additional time implies \(R(t,L)=0\). There can be only finitely many such times on a compact interval. In this step the projection \(L\) may depend on the pair because equality of full positions implies equality in every projection.

## 3. A single time choice works generically

Pointwise finiteness alone does not exchange the quantifiers over scanners and times. The required dimension argument is as follows.

- The set of retained distinct first-nine candidate pairs has dimension at most 18, since its projection to one scanner has finite fibers.
- Add the extra time in a fixed compact interval and impose physical admissibility and equality of the tenth position. This incidence set is definable in the real field with restricted analytic functions, \(\mathbb R_{\rm an}\). The speed and time ranges are bounded, so only restrictions of sine and cosine to compact intervals occur. All other operations are algebraic in suitable bounded charts, or definable by their graphs.
- The fibers over pairs are finite by §2. By the definable fiber dimension theorem the incidence set still has dimension at most 18. The set of times whose pair fiber has dimension 18 has dimension at most zero, hence is finite by o-minimality. At every other time the projection of the pair fiber to either scanner has dimension at most 17. Adding back the excluded first-nine exceptions leaves the same dimension bound.

For a fixed scalar reading at the tenth time, include the direction of \(L\) as one additional projective coordinate. For each pair, at most finitely many directions fail to separate the two finite sets at a disjoint tick. For other directions, the equality times are finite by the same product. Thus the set of bad direction/time combinations over one pair has dimension at most one. The total incidence dimension is at most 19. Direction/time pairs with a full-dimensional scanner ambiguity therefore have dimension at most one. For all but finitely many directions their time fibers are finite, as claimed.

These last steps use standard cell decomposition and dimension for \(\mathbb R_{\rm an}\). In particular a definable subset of the real line of dimension zero is finite. For a wholly rational schedule the scanner graphs also have the usual semialgebraic circle charts. No probability measure on scanners, errors or exposure times enters the result.

## 4. How to choose a separating exposure for a given finite fiber

The theorem concerns a time fixed in advance. There is also a constructive adaptive version on the original clock. Suppose a generic exact nine-position record is supplied in the [finite input model](../theory/global_inverse_completeness.md), and all compatible scanners have been isolated. If there is only one, stop. Otherwise enumerate rational times strictly after the last sample in a bounded interval starting at that sample. Require strict transmission and traversal for every candidate and a nonzero difference in the predicted position for every pair.

Such a time exists. Finitely many strict candidates have a common right neighborhood of the last sample on which they are all physical, by continuity. Only finitely many times there can tie any pair, by §2. Enumerate the rationals by increasing denominator so that every rational in the interval is eventually tested. On a rational clock the circle powers at each trial can be evaluated algebraically, keeping the correct roots by the known speed range. In particular a fractional power uses the unwrapped advance in the prior. These tests therefore terminate in principle.

For the chosen time let \(s\) be the least maximum-coordinate separation over pairs. Then \(s>0\), and an error strictly below \(s/2\) per coordinate **at the tenth exposure alone** cannot confuse any two candidates. The first nine readings were assumed exact. With noise in those nine readings the candidates can be continuous sets. Their predicted images would need separate enclosures.
