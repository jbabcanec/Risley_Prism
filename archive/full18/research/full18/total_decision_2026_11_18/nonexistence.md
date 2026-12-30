# A finite, independently checkable proof for every empty optical graph

Fix the physical prior, a finite rational timed planar record and a rational componentwise tolerance. Build the graph for these inputs. Its real solutions are precisely the allowed scanner and ray assignments. The construction below applies to every finite conjunction of rational polynomial equalities, weak inequalities and strict inequalities. Its checker uses integer and rational arithmetic throughout. [Scanner graph](optical_graph.py) · [Proof search and checker](nonexistence.py)

## The equivalence that removes the boundary obstruction

Write each atom as \(p_i=0,\ p_i\ge0\), or \(p_i>0\). Give each inequality its own fresh real variable \(s_i\). Define

\[
 f_i=
 \begin{cases}
 p_i & (p_i=0),\\
 p_i-s_i^2 & (p_i\ge0),\\
 p_i s_i^2-1 & (p_i>0).
 \end{cases}
\]

The projection of the simultaneous real zero set of the \(f_i\) is **exactly** the original feasible set. The extensions at a feasible point use \(s_i=\sqrt{p_i}\) or \(s_i=1/\sqrt{p_i}\), respectively. Conversely the strict equation forces a nonzero slack and \(p_i=1/s_i^2>0\). These extra variables can diverge near excluded endpoints. The proof permits unbounded domains.

**Certificate theorem.** The graph is empty if and only if there exist finitely many \(a_i,b_j\in\mathbb Q[X,s]\) and \(c_j\in\mathbb Q_{>0}\) with the polynomial identity

\[
              -1=\sum_i a_i f_i+\sum_j c_j b_j^2 .
\]

Evaluating this identity at a common real zero proves soundness. For completeness, suppose there is no identity. Then \(-1\) is not a sum of squares in the quotient \(\mathbb Q[X,s]/(f_i)\), since an unweighted identity would suffice. By the real prime ideal theorem a prime quotient has an orderable fraction field. In its real closure the residue classes of \(X,s\) solve every \(f_i=0\). Existence is a first-order sentence with rational coefficients. Completeness of the theory of real closed fields transfers its truth to \(\mathbb R\). This proves the converse and explains why the certificate coefficients can be rational even if all physical solutions of a different input would require irrational coordinates. The same argument also handles the zero ring, in which an ideal identity exists immediately.

The checker reconstructs each lifted equation from the input graph, multiplies out the proof, and compares every monomial coefficient. An unlifted shortcut admits scalar multiples of atoms and positive weighted polynomial squares. Equality multipliers may have either sign, inequality multipliers must be nonnegative. An identically negative constant proves emptiness. An identically zero constant also proves emptiness when a strictly positive atom has positive weight.

## Why search eventually produces a finite proof

The search first checks inexpensive signed identities. A small exact linear-algebra pass tries low-degree ideal multipliers and monomial squares on small systems. The general tier enumerates two types of rational polynomial columns.

- Each \(X^\alpha f_i\) is an ideal column with an unrestricted rational weight.
- Each \(b^2\), for every integer polynomial \(b\), is a square column with a nonnegative rational weight.

The theorem gives a finite representation of the target polynomial \(-1\) using these columns. Denominators of a rational square base can be absorbed into its positive rational weight. Split an unrestricted ideal column into its two possible signs for the following argument. Inside the finitely many monomial coordinates of a representation, a nonnegative combination can be reduced to generators that are linearly independent. Indeed, a rational linear dependence allows a multiple of that relation to be subtracted until one of its positive weights vanishes, preserving the target and all other weights' nonnegativity. Returning each ideal column to its original sign gives an independent subset of the enumerated columns.

Finite lists of natural numbers encode monomials and integer polynomials. Every required column occurs at some finite index. Positive integer bit masks enumerate every finite nonempty set of such indices. A finite rational Gaussian elimination on each independent subset checks whether it spans \(-1\) with the required signs and recovers all weights. The certificate passes the separate polynomial identity checker before emission. A feasible graph yields no refutation. The iterator yields control after each finite search slice, so an algebraic witness enumeration can run alongside it. This is a termination proof on infeasible inputs. The bit-mask schedule can be much too expensive for direct use on optical data.

## Boundary and tampering controls

For \(x>0,\ -x^2\ge0\), the infimum of the residual \(|x|\) over admissible \(x\) is zero and its requested zero-error fit is unattained. Closing the strict inequality admits \(x=0\). The generic search finds the following certificate for the original open problem. Put \(f_0=xa^2-1,\ f_1=-x^2-b^2\). Then

\[
      -1=(1+xa^2)f_0+a^4 f_1+(a^2 b)^2.
\]

The checker rejects the proof after closing the guard, dropping the final square, or replacing its exact weight with a float. This model-independent control exercises the same mechanism used for the graph's strict Snell and traversal tests. It makes no assertion that a particular optical range endpoint is unattained.

For a full optical graph, take two readings \((0,0),(3,0)\) at the exact time \(-7/13\) with \(\epsilon=1\). The graph shares the screen coordinate \(X\) at equal times. The two observed bounds \(1-X\ge0,\ X-2\ge0\) sum to \(-1\). Moving the second observation to \((2,0)\) makes the two closed bands touch and causes replay to reject the old proof. A flat scanner with horizontal source offset \(1\) attains both closed bounds. The negative certificate covers every scanner in the full prior. This control exercises the graph-to-checker interface separately from the general completeness proof. [Reproduce all checks](nonexistence_replay.py)

### Contact inside an optical graph

A third control uses an actual surface-traversal boundary. At \(t=0\), condition the first exit face to meet the second entrance at the hit point. Let \(A\) denote the first air flight, \(Z\) its positive axial momentum and \(T\) the tilted exit height relative to the reference exit plane. The original next-plane equation is \(P=AZ+T-g=0\). The added contact equation is \(C=T-g=0\). With the two strict-to-equality slacks, \(f_A=Aa^2-1\) and \(f_Z=Zb^2-1\), coefficient collection gives

\[
       -1=f_A+Aa^2 f_Z - a^2b^2P+a^2b^2 C .
\]

This contact really occurs in the weak optical graph. Choose the single reading \((0,0)\) with component tolerance \(200\). Set \(t_x=5/12,\ b_x=17/4,\ r_1=1/4,\ g=2,\ d=50,\ n_1=5\sqrt{17}/13\), set \(n_2=n_3=3/2\), and set the remaining native coordinates to zero. These values lie in the native priors. The incident transverse momentum is \(5/13\) and the first glass axial momentum is \(20/13\). After five axial units the hit lies at

\[
 b_x+6t_x+5\frac{5/13}{20/13}=8,\qquad T=(1/4)8=2=g .
\]

This leaves zero air flight. The physical outgoing branch has \(B=10/13-Z/4\), with \(B^2+Z^2=1\) having a root \(1/2<Z<1\). Then \(Z-B/4>0\). The two remaining flat prisms preserve the external direction. Their glass momenta have axial component greater than \(1\), and all remaining transverse slopes have magnitude below \(2\). Their combined axial lengths are \(5+53\), so the screen coordinate has magnitude below \(8+2(5+53)<200\). The contact and data are therefore attainable upon changing just the one zero air flight from strictly positive to nonnegative. Replay accepts the four-equation identity on the strictly conditioned graph and rejects it on both the weak graph and the unconditioned graph. The unconditioned wide-band record itself also admits a flat scanner.

Running `python research/full18/total_decision_2026_11_18/nonexistence_replay.py --weak-model` from the repository root additionally reconstructs every coordinate at that point in exact real-algebraic arithmetic. Of the 162 original graph atoms exactly the first strictly positive air-flight guard fails, with flight equal to zero. This optional point replay uses the same local exact algebraic arithmetic dependency as the model accelerator. All negative identities replay with the Python standard library.
