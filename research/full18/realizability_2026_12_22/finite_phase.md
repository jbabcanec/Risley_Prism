# Unlimited waiting when the relative phase records form a finite set

December 22, 2026. Research argument for the [December hardware ranges](../proof_search_2026_12_03/TARGET.md). The result uses the complex Schanuel statement specified below. This argument has not been machine checked.

**Corollary.** Suppose the allowed relative phase records form a finite set after eliminating the common static scanner and the first orientation. Then feasibility with arbitrary strictly increasing exposure times and no upper limit on duration is decidable, even for zero error or exact contact with a closed tolerance band. A positive decision constructs a scanner and a schedule. Finiteness is itself decidable.

This concerns a projection of the feasible set. The static hardware may still have infinitely many possible values. A positive-dimensional phase projection requires further work.

## 1. Form the projection

Use full initial phases, independent signed constant speeds \(|N_j|\le V_j\) with \(V_j>0\), and physical transmission and strict traversal at the exposures. Assume algebraic input data and algebraic bounds in the optical charts, as for rational positions and coordinate tolerances with the December ranges. Only the exposure order is given.

For \(m\ge 2\) readings put \(n=m-1\). Introduce unit complex numbers \(U_{ji}\) for rotor \(j\) at reading \(i\), indexed from zero. Impose the [single-reading optical equations](../theory/global_inverse_completeness.md) at every row with the **same** twelve static settings, initially allowing the orientations at distinct rows to vary independently. Project onto the \(3\times n\) matrix
\[
 Y_{ji}=U_{ji}\overline{U_{j0}},\qquad 1\le i\le n.
\]
Real and imaginary parts are algebraic coordinates. Real quantifier elimination gives a semialgebraic set \(A\) over the real algebraic numbers. A cell decomposition detects emptiness or finiteness and lists the algebraic points when finite. Given a listed \(Y\), the same real algebraic machinery recovers a static scanner and first orientations in its fiber. With just one reading the static test alone suffices.

Full initial phases let us take \(t_0=0\). For a fixed \(Y\), feasibility is exactly the existence of a real matrix \(X\) in turns satisfying
\[
 \exp(2\pi i X_{ji})=Y_{ji},\qquad X=v t^{\mathsf T},
 \qquad 0<t_1<\cdots<t_n .
\]
Any nonzero factor \(v\) can be scaled down to obey the speed caps while scaling every time up by the reciprocal. The zero matrix also works for the all-ones record. Thus this step tests a lifting and order condition. Independent phase reachability alone would omit it.

## 2. An algebraic record forces rational ratios on at least one side

Use the complex Schanuel statement that for \(r\) rationally linearly independent complex inputs, those inputs together with their exponentials have transcendence degree at least \(r\) over \(\mathbb Q\). [Andrew Sutherland's verification report](https://math.mit.edu/~drew/schanuel/#schanuel) gives the formal statement and the scope of its checks. The deduction here uses that statement as an external theorem.

Suppose \(X\) is a nonzero feasible lift of an algebraic \(Y\). Choose a rational vector-space basis \(1,\beta_1,\ldots,\beta_s\) of the span of 1 and all entries of \(X\), taking the \(\beta\)'s from the entries. Write
\[
 X=M_0+\sum_{\ell=1}^s \beta_\ell M_\ell,\qquad M_\ell\in\mathbb Q^{3\times n}.
\]
All exponentials of the rationally independent inputs \(2\pi i,2\pi i\beta_1,\ldots,2\pi i\beta_s\) are algebraic. The stated theorem gives transcendence degree \(s+1\). Hence the \(\beta_\ell\) are algebraically independent, since adjoining \(2\pi i\) can increase transcendence degree by at most one.

Every two-by-two minor vanishes at this tuple, so each minor vanishes identically as a polynomial in the \(\beta_\ell\). Homogenizing to degree two in the coefficient of \(M_0\) shows that every linear combination of the \(M_\ell\) has rank at most one. This also holds when \(s=0\).

Such a nonzero matrix space has a common rational column direction or a common rational row direction. Indeed, fix a nonzero member \(ab^{\mathsf T}\). For any other nonzero member \(cd^{\mathsf T}\), either \(c\) is parallel to \(a\) or \(d\) is parallel to \(b\), since otherwise their sum has rank two. A member sharing only the column direction and a member sharing only the row direction would likewise sum to rank two. Choose the common direction from a nonzero rational matrix.

After clearing denominators and dividing by the gcd, at least one of the following holds.

* **Commensurate speeds.** \(X=p u^{\mathsf T}\) with nonzero primitive \(p\in\mathbb Z^3\). The scalars \(u_i\) can be made positive and strictly increasing by adding individual integers without changing \(Y\).
* **Commensurate elapsed times.** \(X=z q^{\mathsf T}\) with primitive \(q\in\mathbb Z^n\). The required order forces \(0<q_1<\cdots<q_n\) after a possible simultaneous sign change of \(q,z\).

The proof needed no enumeration of real lifts or unknown logarithms.

## 3. Finite tests for these two alternatives

For a collection of algebraic unit vectors \(y^{(a)}\in(S^1)^d\), compute the common relation lattice
\[
 L=\{h\in\mathbb Z^d:\ \prod_{j=1}^d (y^{(a)}_j)^{h_j}=1
             \text{ for every }a\}.
\]
One can compute each exponent lattice by [Tao Zheng, *An Effective Framework for Constructing Exponent Lattice Basis of Nonzero Algebraic Numbers*, Algorithm 1, GetBasis](https://arxiv.org/pdf/1808.02712#page=4), then intersect the finitely many lattices by integer linear algebra.

For a primitive integer vector \(p\), every \(y^{(a)}\) is of the form \(\big((\lambda_a)^{p_j}\big)_j\) for some unit \(\lambda_a\) if and only if
\[
       p^\perp_{\mathbb Z}:=\{h\in\mathbb Z^d:h\cdot p=0\}\ \subseteq L .
\]
Necessity follows by multiplication. For sufficiency choose \(b\in\mathbb Z^d\) with \(b\cdot p=1\). Take \(\lambda_a=\prod_j(y^{(a)}_j)^{b_j}\) and apply the inclusion to \(e_j-p_j b\). This gives an explicit reconstruction.

**First test for torsion.** All entries of \(Y\) are roots of unity exactly when the common relation lattice of its columns has full rank. Indeed, full rank includes a positive multiple of every coordinate vector, and the converse follows by taking a common multiple of the orders. In this case take any positive \(D\) annihilating \(\mathbb Z^3/L\), for example its order. Write \(Y_{ji}=\exp(2\pi i R_{ji}/D)\) using exact algebraic comparisons with the \(D\)-th roots of unity. Test the finite congruence
\[
 R\equiv p b^{\mathsf T}\pmod D,\qquad
 p\in(\mathbb Z/D)^3,\quad b\in(\mathbb Z/D)^n.
\]
Every lift has \(DX\) integral. A nonzero rank-one integer matrix is a primitive integer column times an integer row, by taking a primitive generator of its column line and using Bézout's identity. The zero matrix also factors. This proves necessity. Conversely take integer representatives and add multiples of \(D\) to the entries of \(b\) until they are positive and strictly increasing. Then \(X=(p/D)b^{\mathsf T}\) works, including \(D=1\). This branch needs no transcendence theorem.

**If some entry is not torsion,** run the following test twice.

1. Take the columns of \(Y\) as the collection, with \(d=3\), for the speed alternative. Take the rows with \(d=n\) for the elapsed-time alternative.
2. Since some entry has infinite order, \(\operatorname{rank} L<d\). The displayed inclusion is possible only if \(\operatorname{rank}L=d-1\). In that case the primitive integer normal to \(L\) is unique up to sign. Compute it and test the inclusion by lattice membership. Equality of ranks alone does not exclude a proper finite-index sublattice.
3. For the elapsed-time alternative also require the normal to be positive and strictly increasing up to sign. For the speed alternative no sign or ordering condition applies to the normal.
4. Reconstruct the unit scalars by the Bézout formula. In the speed alternative take their arguments in turns in \([0,1)\) and add \(i\) to the argument for column \(i\). In the elapsed-time alternative take the row arguments as speeds and the positively oriented normal as the time vector. Rescale to meet all speed caps. Arguments of explicitly specified unit algebraic numbers are exact symbolic outputs.

Either successful test gives the desired lift. If the two tests fail, Section 2 excludes every lift. Applying this decision to the whole finite list in Section 1 completes the corollary. The search can be expensive. It neither assumes a generic scanner nor settles the general positive-dimensional, unbounded-time boundary problem.
