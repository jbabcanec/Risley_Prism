# Independent Snell roots at distinct integer ticks

December 13, 2026

Use the complexified equations of [optical rigidity, (1)](optical_rigidity.md)
with bilinear squares. Take the rational function field of the free
parameters \(p_0,q_0,g,d,a_j,G_j,w_j,v_j\) over \(\mathbb C\), where
\(G_j=n_j^2\). As in the [rank bridge](rank_bridge.md), \(w_j\) is the
starting phase multiplier and \(v_j\) the step multiplier. Write
\[
 e(x)=\left((x+x^{-1})/2,(x-x^{-1})/(2i)\right),\qquad
 u_{jk}=a_j e(w_jv_j^k),\qquad A_{jk}=q_{jk}^2 .
\]
Here \(p_0\) is the first entrance point. No entrance air axial root is
needed in this chart.

**Theorem.** For any nonempty set of \(m\) distinct integer ticks, adjoining
the shared \(H_1\) and the five roots per tick
\[
              E_{1k},\quad H_{2k},E_{2k},\quad H_{3k},E_{3k}
\]
has degree \(2^{1+5m}\). In particular the degree at 17 ticks is \(2^{86}\).
The same statement holds with the indices \(n_j\) as free parameters.
The squared outgoing momenta \(A_{jk}\) are generically different at all
distinct stage and tick pairs. The claim concerns successive quadratic
extensions. A sign change early in the tower need not fix later roots.

## Proof

At each stage introduce its fresh parameters only when used. Adding unused
independent variables in advance preserves degrees. We use the elementary
square-class criterion in characteristic zero. If each of several nonzero
functions has a simple zero where all the others are regular and nonzero,
no nonempty product is a square. Adjoining their square roots therefore
has degree two per root with independent sign changes. Indeed, in an
already independent tower a square root of a base-field element is an
eigenvector for every sign change. The simultaneous eigenspaces are the
base-field multiples of the separate squarefree monomials in the roots.
This proves the criterion inductively.

Initially \(A_{0k}=q_0^2\) is common to every tick and different from
\(0,1\) in the function field. Adjoin \(H_1\) once. At either later
stage \(j\), assume the incoming values \(A_k=A_{j-1,k}\) are pairwise
distinct and different from \(0,1\). The polynomials
\(H_{jk}^2=G_j-A_k\) have separate simple zeros in the fresh variable
\(G_j\). The same argument works in \(n_j\) since \(A_k\ne0\).
This also proves the initial degree two for \(H_1\).

Suppress \(j\), set \(q_k=q_{j-1,k}\), \(H_k=H_{jk}\), \(D=1+a^2\) and form
\[
      L_k(x)=(H_k-a e(x)\cdot q_k)^2-D(G-1),\qquad
      E_k^2=L_k(wv^k).
\]
Before introducing \(v,w\), each \(L_k\) has four simple nonzero zeros
over an algebraic closure of the coefficient field. Indeed both Laurent
coefficients of \(e(x)\cdot q_k\) are nonzero since their product is
\(A_k/4\). The two distinct levels \(H_k\pm\sqrt{D(G-1)}\) for
\(a e(x)\cdot q_k\) give disjoint pairs of roots. A repeated root
would require the square of a level to be \(a^2 A_k\). This is not
an identity in the fresh \(a\), since at \(a=0\) it would force \(A_k=1\).
In the variable \(w\), the four zeros are translated by the multiplier
\(v^{-k}\). Zeros from different ticks cannot coincide since \(v\) is
transcendental over the field of all unshifted zeros. Hence the \(E_k\)
give a full independent square-class block, even for nonconsecutive ticks.

Finally write \(Z_k=(C_k+E_k)/D\), where
\(C_k=a^2 H_k+u_k\cdot q_k\ne0\). Changing just this \(E_k\) changes
\(A_{jk}=1-Z_k^2\), since the two values differ by
\(-4C_k E_k/D^2\). It fixes every other value at the same stage and
all preceding stages. This proves distinctness and exclusion of \(0,1\)
for the next induction step. Multiplying the degrees proves the theorem.

In particular the graph on the open set of defined optical formulas is
irreducible. Each monic root equation gives a free module over the preceding
ring, and the degree just proved makes its generic fiber a field. Thus
there is no additional relation selecting a smaller algebraic component
on the strictly physical germ. Over the hardware field with \(H_1\)
adjoined, the individual tick fields of degree \(32\) are linearly
disjoint as a family, since their compositum has the product degree.
Every further distinct tick adds degree \(32\).
