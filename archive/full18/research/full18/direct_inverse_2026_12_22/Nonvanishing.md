# Every active wedge has a nonzero angular derivative

23 December 2026 · [Exact rational checks](verify_nonvanishing.py) · [Prior two-angle bound](../geometric_inverse_2026_12_22/algebraic.md) · [Three-angle formulas](../geometric_inverse_2026_12_22/rank_three.md)

**Theorem.** In the [December prior](../proof_search_2026_12_03/TARGET.md), let \(J_i\) denote the derivative of the exact screen spot with respect to the angle of an active slot \(i\), in radians. On the **entire** angular torus, \(J_i\ne0\), and its direction map is homotopic to the rotating tangent \(e_i^\perp\). This includes the signed analytic extension through zero or negative travel. All later slots may be active or passive.

For three active slots, every translated phase plane of integer normal \(m\) with \(m_1+m_2+m_3\ne0\) has a rank-two point, irrespective of the hardware or translation. Consequently even a relatively open piece of such a plane cannot have thin image. The only plane normals left by this argument have zero sum, so the plane is invariant under simultaneous rotation.

## 1. Transport and a positive pairing

Work at a single arbitrary phase. For the slot being traversed let \(p,q\) be the entrance position and transverse optical momentum. Set \(u=r e\), \(t=e^\perp\), \(e\) a unit vector, \(G\) the nominal following air distance and \(n\) the glass index. Use the positive physical angular roots throughout. Write

\[
\begin{aligned}
h&=\sqrt{n^2-|q|^2},\quad W=q/h,\quad I=h-u\cdot q,\quad D=I/h,\\
S&=\sqrt{I^2-(1+r^2)(n^2-1)},\quad
k=(n^2-1)/(I+S),\quad b=rk,\\
Q&=q+b e,\quad z=h-k,\quad B=W+u,\\
L&=(3+u\cdot p)/D,\quad E=p+LW,\quad
p'=E+(3+G-L)Q/z .
\end{aligned}
\]

Here \(L\) means the local glass length. We have \(z^2+|Q|^2=1\), \(S=z-u\cdot Q\) and \(L=3+u\cdot E\). Denote by \(R(q,h)\) the derivative of the slope \(q/h\) with index held fixed. Then

\[
 R(q,h)=\frac1h\left(\mathrm{Id}+\frac{q q^\top}{h^2}\right).
\]

Follow one angular derivative, dividing both its position \(P\) and momentum \(T\) components by the **value** of the originating active kick \(b_i>0\) after differentiation. For a later slot the [angular equations](../geometric_inverse_2026_12_22/rank_three.md) become

\[
\begin{aligned}
 A&=\mathrm{Id}+\frac bS e B^\top,\qquad T'=AT,\\
 P'&=A^{-\top}\big(P+L R(q,h)T\big)+(3+G-L)R(Q,z)T'.
\end{aligned}
\]

Indeed \(S+b e\cdot B=zD\), hence \(A^{-\top}=\mathrm{Id}-b B e^\top/(zD)\). Taking the dot product gives the exact identity

\[
 P'\cdot T'-P\cdot T
 = L\,T^\top R(q,h)T+(3+G-L)\,{T'}^\top R(Q,z)T'.
 \tag{1}
\]

The two lengths can have opposite signs. We will use their fixed sum. For any vector \(v\),

\[
 v^\top A v\ \ge\
 \left(1-\frac b{2S}(|B|-e\cdot B)\right)|v|^2
 \ \ge\ \left(1-\frac{k|W|^2}{4S}\right)|v|^2 .
 \tag{2}
\]

The first inequality uses the smaller eigenvalue of the symmetric part of \(e B^\top\). The second follows from \(2r(|B|-e\cdot B)=|W|^2-(|B|-r)^2\).

At the originating slot the source terms are

\[
 T'=t+\frac{r q_t}{S}e,\qquad
 P'=(3+G-L)R(Q,z)T'-\frac{E_t}{zD} B ,
 \qquad q_t=t\cdot q,\ E_t=t\cdot E .
\]

Now \(Q\cdot T'=z q_t/S\) and \(B\cdot T'=(1+r^2)z q_t/(hS)\). With \(E_e=e\cdot E\), substitution gives

\[
\begin{aligned}
 J&={T'}^\top R(Q,z) T'=\frac{1+(1+r^2)q_t^2/S^2}{z},\\
 P'\cdot T'&=J(G-rE_e-C E_t),\\
 C&=\frac{(1+r^2)z q_t S}{I(S^2+(1+r^2)q_t^2)} .
\end{aligned}
\tag{3}
\]

## 2. Uniform signs with signed travel

All displayed decimal bounds are rational. The [angular estimates](../window_inverse_2026_12_22/extent.md) give the successive transverse upper and air axial lower bounds, including the entrance,

\[
 M=(.05,.238,.445,.6935),\qquad Z=(.998,.971,.895,.720).
\]

In slot \(j=1,2,3\), let \(M_-=M_{j-1}, Z_-=Z_{j-1}\), and \(M_+=M_j,Z_+=Z_j\), starting indices at zero. Take \(U=.325\), \(r\le U\), \(k\le .55(1.051,1.157,1.390)_j\) and \(S\ge Z_+-U M_+\). The entry position initially has norm at most \(\sqrt{50}+6M_0/Z_0\). This yields the following bounds.

| Quantity | Slot 1 | Slot 2 | Slot 3 |
|---|---:|---:|---:|
| Entry radius bound \(p_*\) | 7.4 | 11.9 | 21.7 |
| Glass length \(L\) | \([0,5.5]\) | \([-.95,7.47]\) | \([-4.84,12]\) |
| Exit radius bound \(E_*\) | 7.7 | 13.8 | 27.7 |
| Lower bound on \(S\) | .893 | .750 | .494 |
| Lower bound \(\eta\) on squared momentum gain for a later slot | — | .974 | .817 |
| Upper bound \(\gamma\) on \(\sqrt{r^2+C^2}\) | .332 | .511 | .707 |

For the position induction set \(w=M_-/Z_-\) and \(v=M_+/Z_+\). Bound \(L\) using \(D\ge 1-Uw\) and \(3\pm U p_*\) for the numerator, taking zero as a lower bound when the numerator is positive. Then \(|E|\le p_*+|L|w\). For the two intermediate slots, if \(3+G-L\ge0\), use \(v>w\) to obtain
\(|p'|\le p_*+18v+\max(0,-L)(w+v)\).
If \(3+G-L<0\), use \(|p'|\le E_*+(U E_*-.5)v\).

For (2) the coefficient \(1-k|W|^2/(4S)\) is strictly positive, and its square bounds \(|T'|^2/|T|^2\) from below by Cauchy–Schwarz. For (3), use

\[
 |C|\le\min\left\{\frac{(1+U^2)M_-}{S(Z_--UM_-)},
             \frac{\sqrt{1+U^2}}{2(1-Uw)}\right\}.
\]

The second estimate follows from \(S^2+(1+r^2)q_t^2\ge 2S\sqrt{1+r^2}|q_t|\) and \(z\le h\). It is important for the last slot. In particular \(20-.707\cdot27.7>0\).

Set \(X=|T|^2\), \(X'=|T'|^2\) at each transition. Glass slope eigenvalues lie between \(1/1.55\) and \(Z_-^{-3}\), and air slope eigenvalues between \(1\) and \(Z_+^{-3}\). For glass the upper bound uses \(n^2/(n^2-|q|^2)^{3/2}\le (1-|q|^2)^{-3/2}\), by monotonicity for \(n\ge1\). At its slot of origin (3) gives \(P'\cdot T'>-2.3 X'\) for slot 1, \(>-9.3 X'\) for slot 2 and \(>0\) for slot 3, using \(G-\gamma E_*\) and \(J\le Z_+^{-3}X'\) when needed.

For a derivative arriving at slot 3, the increment in (1) exceeds \(15.9X\). In fact \(3+G-L\ge23-L>0\) and a lower bound on the multiplier is

\[
 \begin{cases}
 L/.895^3+(23-L)\,.817,& L\le 0,\\
 L/1.55+(23-L)\,.817,& L\ge 0 .
 \end{cases}
\]

It suffices to test \(-4.84,0,12\). For a derivative arriving at slot 2, group its following air term with that slot 3 increment. Even for negative air travel, the term \((3+G-L){T'}^\top R(Q,z)T'\) requires care because the largest eigenvalue can exceed one. A lower bound for the combined slots 2 and 3 increment, in units of \(X\) at entry to slot 2, is

\[
 -.95/.971^3+\big(15.9+(3.5-7.47)/.895^3\big)\,.974>9 .
\]

The multiplier of \(X'\) is positive before applying \(X'\ge.974 X\). Thus every originating column has \(P_{\rm final}\cdot T_{\rm final}>0\). Run [verify_nonvanishing.py](verify_nonvanishing.py) for an independent replay of the scalar inequalities in this section.

## 3. Angular degree and the plane obstruction

The strictly positive dot product supplies a homotopy of nonzero vectors by linear interpolation from the final screen derivative divided by its kick to the final momentum derivative divided by that kick. Equation (2) permits the same interpolation from each propagated momentum to its predecessor. At the origin \(t\cdot T'=1\). All vectors vary continuously with all phases. After normalization this proves that \(J_i/|J_i|\) is homotopic to \(e_i^\perp\).

For three active slots write the directions as unit complex numbers \(a_i=J_i/|J_i|\). On the translated two-torus \(m\cdot\phi=c_0\bmod 2\pi\) with primitive integral \(m\), the map

\[
 \phi\longmapsto (a_1/a_3,a_2/a_3)
\]

is homotopic to the two angular differences \((\phi_1-\phi_3,\phi_2-\phi_3)\) taken modulo \(2\pi\). The latter has nonzero degree whenever \(m\cdot(1,1,1)\ne0\). In fact its linear differential has kernel the common rotation line in three dimensions, so on the plane it is invertible. It induces a finite covering of tori of constant local orientation. A nonzero-degree torus map is onto, since deleting one point kills the top homology.

Choose \(\sigma_i=\operatorname{sign}(m_i)\) for nonzero entries and 1 for zero entries. Surjectivity allows the three signed directions \(\sigma_i a_i\) to be at angles \(0,2\pi/3,4\pi/3\) up to one common rotation. Then all nonzero summands of

\[
 m_1\det(J_2,J_3)+m_2\det(J_3,J_1)+m_3\det(J_1,J_2)
\]

have sign \(\sigma_1\sigma_2\sigma_3\). This expression is proportional to the area determinant of the restricted phase map, proving rank two somewhere. Analytic continuation on the connected plane excludes vanishing on any open patch. The inverse function theorem gives interior to the image of every such patch. For \(m\cdot(1,1,1)=0\) the degree used here vanishes, so this argument gives no conclusion about that class.
