# Nine exposures always have an open ambiguity

December 13, 2026 · Coupled vector Snell model · One screen

**Theorem.** Fix any nine distinct real times. There exists a nonempty open subset of the eighteen real position coordinates on which every record has at least two distinct regular physical explanations. Both explanations can lie in the common interior of the October and December priors, with three active wedges and distinct positive speeds. Their incident beam directions differ. In particular **no choice of nine times gives generic global identification**.

This is stronger than the dimension obstruction for fewer than nine paired readings. Nine positions do give [generic finite fibers and local identification](clocks.md). The open ambiguity here rules out generic uniqueness. It does not assert that ambiguity itself is dense. Combined with the [additional exposure theorem](extra_exposure.md), this settles the minimum number of paired passive positions when the schedule can be chosen.

The proof finds a simple fold of a normalized limiting map and continues it into the strict physical domain. The numbers in [check_fold.py](check_fold.py) are coefficients of derivatives. No observed or simulated record is used.

## 1. Scaling the exact map in two independent variables

Use the [second-degree expansion of the exact physical map](rank_bridge.md) in the incident transverse direction cosine \(q\) and signed sine wedge vectors. Write
\[
 \xi=(n_1,n_2,n_3,g,d),\quad r_j=n_j-1,\quad
 L_j=d+(3-j)g+\sum_{i>j}3/n_i,\quad K_j=r_j L_j,\quad
 B_0=6+2g+d+\sum_i 3/n_i.
\]
Take the constants
\[
 b_0=(1,0),\quad A_j=(1,j/10),\quad \lambda=(1,5,25).
\]
Use two small positive scalars \(s,\varepsilon\). They set the angular speed and wedge scales. Here \(\varepsilon\) has no connection to measurement error. The eighteen **variables** are
\[
 x=(\beta,\alpha,\eta,\xi,e)
 \in\mathbb R^2\times(\mathbb R^2)^3\times\mathbb R^3
                \times\mathbb R^5\times\mathbb R^2.
\]
For the matrix order take the three \(x\) components of \(\alpha_j\) before their three \(y\) components. Choose the scanner by
\[
 \begin{aligned}
 q&=\varepsilon e,\qquad
 b=b_0-B_0\varepsilon e+\varepsilon^2\beta,\qquad
 \Omega_j=s(\lambda_j+\varepsilon\eta_j),\\
 \text{initial sine wedge vector }j&=\frac{\varepsilon}{K_j}
                                      (A_j+\varepsilon\alpha_j).
 \end{aligned}                                                    \tag{1}
\]
The initial vector means \(\sin(a_j)(\cos\phi_j,\sin\phi_j)\) for the positive physical wedge angle \(a_j\). Angular speeds are in radians per unit time. At fixed \(s,\varepsilon>0\) the transformation is locally invertible. Indeed \(\xi\) is retained, the two beam direction cosines determine \(e\), the offsets then determine \(\beta\), and the angular speeds and the three nonzero initial vectors determine \(\eta,\alpha\).

Set \(z=st\), \(a_j(z)=R(\lambda_j z)A_j\), now using \(a_j(z)\) for a two-vector, and \(J_0(v_x,v_y)=(-v_y,v_x)\). The time dependence in (1) uses rotations \(R((\lambda_j+\varepsilon\eta_j)z)\). From each position subtract the known \(b_0+\varepsilon\sum_j a_j(z)\) and divide by \(\varepsilon^2\). This defines a vector function \(G(z,\varepsilon,x)\) analytic across \(\varepsilon=0\) locally at \(z=0\). At flat wedges and axial launch all optical denominators and flight lengths have strict margins. The constant and first-order terms of the subtracted numerator vanish for all nearby \(x,z\), so the division removes a common analytic factor.

The limiting function is
\[
\begin{split}
 G(z,0,x)={}&\beta+
 \sum_j R(\lambda_j z)\alpha_j + z\sum_j\eta_j J_0 a_j(z)\\
 &-\sum_{i\le j} c_{ij} a_i(z)a_{j,x}(z)
 -e\sum_j\frac{a_{j,x}(z)}{n_j L_j},\\
 c_{jj}={}&\frac1{(n_j-1)L_j^2},\qquad c_{ij}=\frac1{L_i n_j L_j}\quad(i<j).
\end{split}                                                       \tag{2}
\]
To verify this, the linear beam term \(B_0q\) cancels the compensating offset in (1). The derivative of the rotation contributes the term in \(z\eta_j\). In the quadratic term of [the rank expansion, equation (4)](rank_bridge.md), replace the offset by \(b_0\), the incoming transverse momentum at prism \(j\) to first order by \(\varepsilon(e+\sum_{i<j} a_i(z)/L_i)\), and the wedge sine vector by \(\varepsilon a_j(z)/K_j\). This gives exactly the two negative terms in (2). In particular the tilt contribution varies with all the unknown levers and indices.

Now let \(T=[t_i^r]_{1\le i\le9,\,0\le r\le8}\), invertible for any distinct times. For each coordinate separately multiply the nine normalized observations \(G(st_i,\varepsilon,x)\) by
\[
        \operatorname{diag}(1,s^{-1},\ldots,s^{-8})\,T^{-1}.
\]
For \(s\ne0\) this is another invertible change of outputs. The result \(\mathcal F(s,\varepsilon,x)\), ordered with all nine \(x\) rows first, is analytic across \(s=0\). In the Taylor expansion of \(G\) in \(z\), every term of degree below nine maps to its own coefficient row, exactly. Higher degrees \(k\) contribute powers \(s^{k-r}\) to row \(r\), with \(k-r\ge1\). Equivalently each row before division has an analytic factor \(s^r\). In particular
\[
 \mathcal F(0,0,x)=
 \big(([z^r]G_x(z,0,x))_{r=0}^8,\ ([z^r]G_y(z,0,x))_{r=0}^8\big)
 =:\mathcal F_0(x).
\]
All nine-time schedules have the same limiting map. The conditioning of the output transformations can depend strongly on both scales and the times.

## 2. An exact simple fold in the limiting map

Equation (2) has the form \(\mathcal F_0=V(\beta,\alpha,\eta)+W C(\xi,e)\). Here \(V\) has eleven columns from the first line of (2). The twelve components of \(C\) are the six \(c_{ij}\) ordered by increasing \(j\), then \(i\le j\), followed by the three \(e_x/(n_j L_j)\), then the three \(e_y/(n_j L_j)\). The columns of \(W\) include the minus signs. Thus derivatives in the last seven variables can be obtained by differentiating only the rational vector \(C\).

Fix
\[
 \beta=\alpha=\eta=0,\qquad
 \xi=(4/3,7/5,3/2,6,100),\qquad e=(u,0).
\]
Write \(J(u)=D_x\mathcal F_0\) there and \(p(u)=\det J(u)\). Its degree is at most two. The only dependence on \(u\) occurs linearly in the five hardware columns. Their coefficients of \(u\) are combinations of the three \(x\)-axis columns of \(W\) corresponding to \(e_x/(n_j L_j)\). The separate \(e_x\) derivative column is itself in this span. Hence selecting the \(u\)-dependent parts of three or more columns makes the determinant vanish.

Write \(p(u)=a u^2+b u+c\). Exact rational evaluation at \(0,1,-1\) gives
\[
 a\ne0,\quad -.189<b/a<-.188,\qquad .0037<c/a<.0038 .
\]
Thus the polynomial has two positive simple real roots. At either root the matrix has rank 17, since rank at most 16 would annihilate the entire adjugate and hence \(p'\).

A simple root along some line is insufficient by itself. The null direction of the derivative must be transverse to the singular locus. To check this, use the adjugate and standard basis vectors numbered from zero:
\[
 v(u)=\operatorname{adj}(J(u))\,{\bf e}_8,\qquad
 w(u)^\top={\bf e}_{16}^\top\operatorname{adj}(J(u)),\qquad
 Q(u)=w(u)^\top D_x^2\mathcal F_0[v(u),v(u)].
\]
These are polynomials over \(\mathbb Q\), since the denominators at the fixed \(\xi\) do not depend on \(u\). Each coefficient is integral at the prime 1019. The [checker](check_fold.py) verifies the following exact reductions:
\[
 (a,b,c)\equiv(902,638,639),\qquad
 p(u)\equiv902(u-250)(u-818),\qquad
 (Q(250),Q(818))\equiv(229,469)\pmod {1019}.                    \tag{3}
\]
Indeed it forms \(V,W\) by Taylor coefficients of the two rotations in each coordinate and convolutions for the products in (2). Along \(x+h v\) it uses rational arithmetic modulo \(h^3\) in \(C\). The coefficient of \(h\) gives the Jacobian columns when \(v\) is a basis vector. Twice the coefficient of \(h^2\) gives the second derivative along the adjugate direction. Only its last seven components contribute. All modular divisions use invertible denominators.

For completeness, the reduction in (3) proves coprimality in characteristic zero. In the free rank-two module over the rationals integral at 1019 obtained by adjoining \(u\) subject to the monic polynomial \(p/a\), consider multiplication by \(Q\). Its determinant modulo 1019 is \(229\cdot469\ne0\), by evaluation at the two distinct roots. Thus its determinant over \(\mathbb Q\) is nonzero. After extending to \(\mathbb C\), neither root of \(p\) can annihilate \(Q\).

At either real root, \(v,w\) therefore span the respective right and left null lines and \(w^\top D^2\mathcal F_0[v,v]\ne0\). Also \(v_{16}\ne0\). Indeed the adjugate has rank one, its row 16 is nonzero, and every nonzero column is proportional to \(v\). Coordinate 16 in the stated zero-based order is \(e_x\).

Run the exact verification from the repository root with

~~~powershell
python -S -B research/full18/passive_uniqueness_2026_12_13/check_fold.py
~~~

## 3. Passage back to strict physical rays

Fix either simple root. The determinant of \(D_x\mathcal F(s,\varepsilon,x)\) on the indicated \(e=(u,0)\) line is analytic and has nonzero derivative in \(u\) at the root when \(s=\varepsilon=0\). The implicit function theorem gives a nearby zero for every sufficiently small positive \(s,\varepsilon\). Rank 17, the nonvanishing adjugate test and \(v_{16}\ne0\) persist there by continuity. The limiting hardware has all indices and lengths interior to both priors. The offsets approach \((1,0)\), the incident tilt tends to zero, and the phases \(\arctan(j/10)\) lie strictly within 18°. For small positive scales (1) gives distinct positive speeds, nonzero wedges and strict transmission and forward traversal at all nine times. These strict conditions also hold in neighborhoods of the continued singular points.

To see the two branches explicitly in local coordinates, use seventeen independent output rows as the first seventeen domain coordinates by the inverse function theorem. Use a complementary coordinate along the kernel as the last one. In suitable outputs the map is \((y,\tau)\mapsto(y,f(y,\tau))\). At the singular point \(f_\tau=0\) and \(f_{\tau\tau}\ne0\). The latter is exactly the nonzero left-null second derivative up to nonzero factors, since terms from differentiating the domain change twice lie in the image of the Jacobian. The equation \(f_\tau=0\) gives a critical point \(\tau_*(y)\), with the function strictly monotone in opposite directions on its two sides. Taylor's formula gives
\[
 f(y,\tau)-f(y,\tau_*(y))=(\tau-\tau_*(y))^2 A(y,\tau),
 \qquad A\ne0
\]
on a smaller neighborhood. Replacing the last coordinate by \((\tau-\tau_*)\sqrt{|A|}\) exhibits the two regular inverse branches on an open set. The derivative of \(e_x\) in the kernel direction is nonzero, so \(e_x\) is strictly monotone along the last domain coordinate locally. Thus the two branches have different incident directions.

Finally undo the input and output changes at the fixed positive scales. Open sets and regularity are preserved. This proves the claimed ambiguity for the exact sampled rays, with no limiting or truncated optical equation imposed on the observations.
