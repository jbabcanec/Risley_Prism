# A uniform spectrum and a test for hidden cancellation

December 13, 2026 · Coupled vector Snell model · One screen

Two bounds hold over all eighteen unknowns in the [December 3 parameter ranges](../proof_search_2026_12_03/TARGET.md). The wedges can be anywhere from flat to 18°, each index from 1 to 1.55, each launch angle up to 2° in absolute value, each source coordinate up to 5 mm in absolute value, gap 0.5 to 15 mm and distance 20 to 200 mm. Phases are arbitrary. The results allow arbitrary speeds and exposure times.

* **Uniform spectrum.** A fixed set of 9,853 angular modes approximates the exact spot to 0.459 µm in Euclidean distance. On a specified lattice of 10,393 phase evaluations for any fixed optics, a discrete Fourier transform gives an approximation accurate to 0.918 µm in exact arithmetic. Both statements survive arbitrary collisions of temporal frequencies.
* **Hidden cancellation.** An explicit inequality bounds the size of all three paraxial tones by the spread of the observations if a matrix of six columns at the candidate speeds is sufficiently well conditioned. A related matrix inequality excludes whole speed cells across all other unknowns, using only the data, tolerance and times. It can become inconclusive near collisions.

These are separate results. The second uses the exact physical ray, with no Fourier truncation. The first controls an infinite series but still leaves the coefficients dependent on unknown optics. Neither supplies a practical global decision at the tolerance boundary. The original October ranges extend to index 1.8 and launch angles of 25° and are outside the statements here.

Run the arithmetic proof from the repository root with Python 3.10 or later.

~~~powershell
python -S -B research/full18/positive_majorant_2026_12_13/proof.py
~~~

The [checker](proof.py) uses rational arithmetic, integer square roots and no scan inputs. It verifies the bounds and lattice injectivity. The analytic arguments below are written proofs.

## 1. The exact optical step

Write \(q\) for transverse optical momentum, \(u\) for the tilted exit plane slope vector, \(n\) for index, \(X\) for the entry point and \(G\) for the subsequent gap or screen distance. Thickness is 3 mm and source distance is 6 mm. Use the [stock model equations](../guarantee_2026_11_30/PROOFS.md#2-model-class-and-coordinates) with independently varying indices. Put

\[
 z(q)=\sqrt{1-q\cdot q},\quad h=\sqrt{n^2-q\cdot q},\quad I=h-u\cdot q,\quad
 D=I^2-(1+u\cdot u)(n^2-1).
\]
\[
 k=\frac{n^2-1}{I+\sqrt D},\qquad q'=q+ku,\qquad z(q')=h-k.
\]

The last equality uses the forward branch. Write \(P=X+3q/h\) for the intersection with the vertex plane of the exit surface. The true exit is an axial distance \(\Delta=(u\cdot P)/(1-u\cdot q/h)\) beyond that plane. Thus

\[
 X'=P+G\frac{q'}{z(q')}
 -\frac{u\cdot P}{1-u\cdot q/h}
       \frac{k}{z(q')}\left(u+\frac qh\right).                    \tag{1}
\]

Indeed the slope change is \(q'/z(q')-q/h=k(u+q/h)/z(q')\). Let \(q_0\) be the incident transverse direction cosine and \(b\) the source position. Initialize \(X=b+6q_0/z(q_0)\). Iterate (1) with \(G=g,g,d\). Physical samples require \(3+\Delta>0\) and \(G-\Delta>0\). The spectral result uses an analytic extension of (1) even at phases with invalid flight lengths. A fit must still pass every traversal test at the sampled phases.

Use the outward numerical bounds
\[
 |u_i|\le U=13/40,\qquad n_i\le N_*=31/20,\qquad
 |q_0|\le Q_0=1/20,\qquad |b|\le B=177/25.
\]
They follow from \(\tan^2(18^\circ)=1-2/\sqrt5\), \(\tan x\le x/(1-x^2/2)\) at \(x=\pi/90\), \(\pi<22/7\), and \(|b|^2\le50\).

## 2. A positive series for the Snell kick

The key is to bound the kick before taking absolute values of the constituents of the discriminant. Let \(c_\ell>0\) be the coefficients of \(1-\sqrt{1-x}\) for \(\ell\ge1\). With \(a=q\cdot q,\ c=u\cdot q,\ v=u\cdot u\), the identity \(k=h-z(q')\) gives

\[
 k=n-1+\sum_{\ell\ge1}c_\ell
 \left[(1-n^{1-2\ell})a^\ell+
       \{(a+2ck+vk^2)^\ell-a^\ell\}\right].                      \tag{2}
\]

After expanding the braces the right side has only nonnegative coefficients in \(a,c,v,k\), nondecreasing in \(n\ge1\). Starting at zero and iterating gives increasing formal series. Each term containing the previous iterate carries positive degree in \(a,c,v\), so every coefficient stabilizes. The resulting kick series is coefficientwise nonnegative and increases coefficientwise with \(n\). At \(n=1\) it vanishes identically.

Here is the convergence argument used at each positive evaluation below. Suppose \(a,c,v\ge0,\ I>0,\ D>0\) and the smaller quadratic root
\[
 k_*=(n^2-1)/(I+\sqrt D)
\]
has \(h-k_*>0,\ a+2ck_*+vk_*^2<1\). Then \(k_*\) solves (2) by the convergent binomial series. All iterates are bounded by \(k_*\). Passing to the limit by monotone convergence gives a nonnegative solution at most \(k_*\). Squaring its identity gives \((1+v)k^2-2Ik+n^2-1=0\), whose smallest nonnegative root is \(k_*\). This proves convergence to the indicated value, including the air endpoint.

For real faces, the same branch is selected. Section 5 verifies \(I>0,D>0,h-k_*>0\) for the real inputs. The absolutely convergent series at signed scalar products solves the same quadratic. Along real scaling of the incident momentum and face slopes from zero to their values, convergence is uniform by the positive bounds below. The roots remain separated, and the series starts on the smaller root. Thus the extension agrees with the exact physical equations.

## 3. Bounding angular frequencies directly

Use independent formal components \(w^\pm=w_x\pm i w_y\), with
\[
 v\cdot w=(v^+w^-+v^-w^+)/2.
\]
The two components are conjugates on real inputs. A physical slope of magnitude \(r_j\) has components \(r_j Z_j^{\pm1}\), with \(Z_j=\exp(i\theta_j)\). We work with Laurent series in the three independent rotor phases. Majorization means that each absolute Laurent coefficient is bounded by the corresponding nonnegative coefficient. Products preserve it by convolution.

Initialize both \(q_0^\pm=Q_0\) and both \(X^\pm=B+6Q_0/z(Q_0)\) in the majorizing series. At stage \(j\) take \(u^\pm=U Z_j^{\pm1}\), \(v=U^2\). Calculate \(k\) by (2) at \(n=N_*\), and \(q'=q+ku\). In position factors replace \(1/h\) by \(1/A=(1-q^+q^-)^{-1/2}\). This bound follows termwise from the binomial coefficients multiplied by \(n^{-1-2\ell}\le1\). With \(Z'=\sqrt{1-q'^+q'^-}\) and \(G=15,15,200\), use
\[
 P=X+3q/A,\qquad
 X'=P+Gq'/Z'
       +\frac{(u\cdot P) k}{Z'(1-u\cdot q/A)}(u+q/A).           \tag{3}
\]
The plus sign majorizes the subtraction in (1). The reciprocals use positive geometric or binomial series. The index upper bound for the kick and the index lower bound for \(1/h\) are separate bounds. No single physical system need attain both.

Denote the final positive \(X^+\) by \(M(Z)=\sum_m M_m Z^m\). The scalar evaluations below establish finiteness at their positive arguments, hence absolute convergence on the unit torus. To see this directly, at each evaluation apply Section 2 to the positive momentum components, then the geometric and binomial bounds in (3). Nonnegative sums may be regrouped before convergence by monotone convergence. In particular the unweighted evaluation at \(\mathbf 1\) converges. All actual spot coefficients \(F_m\) for the complex spot \(F=X_x+iX_y\) satisfy \(|F_m|\le M_m\). The argument also dominates the power series before grouping by \(m\), justifying the real scaling argument of Section 2.

The rational checks give, for \(R=7/4\),
\[
 M(\mathbf 1)>223,\qquad
 \sum_{\sigma\in\{-1,1\}^3} M(R^{\sigma_1},R^{\sigma_2},R^{\sigma_3}) <3350,\qquad
 M(6,6,6)+M(1/6,1/6,1/6)<2220.                               \tag{4}
\]
All quantities in (4) are in mm. For an upper evaluation use upper bounds on \(q^\pm,X^\pm\), so the positive arguments \(a,c\) are bounded above. Round roots down for \(h,\sqrt D,A,Z'\), giving lower denominators and upper kicks and positions. In particular \(I\) stays positive before it is squared. The sign of every rounding reverses for a lower evaluation. The checker separately verifies \(D>0.00009,\ q'^+q'^-<0.868,\ h>k,\ A>u\cdot q\) at the upper corner and axial evaluations. The unweighted positive input is covered directly by the same checks at \(\mathbf 1\).

For clarity, (4) bounds an auxiliary positive series. The 223 lower bound is on its mass, with no lower bound asserted on the size of a physical spot.

**Uniform truncation theorem.** Keep the modes
\[
 \mathcal S_{K,H}=\{m\in\mathbb Z^3:\ \|m\|_1\le K,\quad |m_1+m_2+m_3|\le H\}.
\]
For integers \(K\ge3,\ H\ge0\), the sum of coefficient magnitudes omitted, hence the pointwise Euclidean error in mm, is bounded by
\[
 T(K,H)=\frac{1566}{(7/4)^{K+1}-8}+\frac{1774}{6^{H+1}-2}.       \tag{5}
\]

To prove this, summing the eight evaluations multiplies \(M_m\) by \(\prod_i(R^{m_i}+R^{-m_i})\), which is at least 8 and at least \(R^{\|m\|_1}\). Subtract \(8M(\mathbf 1)\). The remaining sum is nonnegative and less than \(3350-8\cdot223=1566\). Outside the first cutoff each remaining weight is at least \(R^{K+1}-8\). For the second cutoff the two evaluations multiply \(M_m\) by \(6^{\sum_i m_i}+6^{-\sum_i m_i}\). Subtract \(2M(\mathbf 1)\) and apply the same argument. Add the two tail bounds.

| \(K\) | \(H\) | Error below, µm |
|---:|---:|---:|
| 23 | 7 | 3.358 |
| 26 | 9 | 0.459 |
| 29 | 10 | 0.085 |

The angular modes become temporal frequencies \(m\cdot f\). No separation, phase coverage, uniform clock or nonzero lower bound on a kick occurs in (5). The [November 30 expansion](../guarantee_2026_11_30/PROOFS.md#3-exact-expansion-of-the-ray-trace) bounds discarded total Taylor degree on a smaller optical class. Equation (5) discards angular modes, retaining all Taylor degrees inside a mode. Its constants do not bound an existing ninth-degree implementation.

## 4. Computing the retained modes with bounded aliasing

At \(K=26,\ H=9\), the 9,853 modes have distinct residue pairs
\[
 (14m_1-13m_2\bmod 547,\ \ m_1+m_2+m_3\bmod 19).
\]
Indeed, the difference of two modes with the same residues has sum zero and 1-norm at most 52, so it is \((p,q,-p-q)\) with each entry at most 26 in absolute value. Then \(14p-13q\) is \(0\) or \(\pm547\). At zero, \((p,q)=(13t,14t)\), which forces \(t=0\). At 547, \((p,q)=(14+13t,-27+14t)\). The first bound gives \(t\le0\) and the second \(t\ge1\). Negation handles \(-547\).

For fixed optics evaluate the analytic expression at the following 547 by 19 phase grid, in turns,
\[
 \left(\frac{14a}{547}+\frac b{19},
       -\frac{13a}{547}+\frac b{19},
        \frac b{19}\right),\quad 0\le a<547,\quad 0\le b<19,
\]
where the grid indices are integers. The normalized two-dimensional discrete Fourier transform sums the exact coefficients in each residue by character orthogonality. Use the value at each selected residue as the corresponding coefficient. Since retained residues are distinct, each discarded coefficient contaminates at most one retained coefficient. The total contamination is at most \(T(26,9)\), so the uniform error is bounded by \(2T(26,9)<0.918\) µm. These are model evaluations for given optical parameters, independent of the observed scan. Roundoff in evaluating the lattice would need a separate bound.

For any fixed proposed parameters, let \(E\) be maximum absolute coordinate error against observations and \(\widetilde E\) its value with this polynomial. Then \(|E-\widetilde E|<0.000918\) mm. The same bound applies to the infima over any common nonempty feasible domain. Physical traversal must use the original constraints in both domains.

## 5. A bound on the rotating coefficients of the physical fan

This section uses only physical samples. Set
\[
 Q=(.050,.238,.445,.6935),\quad Z=(.998,.971,.895,.720),
 \quad K=(1.051,1.157,1.390),\quad L=.951.
\]
Here \(Q,Z\) have indices 0 to 3 and \(K\) has indices 1 to 3. Then
\[
 |q_j|\le Q_j,\quad z(q_j)\ge Z_j,\qquad
 L(n_j-1)\le k_j\le K_j(n_j-1).                                 \tag{6}
\]

For the lower kick bound use \(I\le n\sqrt{1+U^2}\) and \(\sqrt D=z(q')-u\cdot q'\le\sqrt{1+U^2}\) by Cauchy–Schwarz. Then \(1/\sqrt{1+U^2}>L\). For the upper bound, assuming the preceding \(Q_{j-1}\), write \(s=Q_{j-1}\). The checker verifies
\[
 2K_j(\sqrt{n^2-s^2}-Us)>n+1+(1+U^2)K_j^2(n-1)
\]
at \(n=1,N_*\), hence throughout the interval by concavity of the left side. This ensures \(I>0\). For \(n>1\) the kick quadratic is negative at \(K_j(n-1)\), proving strict discriminant and the upper bound on its smaller root. At \(n=1\), \(D=I^2\) and \(k=0\). The inequalities \(Q_{j-1}+UK_j(N_*-1)<Q_j\), \(Q_j^2+Z_j^2<1\), and \(h\ge Z_{j-1}> K_j(N_*-1)\) prove the induction and forward axial sign for all phases, including those with invalid flight lengths.

Let \(h_j\) denote the incoming axial glass momentum as in Section 1, \(z_j=z(q_j)\), \(\ell_j=3+\Delta_j\) the internal axial travel and \(f_j=G_j-\Delta_j\) the air travel. The [fan decomposition](../global_2026_11_18/bridge_cone.md) gives the exact spot at each time,
\[
 F=b+Tq_0+\sum_{i=1}^3 C_i u_i,\qquad
 C_i=k_i W_i,\qquad
 W_i=f_i/z_i+\sum_{j>i}(\ell_j/h_j+f_j/z_j).                    \tag{7}
\]
Here \(T\) is a real scalar that may vary with time. This follows by summing displacements and using \(q_i=q_0+\sum_{j\le i}k_j u_j\). The factors \(C_i\) may vanish at index one.

The upper bounds on \(\Delta_i\) are \(D_i^+=(2.5,4.5,8.7)_i\) mm. To verify, initialize \(A_1=B+6Q_0/Z_0\). Given \(|X_i|\le A_i\) at entry,
\[
 \Delta_i\le
 \frac{U(A_i+3Q_{i-1}/Z_{i-1})}{1-UQ_{i-1}/Z_{i-1}}<D_i^+ .
\]
For \(i<3\), nonnegative flight lengths totaling \(3+g\le18\) give \(A_{i+1}=A_i+18Q_i/Z_i\).

Let \(x_+=\max(0,x)\) and put \(J=d-8.7+11.7/N_*\). Define
\[
\begin{split}
 W^-_3&=d-8.7,\qquad W^-_2=J+(g-4.5)_+,\qquad
 W^-_1=J+(3+g)/N_*+(g-2.5)_+,\\
 W^+_i&=(d+3)/Z_3+\sum_{j=i}^{2}(g+3)/Z_j.
\end{split}
\]
They bound \(W_i\) from below and above. For the last whole block,
\(\ell_3/h_3+f_3/z_3\ge\ell_3/N_*+f_3\ge J\).
For other whole blocks use \((3+g)/N_*\) below and \((3+g)/Z_j\) above. Define
\[
 a_i=LW_i^-,\quad b_i=K_iW_i^+,\quad
 M_i=(a_i+b_i)/2,\qquad \rho_i=(b_i-a_i)/(b_i+a_i).
\]
These constants depend on distances but are shared across the record. Equation (7) now has
\[
 C_i=(n_i-1) M_i(1+\delta_i),\qquad |\delta_i|\le\rho_i.         \tag{8}
\]
Set \(\delta_i=0\) for air. Uniform upper bounds \(\bar\rho\) are

| Distance | \(\bar\rho_1\) | \(\bar\rho_2\) | \(\bar\rho_3\) | \(\|\bar\rho\|_2\) below |
|---|---:|---:|---:|---:|
| \(d\ge20\) | .367 | .445 | .611 | .841 |
| \(d\ge50\) | .287 | .343 | .446 | .632 |

Also \(M_i>d+(3-i)(g+3)\), so \(A_i^*=(n_i-1)r_i M_i\) dominates the paraxial amplitude \((n_i-1)r_i[d+\sum_{j>i}(g+3/n_j)]\). All these inequalities become affine in \(d,g\) after multiplying by positive denominators, separately on the intervals split at \(g=2.5,4.5\). The checker verifies the vertices.

## 6. Eliminating the unknown beam and all three amplitudes

Let \(m\) observations have two real coordinates, with absolute error at most \(\epsilon\) per coordinate. Let \(P=I-\mathbf1\mathbf1^\top/m\) and \(Y=P Y_{\rm obs}/\sqrt m\), where the observations form the rows of \(Y_{\rm obs}\). Center the times \(\tau_j=t_j-\bar t\), absorbing the shift in the unknown phases. For a proposed speed cell \(|f_i-\nu_i|\le w_i\) define the \(m\times2\) matrix \(B_i\) with rows
\[
 m^{-1/2}\big(\cos(2\pi\nu_i\tau_j),\,\sin(2\pi\nu_i\tau_j)\big).
\]
Set \(\Phi=P[B_1\ B_2\ B_3]\) and
\[
 \xi_i=2\pi w_i\sqrt{m^{-1}\sum_j\tau_j^2},\qquad
 \eta=\left[\sum_i\big(\bar\rho_i\|B_i\|_2+(1+\bar\rho_i)\xi_i\big)^2\right]^{1/2}.      \tag{9}
\]
Matrix norms are spectral norms unless marked otherwise.

**Necessary condition.** Every physical fit in the cell has some unit \(e\in\mathbb R^2\) and \(\alpha\in\mathbb R^6\) with
\[
 \|Ye-\Phi\alpha\|_2\le\eta\|\alpha\|_2+\sqrt2\,\epsilon,\qquad
 \|\alpha_{2i-1:2i}\|_2=A_i^*.                                    \tag{10}
\]

Choose \(e\perp q_0\), arbitrary if \(q_0=0\). This kills the entire varying \(Tq_0\) term in (7). Centering kills the fixed offset. Projection of a unit rotating vector on \(e\) is a cosine-sine pair with a unit coefficient vector, giving the stated block lengths. Speed variation changes each \(B_i\) by at most \(\xi_i\) in Frobenius norm by the unit-circle chord bound. The diagonal multiplier with entries \(\delta_i\) in (8) has norm at most \(\bar\rho_i\), and centering is a contraction. Summing by Cauchy–Schwarz gives (9). The projected measurement error is bounded by \(\sqrt2\,\epsilon\) in the normalized norm.

**Bound on cancellation.** If \(\sigma_{\min}(\Phi)>\eta\) (minimum over all unit vectors in \(\mathbb R^6\)), then
\[
 \|(A_i^*)_{i=1}^3\|_2\le
 \frac{\|Y\|_2+\sqrt2\,\epsilon}{\sigma_{\min}(\Phi)-\eta}.       \tag{11}
\]
This follows immediately from (10). For an evenly spaced record, distinct nonzero DFT bins with all six signed bins distinct give \(\sigma_{\min}=1/\sqrt2\) and \(\|B_i\|_2=1/\sqrt2\). At zero cell width the right side of (11) is therefore less than or equal to \(\sqrt2(\|Y\|_2+\sqrt2\epsilon)/(1-\|\bar\rho\|_2)\). By continuity a positive cell width is permitted. Coincident speeds, a stationary wedge and exact mirror frequencies can defeat this condition. A failure of (11)'s hypothesis gives no conclusion about the presence of cancellation.

**Exclusion test.** For any \(t>0\), form
\[
 H=\Phi^\top\Phi-(1+t)\eta^2 I_6.
\]
If \(H\) is positive definite and
\[
 \lambda_{\min}\left(Y^\top Y-
        Y^\top\Phi H^{-1}\Phi^\top Y\right)>2(1+1/t)\epsilon^2,  \tag{12}
\]
then no physical fit in the whole speed cell exists. Indeed, squaring (10) and applying Young's inequality gives
\[
 e^\top Y^\top Ye-2 e^\top Y^\top\Phi\alpha+\alpha^\top H\alpha
 \le 2(1+1/t)\epsilon^2.
\]
Minimize the left side in \(\alpha\) by completing the square, then minimize over unit \(e\), yielding the contradiction. Equivalently, positive definiteness of the symmetric block matrix with diagonal blocks \(H\), \(Y^\top Y-2(1+1/t)\epsilon^2 I_2\) and off-diagonal block \(-\Phi^\top Y\) certifies exclusion. This formulation needs only a verified positive-definiteness check. An upper bound on \(\eta\) is sufficient. For actual use the trigonometric sums and matrix inequalities must also be enclosed.

For example, the zero-width orthogonal frequency regime above has \(\sigma_{\min}>\eta\). If \(\Phi^\top Y=0\) and both singular values of \(Y\) exceed \(\sqrt2\epsilon/\sqrt{1-\|\bar\rho\|_2^2}\), a \(t\) just below \(\|\bar\rho\|_2^{-2}-1\) gives strict exclusion, hence also exclusion of a neighborhood. This describes a whole family of observations and clocks. It does not imply that every undesired speed region can be excluded.
