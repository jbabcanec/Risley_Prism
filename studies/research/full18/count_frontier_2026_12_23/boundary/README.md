# Two-wedge diameter and the exact threshold

**Research proof and rational interval replay, December 23.** In the [December optical prior](../../proof_search_2026_12_03/TARGET.md), the greatest distance between any two spots of a single at-most-two-active scanner is \(W\), with

\[
189.212787320 < W < 189.212787322 \ \mathrm{mm}.
\]

This diameter bound applies to arbitrary motion and unknown camera translation. Equality has a specific optical realization described below. A target pair more than \(W+2e\) apart at tolerance \(e\) excludes every such scanner. This improves on applying the [earlier enclosing disk test](../../window_inverse_2026_12_22/extent.md) alone. The two tests can be used together. An 800-position synthetic example at 0.7 mm in [test_diameter.py](test_diameter.py) verifies a three-active solution and excludes two by this bound, while the previous enclosing disk test is inconclusive.

For constant signed speeds and a single continuous observation window, the 15,458 integer points in [IntegerContact.csv](IntegerContact.csv) have **minimum three at the exact two-active infimum**, and **minimum two immediately above it**. The threshold is the algebraic number \(e_*=69\sqrt2-W/2\) mm, approximately \(2.974342143\) mm. A positive-gap sequence by itself cannot resolve this limiting case. The construction settles this family of equalities and strengthens the earlier real-coordinate [nonattainment theorem](../../window_inverse_2026_12_22/closure.md) to integer inputs. It leaves the general contact decision open, including unrestricted simultaneous rational data and rational threshold. This is a proof with arithmetic checks, without end-to-end Lean verification.

## 1. Global diameter

Take an arbitrary unit support direction \(n\). Maximize the projected difference of two weakly valid phase spots of the same hardware. The compactness and preliminary bounds of [closure, Sections 5.1 and 5.2](../../window_inverse_2026_12_22/closure.md) apply with all sixteen directions equal to \(n\). Their centered trial works in every direction. The estimates depend on the Euclidean tilt and position bounds, so the choice of horizontal axis in that proof is immaterial. In particular the width exceeds 187.15 mm. Both wedges are genuinely active, the common gap is 15 mm and the screen distance is 200 mm. Every selected ray lies in the strict band \(y=e_1\cdot e_2>0\), where \(e_i\) are the active unit face directions. The entire closed band \(y\ge0\) has strict travel for these distances.

Use each ray's own signed normal \(\nu=n\) or \(-n\). For its two outgoing transverse kicks of magnitudes \(b_1,b_2\), those estimates give

\[
 .087<b_1<.188,\quad .106<b_2<.207,\qquad
 b_1 c+b_2 d>.2944,\quad c=\nu\cdot e_1,\quad d=\nu\cdot e_2 .
\]

Consequently \(c>.46,d>.51\). The kick bounds \(b_i\le r_i K_i(N_i-1)\), \(K=(1.051,1.157)\), yield tangent lower bounds .15 and .166 and index lower bounds 1.254 and 1.281, respectively. The strict guards permit all sufficiently small one-sided changes of the material and prism settings used next. Tilted index-one slots can be flattened without changing a spot. A flat slot may retain arbitrary glass.

### The scalar calculation

Let \(p\) be the transverse source position and \(q_0\) the initial transverse optical momentum. The implementation uses \(a=\nu\cdot q_0,\ Q=|q_0|^2,\ (u,v)=(q_0\cdot e_1,q_0\cdot e_2),\ (\ell,m)=(p\cdot e_1,p\cdot e_2)\). For each kick with incident squared momentum \(Q_i\), direction dot product \(u_i\), tangent \(r_i\) and index \(N_i\), compute

\[
 H_i=\sqrt{N_i^2-Q_i},\quad I_i=H_i-r_i u_i,\quad
 S_i=\sqrt{I_i^2-(1+r_i^2)(N_i^2-1)},\quad
 k_i=(N_i^2-1)/(I_i+S_i),\quad b_i=r_i k_i.
\]

The new squared momentum is \(Q_i+2b_i u_i+b_i^2\). Write \(z_j\) for the outgoing axial air momentum after kick \(j\), with \(z_0=\sqrt{1-Q}\). The two inputs are \(u_1=u,\ u_2=v+b_1 y\). For the inactive glass index \(g\) write \(h_j=\sqrt{g^2-|q_j|^2}\). Indicator subscripts denote the pair of active slots. Set

\[
\begin{aligned}
 T&=6/z_0+1_{23}(15/z_0+3/h_0),\\
 U&=(3+r_1(\ell+Tu))/I_1,\qquad
 V=(18-H_1U)/z_1+1_{13}(15/z_1+3/h_1),\\
 Y&=(3+r_2(m+(T+U)v+Vu_2))/I_2,\\
 Z&=(203+15\,1_{12}-H_2Y)/z_2+1_{12}3/h_2 .
\end{aligned}
\]

The projected spot relative to the source is

\[
 F=(T+U)a+(V+Y)(a+b_1 c)+Z(a+b_1 c+b_2 d).
\]

These expressions sum the glass and air displacements with exact Snell refraction. The two signed projections sum to the width, cancelling the common source and camera translation.

[width.py](width.py) encloses values and derivatives with integer endpoints in units \(2^{-70}\), rounding outwards. For the material derivatives it uses the implicit relation
\(dk_i=(N_i\,dN_i+r_i k_i^2\,dr_i-k_i\,dI_i)/S_i\).
Intersections in the tight evaluation use the above bounds and those of closure Section 5.1 on the value at a physical maximizer. Derivatives do not differentiate the clipping operations. The later comparison on an independent product of scalar intervals uses no clipping.

The signed derivatives with respect to both tangents exceed 8, so both are maximal. With these tangents the signed index derivatives exceed 6, so both active indices are 1.55. In placement 12 the downstream passive index derivative is negative, forcing \(g=1\). We keep the entire passive index range in the other placements.

### Alignment estimate and endpoint rigidity

Let \(A=5\sqrt2\), \(t=\sqrt2\tan 2^\circ\), \(B=t/\sqrt{1+t^2}\). Thus \(|p|\le A, |q_0|\le B\). Choose the sign of \(n\) so \(x=n\cdot q_0\ge0\). Write \(P=n\cdot p\) and let \(\eta,Z_0\) be the perpendicular components of \(q_0,p\). For aligned face directions \(e_i=\nu\) on each signed ray, write the sum as \(W_0(x,Q,P)\), including the fixed layout and any passive index as implicit arguments.

The derivative enclosures in the code hold on the entire box between each actual scalar tuple and its aligned counterpart. In particular \(F_y>0\). In the table, \(A_i\) bounds \(F_c,F_d\) from below, \(B_i\) bounds \(|F_u|,|F_v|\) from above, and \(C_i\) bounds \(|F_\ell|,|F_m|\) from above.

| Placement and kick | \(A_i\) | \(B_i\) | \(C_i\) | \(D_i<A_i-.05B_i-7.08C_i\) |
|---|---:|---:|---:|---:|
| 12, first | 41.61 | 62.31 | .101 | 37.7 |
| 12, second | 39.49 | 54.29 | .165 | 35.6 |
| 13 or 23, either | 35 | 63 | .165 | 30 |

For \(c_i=\nu\cdot e_i\), the angular gain per signed ray above alignment is at most

\[
 \sum_i\left[-D_i(1-c_i)+(B_i|\eta|+C_i|Z_0|)\sqrt{2(1-c_i)}\right].
\]

Indeed the displacement of each incident dot product from its aligned value is at most \(.05(1-c_i)+|\eta|\sqrt{2(1-c_i)}\), and likewise for the source with \(7.08,|Z_0|\). The \(y\) term can only reduce the projection. Maximize the displayed quadratic in each square root and sum the two rays. Using \((s+t)^2\le2(s^2+t^2)\) gives

\[
 W_{\rm actual}\le W_0(x,Q,P)+2K_b(B^2-x^2)+2K_c(A^2-P^2),
\]

where \(K_b,K_c\) bound the sums of \(B_i^2/D_i,C_i^2/D_i\). Use \(187,.00104\) for placement 12 and \(265,.00182\) otherwise.

For fixed \(x,Q\) the aligned width is affine in \(P\), directly from the formulas. Its partial \(Q\) derivative is positive at both endpoints \(P=\pm A\) on the extended scalar box and therefore everywhere in between. Replace \(Q\) by \(B^2\). Outside placement 12 with \(x\ge.038\), bound the aligned width by the larger endpoint and the last gain by \(2K_c A^2\). The checker covers \(x\) by 380 intervals of width .0001 in placement 12 and 20 intervals of width .0025 in each other placement. The resulting bound is below 189.21 mm.

On the remaining interval the code checks \(\partial_x W_0(x,B^2,-A)>43\) and \(\partial_P W_0(x,B^2,P)<-.031\) in twelve boxes of length .001. The latter derivative is independent of \(P\). The two gains have respective slopes in absolute value at most \(4K_bB<43\) and \(4K_cA<.031\). The upper bound is maximized only at \(x=B,P=-A\). At that point \(\eta=Z_0=0\), so equality requires both \(c_i=1\) for each signed ray.

Hence the global diameter is exactly \(W=W_0(B,B^2,-A)\) for slots 1 and 2. Equality in the original square bounds for tilt and source requires \(n\) to be a diagonal. It is physically attained with both source tilts \(+2^\circ\), offset \((-5,-5)\) mm, active tangents \(\tan18^\circ\), indices 1.55 and the last slot air. A simultaneous half turn takes the beam between the two aligned supports. Reflections and whole-ray reversal account for the other choices of diagonal and endpoint order. Since the angles used in the hardware are rational multiples of \(\pi\), \(W\) is algebraic.

## 2. Contact test and integer obstruction

Register the support midpoint at the origin. For the maximizing optics the spot has the form
\(T_* q_0-Cn+L e_1+U_* e_2\)
where \(C\) is the support midpoint relative to the source, \(T_*=T+U+V+Y+Z,\ L=(V+Y+Z)b_1,\ U_*=Zb_2\).
Use \(\sqrt{L^2+U_*^2+2yLU_*}\) and the residual \(|T_*B-C|\) for upper and lower radial bounds. The checker verifies these four inequalities, preserved under reflections.

| Phase relation | Radius in mm |
|---|---:|
| \(y\ge0\) | \(>50\) |
| Perpendicular | \(<73\) |
| Aligned | \(>80\) |
| Opposed | \(<19\) |

Suppose a pair of observed points has distance \(W+2e\). Equality in the triangle inequality forces both extreme spots, fixes the registered midpoint and requires a diagonal pair. For constant rates, equal velocities force alignment throughout. Unequal velocities force an intervening opposition because the relative phase is affine, zero modulo a turn at both contacts, and changes by a nonzero integer between them. Thus a nondiagonal pair excludes every at-most-two scanner. For a diagonal pair the same exclusion holds if the smallest target distance from its midpoint is between \(19+e\) and \(80-e\), inclusive. This is the symbolic equality test in [diameter.py](diameter.py). The exclusion at exact equality uses constant rates.

Let \(B_0\) denote the image of the whole band \(y\ge0\) at these settings and registration. [integer_example.py](integer_example.py) takes 256 equally spaced angles on each motor measured from the diagonal, keeps pairs in this band, and rounds each spot to an integer pair with coordinate error below .5001 mm by outward interval evaluation. Add \(\pm(69,69)\) mm. The angle estimates use sine and cosine Taylor polynomials on a quarter turn with remainder bounds. The integer output is [IntegerContact.csv](IntegerContact.csv).

The [phase derivative estimates](../../window_inverse_2026_12_22/closure.md) in Section 5.3 give column norms less than 86 mm per radian throughout the band. The downstream matrix has norm bounded by \(225/.895^3\), before the remainder terms. Multiply by \(.188,.207\) and use the stated bounds \(1.18,1.104\) on normalized momentum columns and \(82,62\) on remainders. Rounding both lifted angles with the same nearest-grid tie convention preserves relative angle in the band because the half-width is exactly 64 steps. Each spot in \(B_0\) lies within

\[
 .708+2\pi(86)/256<2.97\ \mathrm{mm}
\]

of the rounded cloud. Every rounded point is within .708 mm of that image. The outer two points have distance exactly \(e_*\) from the support spots. The replay checks the pair diameter and radial test. No constant-rate at-most-two scanner attains the allowance \(e_*\).

For positive integer \(N\), in turns from the diagonal use
\[
 \theta_1(s)=Ns,\qquad\theta_2(s)=Ns+s/2-1/4,\qquad 0\le s\le1.
\]
The arc lies in the band. Given any desired relative angle, move its corresponding time by at most \(1/N\) to match the first phase exactly inside the window. The second angle changes by at most \(\pi/N\) radians modulo one turn. This supplies fitting two-active scans at every strictly larger allowance. A single active wedge has diameter below \(2\cdot239\cdot .196\) by the earlier projection estimate. Thus two are necessary immediately above the threshold.

## 3. Three suffice even slightly below the threshold

Retain the first two active slots, same launch and registration, and replace the final air slot with tangent \(u=.04\), index \(1.001\), phase \(\theta_3=\theta_1\). Retain the entire band. All following rational estimates are replayed by the function third in [width.py](width.py).

Write \(X,q,z\) for entry position, transverse momentum and axial air momentum there. The prior bounds give \(|X|\le18.5+(15+.325\cdot18.5).498<29,\ |q|<.445,\ z>.895\). The new glass momentum \(H\) exceeds .895, incidence \(I=H-u e_1\cdot q>.877\), discriminant root exceeds .875 and kick factor \(k<.0012\). The glass travel \(L=H(3+u e_1\cdot X)/I\) satisfies \(0<L<5\), leaving over 198 mm of air. The new transverse momentum \(q'=q+ku e_1\) has axial component \(z'>.895\). The change from the original air slot is
\[
 L q(1/H-1/z)+(203-L)(q'/z'-q/z).
\]
The first term has norm below .0032 mm. The second has norm at most \(203\cdot .0012u/.895^3\), so total displacement is below .017 mm. At each support, \(q\) points along \(e_1\), \(k\ge .001\) because the denominator is at most \(1.001+1\), and the scalar air-slope derivative is at least one. Both signed distances therefore increase by more than \(198(.001)u-.0032>.0047\) mm. The outer two target distances strictly decrease by that amount or more.

Hold angle one fixed and differentiate in angle two in radians. Before the last slot \(|\dot q|<.23\), so \(|\dot X|\le86+203(.23)/.895^3<153\), by subtracting the old air flight. Consequently \(|\dot H|<.115,\ |\dot I|<.125,\ |\dot k|<.00018,\ |\dot q'|<.231\). Logarithmic differentiation gives \(|\dot L|<19\). The two propagation slopes have norm below .5. Thus the new screen derivative is bounded by \(153+19+5(.23)/.895^3+203(.231)/.895^3<250\) mm per radian.

Set \(N=500000\) in the preceding scan, with \(\theta_3=\theta_1\). At 500000 seconds all speeds are below 3.5 turns per second. The additional approximation cost is at most \(250\pi/N\). This leaves the two outer distances below \(e_*-.002\) mm, keeps every rounded point covered and keeps every spot within the same allowance of the cloud. This deliberately conservative duration establishes existence. It is not a practical execution estimate.

## Replay

From the repository root use Python 3.11 with assertions enabled.

~~~powershell
python -B research/full18/count_frontier_2026_12_23/boundary/width.py
python -B research/full18/count_frontier_2026_12_23/boundary/integer_example.py
python -B -m unittest research.full18.count_frontier_2026_12_23.boundary.test_diameter research.full18.window_inverse_2026_12_22.test_closure
~~~

The diameter certificate uses a rational upper bound rounded outward. The contact certificate uses the exact symbolic expression for its tolerance. Replacing it by a rounded-up decimal could change the answer.
