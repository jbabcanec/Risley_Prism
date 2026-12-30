# Audit of the common-rotation planes

This audit concerns the three-active part of [the phase-rank proof](SnellSharp.md). I use the December launch and hardware bounds, positive angular roots on the real torus, and signed continuation of axial travel. The complex dot product is bilinear. No inequality for a real ray can be imposed on the continued complex ray. I found no counterexample or unclosed case in these written arguments. The verdict concerns rank somewhere on each plane and hence interior on every relatively open patch. It gives no lower bound on the area of such a patch.

## Transport of the identities

The use of one fixed screen polynomial is essential. If rank is everywhere at most one and some derivative is nonzero, that derivative persists in a neighborhood of the point. Rank there is one. The constant rank theorem puts the local image on a smooth arc, which the corresponding one-variable restriction covers near the point by its nonzero derivative. Each coordinate of that restriction is algebraic over one rotor exponential since the rates are integers. The resulting polynomial vanishes on an open part of the parameter plane, hence everywhere by real analyticity. The constant case is immediate. One irreducible factor suffices, since a product of finitely many analytic functions vanishing identically on a connected open domain has a factor vanishing identically. An affine change from Cartesian to the two complex coordinates preserves polynomial nontriviality.

Here is an independent check that choices of signs are legitimate. For a fixed real nonzero input momentum write \(a=1+r^2,\ c=n^2-1,\ h^2=n^2-|q|^2\). The kick \(k\) satisfies \(ak^2-2Ik+c=0\). The two critical values of the incidence on the punctured rotor line are the angular extrema. Composing with a nonzero integral power does not add critical points there. The angular margins put both critical values strictly above \(\sqrt{ac}\). Consequently the discriminant has simple zeros, giving a genuine quadratic field.

For the next index set \(t=\sqrt{n_{\rm next}^2-1}>0\) and \(\eta_\pm=h\pm it\). The norm from the kick field of the next glass radicand is exactly
\[
 N((h-k)^2+t^2)=
 \prod_{\eta=\eta_+,\eta_-}
       \frac{a\eta^2-2I\eta+c}{a}.
\]
The two linear factors in \(I\) have nonreal conjugate roots since
\(\operatorname{Im}(a\eta+c/\eta)=\operatorname{Im}(\eta)(a-c/|\eta|^2)\) and \(|\eta|^2>h^2>c\). Each zero above them is simple. A square has square norm, so both glass signs really occur over the large kick. This proof needs no assumption on the third kick's irreducibility.

More explicitly, clear the denominators of the screen identity and multiply its two evaluations at the possible final kicks. The resulting symmetric expression belongs to the lower field and vanishes there. At every regular specialization on either lower sheet at least one final kick therefore works. If a denominator were identically zero on an extraneous component, one would first restrict to the field of the chosen physical germ. In the present application \(I_3\) is nonzero on the physical germ and \(z_3=0\) on either root requires \((1+r_3^2)h_3^2-2I_3h_3+n_3^2-1=0\). The left hand side equals \(|q_2+h_3 a_3|^2-1\) on the real torus. It is strictly negative since \(0.445+1.55\cdot0.325<1\). Generic specializations avoid finitely many poles or zeros of nonzero field elements. A subsequence with one of the finite list of asymptotics suffices, so a continuous choice at infinity is unnecessary.

## Individual attacks

### [Distinct rates](Distinct.md)

With \(A=a_2^+\), the leading second-kick relation is \(q_2^-\to q_1^-/(1+r_2^2)\). Dropping the incoming term here would give the wrong sign in the next incidence. The exit plane gives \(A E_2^-\to-2K-6\), so \(A p_2^-\to G-3-K\). For \(0<l<m\) both \(J\) and the selected \(B\) vanish. The argument uses \(J/B\to0\), which still holds. The small-kick error in the two normalized slopes is \(O(1/h_3^2)\) or smaller. In the large-kick opposite slope the two coefficients sum to \(1+r_3^2-r_3^2=1\). These checks preserve both product limits, including zero leading coefficients. For a nonzero limit one coordinate diverges as long as \(l\ne0\).

The finite-list argument also works when the maximal exponent difference is negative. Dividing by that power leaves the terms with largest difference as a nonzero polynomial in the product. Include zero separately for cancellations. With nonzero launch tilt, \(q_1=0\) can only occur when the first face opposes the launch. The numerator of \(K\) cannot vanish identically because a fixed vector cannot be collinear with every vector on the translated circle \(a_1+W_1\), and with zero fixed vector the remaining air factor is \(G/(1-a_1\cdot W_1)>0\). The norm test excludes any nonzero constant \(K\). In axial launch \(0<V_0<U_0\) and \(V_0<9<d\) hold even at maximal gap. The positive glass sign excludes both candidates for \(l>m\). For \(l<m\) its only candidate is strictly above both negative-sheet candidates when \(U_0\ge d\). For \(U_0<d\) the negative-sheet small candidate is negative and the other is strictly below the positive-sheet candidate. This includes \(U_0=d\).

The displacement argument uses real linearity at fixed phases. The three Fourier modes follow by rotating the input back and the output forward once. The determinant's modes 2, 1 and 0 yield the stated equations. When \(B_0\) is nonzero somewhere, analyticity forces \(A_0\) constant and multiplication by \(\bar f\) gives \((B_0\bar f^2)'=0\) without dividing by \(f\). Thus zeros of the centered spot do not invalidate the cubic argument.

### [Free middle](FreeMiddle.md)

The \(l=0\) large kick has finite limiting coordinates. The divergent-coordinate test works only on the small kick. Outside the preimage of finitely many values of \(K\), that test excludes the small kick for either sign. Both finite identities follow on an open interval and therefore in the first-slot field.

An alternate justification of the exchange of the two curves uses only field isomorphisms. Let \(x_\pm=(X_\pm+d)/B\) and \(y_\pm=(X_\pm-d)B\). Both pairs have the same irreducible relation and transcendence degree one because \(x_\pm y_\pm=X_\pm^2-d^2\) is nonconstant. The isomorphism between their generated fields matching the two coordinates extends across \(X_+^2=x_+ y_++d^2\), with image of \(X_+\) equal to \(X_-\) or \(-X_-\). In the first case it also fixes \(B\). This contradicts the distinct means of the conjugates, which follow from sign symmetry of \(K\). In the second case \(B\) goes to \(-B(X_--d)/(X_-+d)\). As \(X_-\) diverges at a finite nonzero \(B_*\), the paired \(X_+\) diverges over \(-B_*\). In terms of \(U\) this is exactly the required pairing \(U_*\leftrightarrow -U_*\).

For \(I_1=0\) the two imaginary kicks have nonzero real-part axial momentum, and \(h_2^2\) has a nonzero imaginary part. Thus no cancellation occurs except the stated \(p_0=-3q_0/H\). In that exception the \(z_1=0\) pole has nonzero coefficient proportional to \(G\). The positive-root bound uses \(r^2(2H^2+H)+Hr q<0.70<1-q^2\) at the stated caps. At \(-U_*\) neither incidence nor axial momentum can vanish. A vanishing \(q_1^-\) there would require \(|U_*|\le (H+1)r/q\). This leaves every branch bounded and contradicts the pairing.

### [Free first with tilt](FreeFirstTilt.md)

The sign choice is independent of the first phase. It bounds the real parts of \(D\) and \(J\) away from zero, including purely imaginary \(\nu\). The scaling preserves the bilinear norm. If \(v=W+b\), the large-kick coefficient of \(x\) is \(e-2(e\cdot v)v/(v\cdot v)\), whose square expands to \(e^2=1\). This works over the complex numbers because \(v\cdot v=J\ne0\). Both limiting products are monic quadratics. A nonzero product forces divergence of the unscaled plus coordinate, so the finite-list contradiction applies.

### [Locked downstream pair under axial launch](LockedAxial.md)

Real \(s<0\) and \(0<s\le1\) require the additional odd-order-zero argument. The real parameter \(\kappa\) in that proof is allowed to have complex angular preimages. In the first range the physical minimum is positive and lies on the decreasing part of the inverse incidence. Before it the incidence is above the entire physical range. In the second range the negative half-line has negative incidence throughout. The sign change of the discriminant occurs away from the angular critical values, and the next glass radicand stays positive there. Thus \(\kappa\) is a local coordinate at the odd-order zero. Both final roots are available even when \(s=1\) or \(\tau=-1\), where division by the large-kick denominator would fail.

When \(H\ne1\), the small kick is negative in squared product on the positive glass sheet. For real \(s>1\) the large product is negative as well. For nonreal \(s\) the imaginary part has the sign of \(\operatorname{Im}s\) since the bracket is greater than \(20-144(0.106)=4.736\). For \(H=1\), \(s=2/(1-\alpha)>2\), the incidence tends to a finite nonzero value and the two possible limits may coincide. The real candidate is strictly between zero and \(C+B\) in its shift \(\lambda\), and the imaginary candidate has nonzero imaginary part in the product because \(2\mu<C+B\). This covers the discriminant-zero limit without a separate branch choice.

### [Free last](FreeLast.md)

Both pole tests recover finitely many incoming momenta. At \(q=0\) no direction is needed. At \(p=-3W\) the inequality \(|q|+rh<1\) makes the substitute pole nondegenerate. With constant incoming momentum, the transport matrix has positive symmetric part. Its inverse transpose preserves a positive pairing with any fixed nonzero position derivative, giving degree zero in contrast with the final angular derivative's degree one. The opposite-kick case cannot keep the position constant, since the perpendicular choice gives strictly positive coefficient of the first kick's projection. The bound \((15+0.325\cdot7.4)0.238/0.971<3/0.325\) suffices even for signed travel.

## Scope of the verdict

The checks above concern the common-rotation part of the active-angle equivalence. The remaining plane classes, the sharp length and sensitivity classifications, and numerical recovery are separate questions.

### Boundary of the Lean checks

The following entries use the public names in [Resonance.lean](Resonance.lean). The left column gives hypotheses which a full formalization would have to supply from the physical trace.

| Starting data | Verified deduction |
|---|---|
| Positive first air and second glass coordinates in the prior, glass equation, both lists of candidate products | `resonance_axial_sheets` excludes a nonnegative common value. Both orderings are allowed. |
| A nonzero complex polynomial given by its finite support | `resonance_product_limits` and `resonance_finite_ends` give a finite set of product limits on exact sequences on that curve with either inverse coordinate tending to zero. The set includes zero. |
| Infinite input set and ordinary distinct-rate candidates attained as such ends | `resonance_tilt_polynomial` yields a contradiction for either choice of scale or glass sign. |
| Infinite input set, fixed locked ratio, two candidate limits for each admissible sign | `resonance_locked_polynomial` chooses a sign with both denominators nonzero and excludes the alternatives using the exact reflected quadratic. |
| Real prior bounds, accessible small kick for real ratios at most one, the ordinary product or exceptional shift equations as appropriate | `resonance_locked_axial` rules out all real and nonreal ratios, including a repeated root of the exceptional quadratic. |
| Continuous squared radius and both scalar identities obtained after the Fourier reduction | `resonance_axial_displacement` forces a constant centered squared radius through the cubic equation. |
| A positive pole candidate satisfying either defining equation in the free-middle case | `resonance_middle_opposite` proves the strict size comparison and excludes a zero of the minus momentum at the opposite rotor. |
| Vieta identities and the real angular margins | `resonance_glass_norm` and `resonance_glass_level` check the cleared norm formula and nonreality of its incidence levels. |

The missing Lean steps include proving the algebraic continuation and the nonsquare claims in the actual function fields, producing the asymptotic sequences with the required sign choices, deriving the Fourier identities and proving infinite range of the incident parameter. The free-middle exchange and the free-last pole and winding arguments above are written proofs. No theorem in this module alone implies differential rank two for a Snell trace.
