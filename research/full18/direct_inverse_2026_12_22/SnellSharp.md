# What is sharp for physical Risley prisms?

[Current Lean scope and experimental results](PhysicalStatus.md) · [Remaining common-rotation test](CommonRotation.lean) · [Measured panels](field_replay/README.md)

The equivalence below is the written theorem. Lean proves both directions for up to two active slots and handles the transverse three-active case. The common-rotation implication remains unverified.

23 December 2026 · [Model](inverse_theorem.md) · [Fixed-phase length](PhysicalLength.md) · [Global sensitivity](AmbientSlots.md) · [Priority review](Priority.md) · [Checks](snell_verification.txt)

**In the December model a thin drawing can use only one independent direction of active prism angles.** Multiple prisms can rotate at different speeds along that direction. When only active angles count, there is no transverse variation in the nonzero-winding problem. Counting all three motor angles, including inactive slots, gives a different sharp result. One exact scanner with two flat plates attains all three intrinsic leading coefficients in the limit.

These claims apply to ideal sets traced continuously with the three fixed, flat-entry, tilted-exit slots, parameter bounds and vector Snell equations of the [December prior](../proof_search_2026_12_03/TARGET.md). “Thin” means empty planar interior. Thinness of a finite sample alone gives no information about the continuum it samples. No classification for other optical layouts or unbounded optical parameters is assumed.

## 1. The active angle theorem

For a phase set \(U=\phi+[0,1]w+H_V\), let \(\Pi\) retain the active slots, those with wedge tangent \(r_i>0\) and index \(n_i>1\). They include stationary prisms. A flat slot may shift a ray, but its rotation is invisible. A tilted index-one slot splits one straight flight. Its phase can affect clearance while leaving the screen unchanged. Use the signed analytic extension only to test identities. The following equivalence holds for the exact screen:
\[
 \boxed{\quad \operatorname{int}F(U)=\varnothing
     \quad\Longleftrightarrow\quad
         \dim\Pi(V+\mathbb Rw)\le 1 .\quad}
\]

**Proof.** The set \([0,1]w+V\) contains a relatively open patch in its span, and its linear projection contains such a patch in the projected span. In dimension at most one the image is covered by countably many images of bounded intervals under smooth curves and has zero area. In the other direction, any nonzero restricted two-row minor at a point of this patch gives an open screen patch by the inverse function theorem. Vanishing of the minor on a relatively open piece propagates analytically along the entire affine plane. The [uniform angular margins](../window_inverse_2026_12_22/extent.md) ensure this continuation even if travel would cease to be forward elsewhere.

For two active coordinates the entire angle plane is available. The [interval determinant proof](../geometric_inverse_2026_12_22/algebraic.md) gives a nonzero minor at quadrature for every placement of the two active slots. It allows a passive plate of nonunit index. For three active coordinates it suffices to treat every two-plane. Write \(m\ne0\) for its real normal and \(J_i\) for the three angular columns. The relevant minor up to a fixed nonzero factor is
\[
 m_1\det(J_2,J_3)+m_2\det(J_3,J_1)+m_3\det(J_1,J_2).
\]

The [angular-column proof](Nonvanishing.md) gives \(J_i\ne0\) everywhere and a homotopy of the unit column directions to the corresponding unit phase tangents. The following list exhausts the planes.

| Phase plane | Reason the minor cannot vanish identically |
|---|---|
| Normal not proportional to an integer vector | Its image is dense in the three-torus because its integer annihilator is trivial. Vanishing would propagate to the whole torus by continuity. The map of the three unit directions has degree one there by the homotopy, hence is onto. Prescribe the directions after multiplication by the signs of \(m_i\) at successive angles \(0,2\pi/3,4\pi/3\), using sign \(+1\) for a zero entry. All surviving terms have one strict sign. |
| Integer normal with \(\sum m_i\ne0\) | [Relative angle degree](Nonvanishing.md) on the plane torus gives the same choice of signed directions up to common rotation. |
| Integer normal with \(\sum m_i=0\), second generator has three distinct entries | [Distinct relative rates](Distinct.md) uses the two accessible signs of the third glass root and the finite possible products of the two complex screen coordinates at infinity. |
| Common rotation, slots 1 and 2 locked | [Free last slot](FreeLast.md) recovers the incident momentum up to finitely many choices from pole directions, then rules out a constant incoming ray. |
| Common rotation, slots 1 and 3 locked | [Free middle slot](FreeMiddle.md) uses the two preimages of a general point under a rational map and a pole with no opposite partner. |
| Common rotation, slots 2 and 3 locked | [Tilted input](FreeFirstTilt.md) uses a reflection in complex coordinates. [Axial input](LockedAxial.md) rules out constant squared radius and transfers the conclusion to displaced beams. |

The last four rows are exhaustive because a rational plane containing the common rotation direction admits a second integral generator. Equal entries in that generator mean exactly a fixed relative angle in those two slots. Three equal entries would contradict independence. This proves the equivalence.

**Consequence for rates.** If any positive-duration straight scan lies on a nonzero polynomial plane curve, the active speeds have rational rank at most one. The polynomial identity continues along the whole straight line. Its closure is a translated torus of dimension equal to that rational rank, by the character criterion for linear torus flows. Rank two or greater would give an open patch in a polynomial zero set. Conversely, commensurate speeds give a polynomial relation by algebraicity in one phase exponential, including restriction to a partial window. Thus the possible exceptional two-torus in the [earlier algebraic reduction](../geometric_inverse_2026_12_22/algebraic.md) is excluded mathematically for this model. This does not prove a uniform noise margin or identify a speed from pixels.

## 2. What the metric counts

Use the reduced phase set and Euclidean joint turns of [SharpRate.md](SharpRate.md). Let \(D\) be its intrinsic diameter, \(W\) the reciprocal shortest dual lattice length, \(P\) the reciprocal length of the actual nonzero winding, \(L\) the shortest straight covering length, and \(A\) a screen Lipschitz bound. Normalize the largest transverse spot separation \(\Delta_\perp\) by \(AD\sqrt{1-r^2}/r\), with \(r\) specified in the table. The entries are the least uniform leading coefficients as \(r\to1^-\).

| Regime | Three slots, intrinsic \(A\) | Three slots, global \(A\) |
|---|---:|---:|
| \(D<W,\ r=L/W\) | \(\sqrt3/2\) | \(\sqrt{3/8}\) |
| \(D/P=c>1/2\) fixed, \(r=L/P\) | \(\sqrt{1-1/(4c^2)}\) | \(\displaystyle\max_{j\in\mathbb Z,\ 1\le j<2c}\frac j{\sqrt{j^2+1}}\sqrt{1-\frac{j^2}{4c^2}}\) |
| Unrestricted \(D/P,\ r=L/P\) | \(1\) | \(1\) |

An intrinsic \(A\) controls distances along paths in \(U\). A global \(A\) controls the entire extended torus. See [the global proof](AmbientSlots.md) for the stronger hypothesis and its different constants. In the first line the respective numbers are about 0.8660 and 0.6124. Neither is a finite-error threshold for a noisy observation.

**Active coordinates alone.** First project out the inactive coordinates, put the resulting phase set in reduced form and recompute its lengths. Nonzero winding requires a nontrivial torus. By §1 this is a circle with no residual interval. A transverse pair in its one-dimensional cover consists of the same point twice, so \(\Delta_\perp=0\) exactly. This conclusion also holds whenever all three slots are active. It accounts for why a sharp example in the three-slot chart can have a genuine changing spot yet says nothing about independent transverse control by additional active prisms.

**Length.** [PhysicalLength.md](PhysicalLength.md) computes the maximum of \(L\) over the actual hardware for each fixed phase set and allowed active subset. The general analytic answer \(\max(D,W)\) can strictly overestimate that maximum. The coarser bound \(2D\) stays sharp, already on the one-wedge circle.

## 3. A sharp exact scanner

Take all three indices \(3/2\), gap 6 mm, axial centered launch, two flat plates, and a last wedge of tangent \(64/261\). It is below \(\tan 18^\circ\). Put the screen \(255/2\) mm beyond the nominal last exit. The ray stays on axis up to that exit. Glass lengths are all 3 mm and air lengths are \(6,6,255/2\) mm independently of rotation. At the last exit the incidence is \(3/2\) and
\[
 \sqrt{(3/2)^2-(1+(64/261)^2)((3/2)^2-1)}=251/261.
\]
The kick is \(261/514\). The transverse and axial momenta are \(32/257,255/257\), respectively. Hence in millimetres
\[
             F(X)=16\exp(2\pi i X_3).
\]
Here and below phases \(X_i\) are in turns. The screen is the exact vector Snell image with strict travel. A rotation of a passive plate has no effect on this function.

Choose \(h>0\), \(0<\beta<1\), \(\beta\le h\) and \(2\beta h<1\). Embed a cylinder by
\[
 X(u,v)=(u-\beta v,\ \sqrt{2(1-\beta^2)}\,v,\ u+\beta v),
 \qquad u\in\mathbb R,\quad 0\le v\le h.
\]
Its columns are orthogonal, both of length \(\sqrt2\). The change of \(X_3-X_1=2\beta v\) is strictly less than one turn across the interval. Thus the only identifications are equal \(v\) with \(u\) differing by an integer. The strip is reduced, with primitive longitudinal period \((1,0,1)\). In the original phase space this is a limit of ordinary motor scans with advances \(N(1,0,1)+X(0,h)\) for integers \(N\to\infty\). Travel stays strict. Duration may grow, as the [free-window problem](inverse_theorem.md) permits.

The screen lift is \(u+\beta v\). Its longitudinal winding is one, so
\[
 W=P=\sqrt2,\quad D=\sqrt2\sqrt{h^2+1/4},\quad
 L=\frac{\sqrt2}{\sqrt{1+\beta^2}},\quad
 A_{\rm intrinsic}=\frac{32\pi}{\sqrt2}\sqrt{1+\beta^2}.
\]
Indeed a full circle requires a gain of at least one turn in absolute value. Cauchy–Schwarz gives the lower length, and displacement \((1,\beta)/(1+\beta^2)\) attains it inside the strip. Differentiation gives the stated intrinsic Lipschitz constant, attained infinitesimally along the gradient. The ambient constant is \(32\pi\).

The transverse endpoints \(X(0,0),X(0,h)\) are \(32\sin(\pi\beta h)\) mm apart on the screen. This is the maximum because \(\beta h<1/2\). With \(r=L/P=L/W\) we have \(\sqrt{1-r^2}/r=\beta\), so their normalized separation is
\[
 \frac{h}{\sqrt{h^2+1/4}}\,
 \frac{\sin(\pi\beta h)}{\pi\beta h}\,
 \frac1{\sqrt{1+\beta^2}}.
\]
First send \(\beta\) to zero at fixed \(h=\sqrt{c^2-1/4}\). Next take \(c\uparrow1\) for the winding-dominated regime or \(c\to\infty\) for the unrestricted regime. The limits match the [universal upper estimates](SharpRate.md) exactly. In particular replacing the square root of the length deficit by any higher power fails already on this physical family with the three-slot metric.

## 4. What was checked

* [SnellSharp.lean](SnellSharp.lean) adds ten checked declarations. They cover the last-face arithmetic, the restricted spot formula, the scaled isometry, absence of extra identifications, screen distances, the Lipschitz inequality, the exact shortest length, cancellation of the scaling in the ratio, and arbitrarily close matching examples at every fixed \(c>1/2\). The last two uniform limits follow on paper by varying \(c\).
* [The replay](snell_verification.txt) rebuilds the 22 declarations of [SharpExamples.lean](SharpExamples.lean) and the ten new ones. It also checks the rational angular bounds, the existing interval determinants and five exact rotor positions in the original 192-bit outward tracer. Those positions test implementation consistency. They are not measurements on a bench.
* The [physical replay](physical_verification.txt) covers the launch, exact Snell trace, nonvanishing active columns, thin direction and the rank cases identified above. The complex continuation, fixed-phase maximum and global sensitivity classification still require complete formal proofs. The [rational bound checker](verify_nonvanishing.py) checks scalar inequalities. The [symbolic cross-check](verify_snell_identities.py) verifies 18 rational identities in SymPy.

From the repository root run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/verify_snell.py
~~~

Use the flag **--optics-only** for the fast arithmetic checks. The full replay uses the same local Lean 4.33.0 and Mathlib setup as the [previous verification](Review.md). The earlier archive has nine sources and does not include the new optical work.

To replay the separate symbolic identities with SymPy 1.14 run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/verify_snell_identities.py
~~~
