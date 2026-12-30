# Identification of three general wedges from consecutive exposures

**Proof note, December 29, 2026, written in units of the thickness on December 30.**

This note states and proves the identification theorem for three rotating prisms whose two faces are both tilted by arbitrary amounts in arbitrary directions. In the [paper of December 30, 2026](../../../manuscript/edition_2026_12_30/README.md) it is the part of Theorem 2 on three prisms, and Section 8 there discusses positions without exposure times. It is the main part of Theorem 1 of the manuscript in its edition of December 29, 2026. The manuscript states that theorem for the whole physical set. Proposition D of the note [unknown_times.md](../unknown_times_2026_12_30/unknown_times.md) extends the statement below to that set. The same note proves Theorem 2 of the manuscript, on positions without exposure times. Theorems 3 and 4 of the manuscript, which are machine checked, treat the subfamily in which every entrance face is square, that is, perpendicular to the axis.

The status of each statement is marked where it is used. A statement marked **(proved)** is proved in the text. A statement marked **(computed)** is a nonvanishing of an explicit quantity at one explicit setup, checked by a script that Section 9 names. Section 9 lists every computed item. All of them are certified by interval arithmetic. The proof has not been checked in Lean.

## 0. Statement

**Chain.** Prisms are numbered $j=1,2,3$ in beam order and turn about the $z$ axis. Prism $j$ has index $n_j>1$, a given axial thickness $h_j>0$, an entrance face with slope vector $\sigma^a_j\in\mathbb R^2$ and an exit face with slope vector $\sigma^b_j\in\mathbb R^2$, both in the frame of the prism. With rotor angle $\theta_j$ the faces are the planes

$$z=c^a_j+(R(\theta_j)\sigma^a_j)\cdot x,\qquad z=c^a_j+h_j+(R(\theta_j)\sigma^b_j)\cdot x,$$

where $c^a_1=0$ and $c^a_{j+1}=c^a_j+h_j+g$ for a common air gap $g>0$. The screen is the plane $z=z_s=c^a_3+h_3+d$, $d>0$. The incident ray passes through the transverse point $b$ on the plane $z=-L_0$ with slope $s_0$, where $L_0\ge0$ is given.

**Face law.** A plane $z=c+s\cdot x$ separates index $m_a$ from $m_b$. A ray reaches it with optical momentum $(q,Z)$, $q\cdot q+Z^2=m_a^2$. Put

$$P=Z-s\cdot q,\qquad D=1+s\cdot s,\qquad \Delta=m_b^2-m_a^2,\qquad E=\sqrt{P^2+D\Delta},\qquad \mu=\frac{E-P}{D}=\frac{\Delta}{P+E}.$$

The refracted momentum is $(q-\mu s,\ Z+\mu)$. The ray is *physical* at this face if $P>0$, $P^2+D\Delta>0$, $E>0$ and $Z+\mu>0$. Between consecutive planes the ray must travel a positive axial distance. A chain is physical at given angles if every face and every leg passes these strict tests.

**Units.** Multiplying every length of a chain by one factor multiplies every screen point by that factor and keeps every strict test. Rates enter only through the angle a rotor turns from one exposure to the next. So lengths are measured in units of the common thickness and time in exposures, and all conditions below are conditions on pure numbers. When the thicknesses differ, the first one is the unit.

**Record.** The rotors turn at constant signed rates of $N_j$ turns per exposure and the screen is read at the exposures $t=k$, $k=0,\dots,M-1$. The unknowns are

$$x=(N_1,N_2,N_3;\ \sigma^a_1,\sigma^b_1,\sigma^a_2,\sigma^b_2,\sigma^a_3,\sigma^b_3;\ n_1,n_2,n_3;\ g;\ d;\ s_0;\ b)\in\mathbb R^{24},$$

where the slope vectors are those at $t=0$. Let $\mathcal P\subset\mathbb R^{24}$ be the set of $x$ with $|N_j|<1/2$, $n_j>1$, $g,d>0$ that are physical at all $M$ exposures, and let $F:\mathcal P\to\mathbb R^{2M}$ send $x$ to the $M$ screen points. $\mathcal P$ is open and $F$ is real analytic.

**Theorem.** Let the three thicknesses be equal, $h_1=h_2=h_3=1$. Let $M=23$ and let $\mathcal U$ be the connected component of $\mathcal P$ that contains the reference setup $x_0$ of Section 9. There is a set $\mathcal E\subset\mathcal U$ of dimension at most 23 such that for every $x\in\mathcal U\setminus\mathcal E$ and every $y\in\mathcal P$,

$$F(y)=F(x)\ \Longrightarrow\ y=x .$$

So 23 consecutive exact positions determine the three rates, all six face tilts, the three indices, the gap, the screen distance and the incident ray, for every setup in $\mathcal U$ outside a set of dimension at most 23. Competing setups are unrestricted in $\mathcal P$: they may lie in another component and may be singular points of $F$. For wedges whose two tilts lie in one plane there are 21 unknowns and the same argument would need 20 positions. For that family the rank was checked in floating point only ([check_wedges.log](check_wedges.log)), so it is not part of the theorem.

**Remarks.** (i) Setups with square entrance faces, reversed prisms, isosceles prisms or prisms tilted in their mounts all belong to $\mathcal P$. (ii) The number 23 comes from the rank test of Section 2, which needs $2M\ge2\cdot24-3$. It is not claimed to be minimal. A longer record contains the first 23 positions, so the conclusion holds for every $M\ge23$ and every setup that is physical at all $M$ times. (iii) Dimension means dimension of a set definable in the o-minimal structure $\mathbb R_{\mathrm{an}}$, which for such sets equals Hausdorff dimension. A set of dimension at most 23 in $\mathbb R^{24}$ is nowhere dense and has measure zero. (iv) The reference setup is written for $L_0=2$. Moving the reference plane from $L_0$ to $L_0'$ replaces $b$ by $b+(L_0-L_0')s_0$ and changes nothing else, so the proof for $L_0=2$ gives the Theorem for every $L_0\ge0$. (v) For unequal thicknesses the Theorem holds for all triples $(h_1,h_2,h_3)$ outside a set of dimension at most two, and for a particular triple as soon as Lemma 2.2 and the conditions of Section 9 are checked at one setup with those thicknesses. See Remark 8.2.

## 1. Conventions

**Null coordinates.** For $u\in\mathbb C^2$ put $u_\pm=u_1\pm iu_2$. The bilinear product is $u\cdot v=\tfrac12(u_+v_-+u_-v_+)$. A real vector has $u_-=\overline{u_+}$. A face of rotor $j$ has slope $s=R(\theta_j)\sigma$, that is

$$s_+=\sigma_+\thinspace\zeta_j,\qquad s_-=\sigma_-\thinspace\zeta_j^{-1},\qquad \zeta_j=e^{i\theta_j},$$

and $s\cdot s=\sigma_+\sigma_-$ does not depend on the angle.

**Spot map.** For static data $\chi$ (slopes at angle zero, indices, lengths, incident ray) and angles $\theta\in\mathbb R^m$ at which the chain is physical, $f_\chi(\theta)\in\mathbb R^2$ is the screen point. All statements about chains are made for $m\ge1$ prisms with arbitrary gaps $g_1,\dots,g_{m-1}$. The theorem uses $m=3$ and $g_1=g_2$.

**Shape and phase.** Rotating both slope vectors of prism $j$ by $\varphi_j$ replaces $f_\chi(\theta)$ by $f_\chi(\theta+\varphi_j e_j)$. On the open dense set where $\sigma^a_j\ne0$ for all $j$ we use coordinates $x=(\hat\chi,\varphi,\omega)$: $\varphi_j$ is the azimuth of $\sigma^a_j$, $\omega_j=2\pi N_j$, and $\hat\chi\in\mathbb R^{18}$ collects $|\sigma^a_j|$, the two components of $\sigma^b_j$ in the frame of $\sigma^a_j$, and $n_j,g,d,s_0,b$. Then

$$F_k(x)=f_{\hat\chi}(\varphi+k\omega),\qquad k=0,\dots,M-1, \tag{1.1}$$

where $f_{\hat\chi}$ is the spot map of the chain whose entrance slopes point along the first axis at angle zero.

**Continuation.** The formulas of the face law are algebraic in $\zeta_j^{\pm1}$ and the square roots $E_1,\dots,E_{2m}$, one per face in beam order. They continue $f_\chi$ to a multivalued analytic function $\mathfrak F_\chi$ on $\mathbb C^m$. A *sheet* is a choice of sign for every root. The radicand of face $k$ of prism $j$ depends only on $\theta_1,\dots,\theta_j$ and on the roots of earlier faces.

## 2. From a record to an identity between spot maps

Let $J=DF(x)$, a $2M\times24$ matrix, and let $T$ multiply the $k$-th pair of rows by $k$.

**Lemma 2.1 (proved).** In the coordinates of (1.1), $\partial_{\omega_j}F=T\thinspace\partial_{\varphi_j}F$. Hence $\mathop{\mathrm{rank}}[J,\thinspace TJ]\le 2\cdot24-3=45$.

*Proof.* Differentiate (1.1): the $k$-th block of $\partial_{\omega_j}F$ is $k\thinspace\partial_{\theta_j}f_{\hat\chi}(\varphi+k\omega)$. Three of the 48 columns of $[J,TJ]$ therefore repeat columns of $J$. ∎

**Lemma 2.2 (computed, interval arithmetic).** At $x_0$, with $M=23$, $\mathop{\mathrm{rank}}J=24$ and $\mathop{\mathrm{rank}}[J,TJ]=45$. Both ranks are therefore attained outside a proper analytic subset of $\mathcal U$.

**Proposition 2.3 (proved).** Let $V\subset\mathcal P$ be open and connected and let $y:V\to\mathcal P$ be real analytic with $F\circ y=F$. Assume that $DF$ is injective at $x$ and at $y(x)$ and that $\mathop{\mathrm{rank}}[J,TJ]\thinspace (x)=45$, for every $x\in V$, and that $V$ and $y(V)$ lie in the domain of the coordinates $(\hat\chi,\varphi,\omega)$. Then $y$ is a local diffeomorphism and, after shrinking $V$,

$$y(\hat\chi,\varphi,\omega)=\bigl(G(\hat\chi),\ C(\hat\chi)\varphi+\delta(\hat\chi),\ C(\hat\chi)\omega+\varepsilon(\hat\chi)\bigr)$$

with $C(\hat\chi)\in GL_3(\mathbb R)$. Consequently, for each $\hat\chi$ and each $k$,

$$f_{\hat\chi}(\theta)=f_{G(\hat\chi)}\bigl(C\theta+\delta+k\varepsilon\bigr)\qquad\text{for }\theta\text{ in a nonempty open subset of }\mathbb R^3. \tag{2.1}$$

*Idea.* The image of $F$ near a regular point is a 24-dimensional surface in $\mathbb R^{2M}$. Among its tangent vectors, the ones that stay tangent after each coordinate pair is multiplied by its exposure number are exactly the three phase directions. This distinguishes the phase directions using the surface alone, so a second description of the same surface must map phases to phases and hence rates to rates.

*Proof.* Write $W(x)=\mathop{\mathrm{im}}DF(x)$. From $DF(y(x))\thinspace Dy(x)=DF(x)$ and injectivity at both points, $W(x)=W(y(x))$ and $Dy(x)$ is invertible. Put $S(x)=\lbrace w\in W(x):Tw\in W(x)\rbrace$. The map $W\to(W+TW)/W$, $w\mapsto Tw$, has rank $45-24=21$, so $\dim S(x)=3$. By Lemma 2.1 the three vectors $\partial_{\varphi_j}F(x)$ lie in $S(x)$, and they are independent, so they span it. The three vectors $\partial_{\varphi_j}F(y(x))$ lie in $\lbrace w\in W(y(x)):Tw\in W(y(x))\rbrace=S(x)$ and are independent, so they span it as well.

Now $\partial_{\varphi_i}F(x)=DF(y)\thinspace\partial_{\varphi_i}y$ lies in $S(x)=DF(y)\bigl(\mathop{\mathrm{span}}\lbrace e_{\varphi_j}\rbrace\bigr)$. Injectivity of $DF(y)$ gives $\partial_{\varphi_i}y\in\mathop{\mathrm{span}}\lbrace e_{\varphi_j}\rbrace$. So $G:=\hat\chi\circ y$ and $\omega\circ y$ do not depend on $\varphi$, and $C:=\partial(\varphi\circ y)/\partial\varphi$ is invertible. Applying $T$ to $\partial_{\varphi_i}F(x)=\sum_jC_{ji}\thinspace\partial_{\varphi_j}F(y)$ and using Lemma 2.1 on both sides gives $\partial_{\omega_i}F(x)=\sum_jC_{ji}\thinspace\partial_{\omega_j}F(y)$. Comparing with $\partial_{\omega_i}F(x)=DF(y)\thinspace\partial_{\omega_i}y$ gives $\partial_{\omega_i}y=\sum_jC_{ji}e_{\omega_j}$. So $G$ and $\varphi\circ y$ do not depend on $\omega$ and $\partial(\omega\circ y)/\partial\omega=C$. The matrix $C$ is a derivative of $\varphi\circ y$, which does not depend on $\omega$, and a derivative of $\omega\circ y$, which does not depend on $\varphi$. So $C=C(\hat\chi)$, and integration on a convex neighborhood gives the stated form. Substituting in (1.1) gives (2.1), where $\theta=\varphi+k\omega$ covers an open set as $(\varphi,\omega)$ varies. ∎

## 3. Reduction to rigidity

A *configuration* is a chain $\chi$ together with real angles $\theta^0$ at which it is physical. For $x\in\mathcal P$ let $\chi_x$ be the chain with the slope vectors of $x$, so that $F_k(x)=f_{\chi_x}(k\omega)$, and let $\mathop{\mathrm{conf}}\nolimits_k(x)=(\chi_x,k\omega)$ be its configuration at sample time $k$.

**Rigidity Theorem (Theorem 8.1).** There are sets of configurations $\mathcal G_3\subset\mathcal N_3$ with the following property. Let $(\chi,\theta^0)\in\mathcal G_3$, let $C\in GL_3(\mathbb R)$ and $\delta\in\mathbb R^3$ with $(\chi',C\theta^0+\delta)\in\mathcal N_3$, and suppose $f_\chi(\theta)=f_{\chi'}(C\theta+\delta)$ for all $\theta$ near $\theta^0$. Then $C=I$, and $\chi'$ is $\chi$ with the slope vectors of prism $j$ rotated by $-\delta_j$.

$\mathcal N_3$ is cut out by explicit inequalities (Section 5) and $\mathcal G_3$ by the computed conditions of Section 9. Let $\mathcal N^\ast$ be the set of $y\in\mathcal P$ with $\mathop{\mathrm{conf}}\nolimits_0(y),\mathop{\mathrm{conf}}\nolimits_1(y)\in\mathcal N_3$ and $\mathcal G^\ast$ the set of $x\in\mathcal U$ with $\mathop{\mathrm{conf}}\nolimits_0(x),\mathop{\mathrm{conf}}\nolimits_1(x)\in\mathcal G_3$. Section 8 shows that $\mathcal N^\ast$ is open and dense in $\mathcal P$ and $\mathcal G^\ast$ is open and dense in $\mathcal U$.

**Proof of the Theorem from rigidity.** The set $\mathcal P$ and the map $F$ are definable in $\mathbb R_{\mathrm{an}}$: the angles $2\pi N_jk$ stay in the bounded interval $(-\pi M,\pi M)$, and everything else is algebraic with square roots and strict inequalities. We use three standard facts about definable sets and maps [van den Dries and Miller 1996]: dimension is well behaved under definable maps with finite fibers, a definable map is analytic on an open dense subset of any open set on which it is defined, and definable choice.

*Step 1.* Let $\mathcal U_{\rm reg}\subset\mathcal U$ be the set where $\mathop{\mathrm{rank}}J=24$ and $\mathop{\mathrm{rank}}[J,TJ]=45$. By Lemma 2.2 its complement in $\mathcal U$ is a proper analytic subset of the connected set $\mathcal U$, so it has dimension at most 23. $F$ restricted to $\mathcal U_{\rm reg}$ is an immersion, so its fibers are discrete, hence finite.

*Step 2, singular competitors.* Let $\Sigma=\lbrace y\in\mathcal P:\mathop{\mathrm{rank}}DF(y)<24\rbrace$. The image of the set where a definable $C^1$ map has rank at most $r$ has dimension at most $r$, so $\dim F(\Sigma)\le23$. Since $F\vert_{\mathcal U_{\rm reg}}$ has finite fibers, $\mathcal E_2=\mathcal U_{\rm reg}\cap F^{-1}(F(\Sigma))$ has dimension at most 23.

*Step 3, regular competitors.* Let $\mathcal E_3$ be the set of $x\in\mathcal U_{\rm reg}$ for which some $y\in\mathcal P\setminus\Sigma$, $y\ne x$, has $F(y)=F(x)$. Suppose $\dim\mathcal E_3=24$. Then $\mathcal E_3$ contains an open set, and by definable choice and generic analyticity there are an open connected $V\subset\mathcal E_3$ and an analytic $y:V\to\mathcal P\setminus\Sigma$ with $F\circ y=F$ and $y(x)\ne x$. The first paragraph of the proof of Proposition 2.3 uses only the injectivity of $DF$ at $x$ and at $y(x)$ and shows that $Dy$ is invertible. So $y$ is a local diffeomorphism and $y(V)$ is open. Shrink $V$ so that $V$ and $y(V)$ lie in the domain of the coordinates $(\hat\chi,\varphi,\omega)$, and so that $x\in\mathcal G^\ast$ and $y(x)\in\mathcal N^\ast$ for all $x\in V$. This is possible because the domain of the coordinates is open dense, $\mathcal G^\ast$ is open dense in $\mathcal U$, $y(V)$ is open and $\mathcal N^\ast$ is open dense in $\mathcal P$. Proposition 2.3 now applies on $V$. Write $x=(\hat\chi,\varphi,\omega)$ and $y(x)=(\hat\chi',\varphi',\omega')$. Since $f_{\hat\chi}(\varphi+\vartheta)=f_{\chi_x}(\vartheta)$, identity (2.1) states, for $k=0$ and $k=1$,

$$f_{\chi_x}(k\omega+\vartheta)=f_{\chi_{y(x)}}(k\omega'+C\vartheta)\qquad\text{for }\vartheta\text{ near }0.$$

For $k=0$ the Rigidity Theorem at the configurations $\mathop{\mathrm{conf}}\nolimits_0(x)$ and $\mathop{\mathrm{conf}}\nolimits_0(y(x))$ gives $C=I$ and $\chi_{y(x)}=\chi_x$. So $y(x)$ and $x$ have the same slopes at $t=0$, indices, lengths and incident ray. For $k=1$ the identity is now $f_{\chi_x}(\theta)=f_{\chi_x}(\theta+\omega'-\omega)$ for $\theta$ near $\omega$, and the Rigidity Theorem at $\mathop{\mathrm{conf}}\nolimits_1(x)$ and $\mathop{\mathrm{conf}}\nolimits_1(y(x))$ shows that $\chi_x$ is unchanged when prism $j$ is rotated by $\omega_j-\omega_j'$. Its slope vectors are not zero, so $\omega'-\omega\in2\pi\mathbb Z^3$, that is $N_j'=N_j+\nu_j$ with integers $\nu_j$. Both rates lie in $(-1/2,1/2)$, so $\nu=0$ and $y(x)=x$. This contradicts $y(x)\ne x$. Hence $\dim\mathcal E_3\le23$.

*Step 4.* Put $\mathcal E=(\mathcal U\setminus\mathcal U_{\rm reg})\cup\mathcal E_2\cup\mathcal E_3$. If $x\in\mathcal U\setminus\mathcal E$ and $F(y)=F(x)$ with $y\in\mathcal P$, then $y\notin\Sigma$ by Step 2 and $y=x$ by Step 3. ∎

The rest of the note proves the Rigidity Theorem. Sections 4 to 6 study one prism whose angle is continued to imaginary infinity. Section 7 identifies the angle of the last prism in a second description. Section 8 completes the induction.

## 4. A prism at imaginary infinity

Continue the angle of one prism into the complex plane, $\theta=\alpha_0-iT$ with $T\to+\infty$, so that $\zeta=e^{i\theta}\to\infty$. Put $\epsilon=1/\zeta$. A face of that prism has $s_+=\sigma\zeta$ and $s_-=\bar\sigma/\zeta$, where $\sigma=\sigma_+$ and $\bar\sigma=\sigma_-$ (complex conjugates of each other for a real slope). Its $+$ component diverges and its $-$ component tends to zero, while $s\cdot s=\sigma\bar\sigma$ stays fixed.

A ray is described by its momentum $(q_+,q_-,Z)$ and by its *null point*: the point $X$ of the complexified ray where $x_-=0$. If the ray passes the transverse point $p$ at axial coordinate $c$ with slope $r=q/Z$, then

$$z_X=c-\frac{p_-}{r_-},\qquad X_+=p_+-\frac{p_-}{r_-}\thinspace r_+. \tag{4.1}$$

**Lemma 4.1 (one face, proved).** Let a ray with $q_-\ne0$, $Z\ne0$ meet the face $z=c+s\cdot x$ with $\sigma\ne0$ and index step $\Delta$. Put $\delta=c-z_X$. As $\zeta\to\infty$:

1. The intersection point has $x_-=-2\delta\epsilon/\sigma+O(\epsilon^2)$ and axial coordinate $z_X-2\delta\epsilon/(\sigma r_-)+O(\epsilon^2)$, for either root.
2. On the root with $E/P\to1$ the refracted momentum is
$$q_+'=q_++\frac{\Delta}{q_-}+\frac{2\Delta Z}{\sigma q_-^2}\thinspace\epsilon+O(\epsilon^2),\qquad q_-'=q_-+O(\epsilon^2),\qquad Z'=Z-\frac{\Delta}{\sigma q_-}\thinspace\epsilon+O(\epsilon^2),$$
and the refracted ray has null point $X_+'=X_++2\delta\Delta\epsilon/(\sigma q_-^2)+O(\epsilon^2)$ at axial coordinate $z_X+O(\epsilon^2)$.
3. On the root with $E/P\to-1$, with $D=1+\sigma\bar\sigma$,
$$q_+'=-\frac{\sigma^2q_-}{D}\thinspace\zeta^2\thinspace(1+O(\epsilon)),\qquad q_-'=\frac{q_-}{D}+O(\epsilon),\qquad Z'=\frac{\sigma q_-}{D}\thinspace\zeta\thinspace(1+O(\epsilon)).$$

*Proof.* The ray is $x=X+(z-z_X)r$. It meets the plane where $(z-z_X)(1-s\cdot r)=\delta+s\cdot X$. Here $s\cdot r=\tfrac12(\sigma\zeta r_-+\bar\sigma r_+\epsilon)$ and $s\cdot X=\tfrac12\bar\sigma X_+\epsilon$, so $z-z_X=-2\delta\epsilon/(\sigma r_-)+O(\epsilon^2)$, and $x_-=(z-z_X)r_-$. This is item 1. Next $P=Z-\tfrac12(\sigma\zeta q_-+\bar\sigma q_+\epsilon)=-\tfrac12\sigma q_-\zeta\thinspace\bigl(1-2Z\epsilon/(\sigma q_-)+O(\epsilon^2)\bigr)$, which tends to infinity. On the first root $\mu=\Delta/(P+E)=\Delta/(2P)\cdot(1+O(P^{-2}))=-\frac{\Delta}{\sigma q_-}\epsilon\bigl(1+\frac{2Z}{\sigma q_-}\epsilon\bigr)+O(\epsilon^3)$. Then $q_+'=q_+-\mu\sigma\zeta$, $q_-'=q_--\mu\bar\sigma\epsilon$ and $Z'=Z+\mu$ give the momentum in item 2. The refracted ray leaves the intersection point with $r_-'=q_-'/Z'$, so its null point lies at axial distance $-x_-/r_-'=2\delta\epsilon/(\sigma r_-)+O(\epsilon^2)$ beyond the intersection point, that is at $z_X+O(\epsilon^2)$, and $X_+'=X_+-\frac{2\delta\epsilon}{\sigma r_-}r_++\frac{2\delta\epsilon}{\sigma r_-}r_+'$ with $r_+'-r_+=\Delta/(q_-Z)+O(\epsilon)$. On the second root $\mu=(E-P)/D=-2P/D\cdot(1+O(P^{-2}))=\sigma q_-\zeta/D\cdot(1+O(\epsilon))$, which gives item 3. ∎

The leading term of item 2 does not contain the slope of the face: $q_+\mapsto q_++\Delta/q_-$ with $q_-$ and $Z$ unchanged. The argument rests on this property.

**Corollary 4.2 (limit of a prism at infinity, proved).** Let a prism have entrance slope $\alpha=\sigma^a_+\ne0$, exit slope $\beta=\sigma^b_+\ne0$, $\nu=n^2-1$, and let $\delta_a,\delta_b=\delta_a+h$ be the axial offsets of its two vertices from the null point of the incoming ray. On the sheet where both roots have $E/P\to1$, the outgoing ray has

$$q_+''=q_++\frac{2\nu Zk}{q_-^2}\thinspace\epsilon,\qquad q_-''=q_-,\qquad Z''=Z-\frac{\nu k}{q_-}\thinspace\epsilon,\qquad X_+''=X_++\frac{2\nu}{q_-^2}\Bigl(\frac{\delta_a}{\alpha}-\frac{\delta_b}{\beta}\Bigr)\epsilon,\qquad k=\frac1\alpha-\frac1\beta,$$

up to $O(\epsilon^2)$, with null point at axial coordinate $z_X+O(\epsilon^2)$. In particular the outgoing ray tends to the incoming ray, and the spot of any chain tends to the spot of the chain with that prism replaced by air. The same holds for $\zeta\to0$ with the $+$ and $-$ components exchanged, and for several prisms continued to infinity together.

*Proof.* Apply Lemma 4.1 at the entrance with $\Delta=\nu$ and at the exit with $\Delta=-\nu$. After the entrance $q_-$ is unchanged to this order, so the two leading shifts $\pm\nu/q_-$ cancel and the first-order terms add as stated. The remaining faces of the chain receive a ray that tends to the ray of the reduced chain, and on fixed sheets they act analytically on it. ∎

Numerical check: [check_infinity.log](check_infinity.log). For random general wedges the distance to the spot of the reduced chain falls by $e^{6}$ when $T$ grows by 6, for each of the three prisms, for $\zeta\to\infty$ and $\zeta\to0$, and for two prisms continued to infinity together.

## 5. The four sheets of the last prism

Let the last prism have entrance vertex at $c_a$, slopes $\alpha,\bar\alpha$ and $\beta,\bar\beta$ (the $+$ and $-$ components), $D_a=1+\alpha\bar\alpha$, $D_b=1+\beta\bar\beta$, and let the screen be at $z_s$. For the incoming ray write $\ell=z_s-z_X$, $\delta_a=c_a-z_X$, $\delta_b=\delta_a+h$. A sheet is a pair of signs: $(+,-)$ means $E/P\to1$ at the entrance and $E/P\to-1$ at the exit. Put

$$X_{ab}=2\alpha-\beta+\bar\beta\alpha^2,\qquad \tau=\frac{2\bigl(\alpha h+\delta_a(\alpha-\beta)\bigr)}{X_{ab}},\qquad \rho=\frac{-\alpha^2D_b+\beta X_{ab}}{\alpha D_b-X_{ab}},\qquad \rho_-=\frac{D_b+\bar\beta X_{ab}}{\alpha D_b-X_{ab}} .$$

**Condition (N).** $q_-\ne0$, $\alpha\ne0$, $\beta\ne0$, $\nu\ne0$, $\ell\ne0$, $X_{ab}\ne0$, $\alpha D_b\ne X_{ab}$, and the number $\kappa_3$ below is not zero.

**Lemma 5.1 (four sheets, proved; formulas confirmed numerically).** Assume (N). As $\zeta\to\infty$ the spot behaves as follows.

| Sheet | $y_+$ | $y_-$ |
|---|---|---|
| $(+,+)$ | $X_++\ell r_++O(\epsilon)$ | $\ell r_-+\dfrac{\ell\nu k}{Z^2}\thinspace\epsilon+O(\epsilon^2)$ |
| $(+,-)$ | $\kappa_1\zeta+O(1)$, $\ \kappa_1=-\beta\ell$ | $\lambda_1\epsilon+O(\epsilon^2)$, $\ \lambda_1=(\ell-2\delta_b)/\beta$ |
| $(-,+)$ | $\kappa_2\zeta+O(1)$, $\ \kappa_2=-\alpha\ell$ | $\lambda_2\epsilon+O(\epsilon^2)$, $\ \lambda_2=(\ell-2\delta_a)/\alpha$ |
| $(-,-)$ | $\kappa_3\zeta+O(1)$, $\ \kappa_3=-\alpha\tau+(\ell-\tau)\rho$ | $\lambda_3\epsilon+O(\epsilon^2)$, $\ \lambda_3=\dfrac{\tau-2\delta_a}{\alpha}+(\ell-\tau)\rho_-$ |

As $\zeta\to0$ the same holds with $y_+$ and $y_-$ exchanged, $\zeta$ replaced by $1/\zeta$, and every $+$ component replaced by the corresponding $-$ component.

*Proof.* $(+,+)$ is Corollary 4.2 followed by the flight $y=X''+(z_s-z_X)\thinspace q''/Z''$.

$(+,-)$. After the entrance the ray has momentum $(q_++\nu/q_-,q_-,Z)$ and null point $X$, up to $O(\epsilon)$. By item 1 of Lemma 4.1 it meets the exit face at a point with $x_-=-2\delta_b\epsilon/\beta$, $x_+=X_++O(\epsilon)$, at axial coordinate $z_X+O(\epsilon)$. By item 3 the slope after the exit is $r_+''=-\beta\zeta(1+O(\epsilon))$, $r_-''=\epsilon/\beta\cdot(1+O(\epsilon))$. The flight to the screen has axial length $\ell+O(\epsilon)$. So $y_+=-\beta\ell\zeta+O(1)$ and $y_-=(-2\delta_b+\ell)\epsilon/\beta+O(\epsilon^2)$.

$(-,+)$ and $(-,-)$. By items 1 and 3 the ray leaves the entrance face from a point with $x_-=-2\delta_a\epsilon/\alpha$, $x_+=X_++O(\epsilon)$, axial coordinate $z_X+O(\epsilon)$, with momentum $q_+'=-\alpha^2q_-\zeta^2/D_a$, $q_-'=q_-/D_a$, $Z'=\alpha q_-\zeta/D_a$ and slope $r_+'=-\alpha\zeta$, $r_-'=\epsilon/\alpha$, all up to relative $O(\epsilon)$. It meets the exit face after an axial advance $\tau'$ with $\tau'(1-s_b\cdot r')=c_b-z+s_b\cdot x$. Here $s_b\cdot r'\to\tfrac12(\beta/\alpha-\bar\beta\alpha)$, $s_b\cdot x\to-\beta\delta_a/\alpha$ and $c_b-z\to\delta_a+h$, so $\tau'\to\tau$. At the exit face the point has $x_-=(\tau-2\delta_a)\epsilon/\alpha$ and $x_+=-\tau\alpha\zeta+O(1)$, and $P_b=Z'-\tfrac12(\beta\zeta q_-'+\bar\beta\epsilon q_+')=q_-X_{ab}\zeta/(2D_a)$, which tends to infinity because $X_{ab}\ne0$.

On the root $E_b/P_b\to1$ the momentum change $\mu_b=-\nu/(2P_b)$ tends to zero and changes neither slope at leading order. The flight has axial length $\ell-\tau+O(\epsilon)$, so $y_+=-\tau\alpha\zeta-(\ell-\tau)\alpha\zeta+O(1)=-\alpha\ell\zeta+O(1)$ and $y_-=(\tau-2\delta_a)\epsilon/\alpha+(\ell-\tau)\epsilon/\alpha=(\ell-2\delta_a)\epsilon/\alpha$.

On the root $E_b/P_b\to-1$, $\mu_b=-2P_b/D_b=-q_-X_{ab}\zeta/(D_aD_b)$ and
$$q_+''=\frac{q_-\zeta^2}{D_a}\Bigl(-\alpha^2+\frac{\beta X_{ab}}{D_b}\Bigr),\qquad q_-''=\frac{q_-}{D_a}\Bigl(1+\frac{\bar\beta X_{ab}}{D_b}\Bigr),\qquad Z''=\frac{q_-\zeta}{D_a}\Bigl(\alpha-\frac{X_{ab}}{D_b}\Bigr),$$
so $r_+''=\rho\zeta$ and $r_-''=\rho_-\epsilon$. Adding the flight of axial length $\ell-\tau$ to the exit point gives the last row. ∎

Numerical check: [check_readout.log](check_readout.log). For two random setups all seven constants agree with direct continuation to relative error below $10^{-16}$ at $T=45$.

## 6. Recovery of the last prism from its four sheets

Let $\Pi_i=\kappa_i\lambda_i$. Unlike $\kappa_i$ and $\lambda_i$, the products do not change when the angle is measured from a different origin.

**Lemma 6.1 (recovery formulas, proved).** Assume (N) and a real incoming ray. Then

$$\Pi_1=-\ell(\ell-2\delta_b),\qquad \Pi_2=-\ell(\ell-2\delta_a),\qquad\text{so}\qquad \ell=\frac{\Pi_1-\Pi_2}{2h},$$

and then

$$\beta=-\frac{\kappa_1}{\ell},\qquad \alpha=-\frac{\kappa_2}{\ell},\qquad \delta_a=\frac12\Bigl(\ell+\frac{\Pi_2}{\ell}\Bigr),\qquad z_s-c_a=\frac12\Bigl(\ell-\frac{\Pi_2}{\ell}\Bigr),$$

$$r_+=\frac{a_{0,+}}{\bar\ell},\qquad p_+=\overline{\delta_a}\thinspace r_+,\qquad \nu=\frac{a_{1,-}\thinspace Z^2}{\ell\thinspace k},\qquad Z=(1+r_+r_-)^{-1/2},$$

where $a_0$ and $a_1$ are the first two coefficients of the bounded sheet, $y=a_0+a_1\epsilon+\dots$, and $p$ is the point where the incoming ray crosses the plane of the entrance vertex. So the four sheets determine both face slopes, the index, the distance $h+d=z_s-c_a$ from the entrance vertex to the screen, and the incoming ray.

*Proof.* The formulas for $\Pi_1,\Pi_2$ come from Lemma 5.1, and $\delta_b-\delta_a=h$. The next four follow. For a real ray, (4.1) gives $\delta_a=p_-/r_-$, hence $p_+=\overline{\delta_a}r_+$ and $X_+=(\overline{\delta_a}-\delta_a)r_+$. Since $z_s$ and $c_a$ are real, $\ell+\overline{\delta_a}-\delta_a=\bar\ell$, so $a_{0,+}=X_++\ell r_+=\bar\ell\thinspace r_+$. The index follows from $a_{1,-}=\ell\nu k/Z^2$. ∎

A competing description of the same four functions need not label the three unbounded sheets in the same way. For $i\ne j$ in $\lbrace1,2,3\rbrace$ put

$$\ell_{ij}=\frac{\Pi_i-\Pi_j}{2h},\qquad H_{ij}=\frac12\Bigl(\ell_{ij}-\frac{\Pi_j}{\ell_{ij}}\Bigr).$$

$H_{ij}$ is the value that the formulas of Lemma 6.1 return for the distance from the entrance vertex to the screen if sheet $i$ is taken for $(+,-)$ and sheet $j$ for $(-,+)$.

**Lemma 6.2 (labels).** (a) (proved) $H_{12}=h+d$ and $H_{21}=-d$. (b) (computed) For generic chains none of $H_{13},H_{31},H_{23},H_{32}$ is real.

*Proof of (a).* $H_{12}=z_s-c_a$ by Lemma 6.1. For the other, $\ell_{21}=-\ell$ and $\Pi_1/\ell=-(\ell-2\delta_b)$, so $H_{21}=\tfrac12(-\ell-\ell+2\delta_b)=\delta_b-\ell=c_a+h-z_s=-d$. ∎

**Condition (T) (computed).** For the last prism at the earlier angles of the configuration: (T1) the four zeros in $\zeta$ of the entrance radicand $E_a^2$ are simple; (T2) writing the exit radicand as $E_b^2=R+S\thinspace E_a$ with $R,S$ Laurent polynomials in $\zeta$, the product $N=R^2-S^2E_a^2$ of $E_b^2$ with its conjugate has eight simple zeros in $\zeta$; (T3) $\kappa_1,\kappa_2,\kappa_3$ are pairwise distinct.

Here $E_b^2=R+SE_a$ because the momentum in the glass is affine in $E_a$. Under (T2), $N$ is not a square, so $E_b$ does not lie in the field generated by $\zeta$ and $E_a$, and that field has degree two by (T1). So the two roots generate a field of degree four over the rational functions of $\zeta$, and analytic continuation in the last angle alone permutes the four sheets transitively. By Lemma 5.1 the four sheets are four different functions: one bounded and three with different growth constants.

**Lemma 6.3 (the group of the last angle, proved from (N), (T1), (T2)).** Analytic continuation along closed loops in the last angle permutes the four sheets by a group $G$ of order eight. It consists of all permutations of the four sheets that respect the division into the two pairs $\lbrace(+,+),(+,-)\rbrace$ and $\lbrace(-,+),(-,-)\rbrace$.

*Proof.* Let $K=\mathbb C(\zeta)$, $K_1=K(E_a)$ and $L=K_1(E_b)$, and let $E_b'$ be a root of $R-SE_a$, the exit radicand for the other sign of the entrance root. By (T1) and (T2), $[K_1:K]=2$ and $[L:K]=4$. The field $K_1(E_b')$ equals $L$ only if the product $(R+SE_a)(R-SE_a)=N$ is a square in $K_1$. If $N=(u+vE_a)^2$ with $u,v\in K$ then $uv=0$, so $N$ or $NE_a^2$ is a square in $K$. By (T2), $N$ has eight simple zeros. By (T1), $E_a^2$ has four zeros, so $NE_a^2$ has a simple zero at four or more of the zeros of $N$. Neither function is a square in $K$. Hence $E_b'\notin L$, the field $L(E_b')$ has degree eight over $K$ and is the normal closure of $L$, and its Galois group is the group of all eight permutations described in the statement. The Galois group is the group of permutations of the sheets along loops in the $\zeta$ plane that avoid $0$ and the zeros of $E_a^2$ and $N$. By (N) and Lemma 5.1 the four sheets are single valued near $\zeta=\infty$, and near $\zeta=0$ by the mirrored statement. So a small circle around $0$ permutes nothing, and the group is generated by loops that run from the base point to a zero of $E_a^2$ or $N$, once around it, and back the same way. Such a loop does not wind around $0$, so it is the image of a closed loop in the plane of the angle. ∎

**Proposition 6.4 (one prism, proved from the above).** Consider two last prisms, each with its incoming real ray and its screen. Assume (N), (T) and Lemma 6.2(b) for the first, and only (N) for the second. Suppose their spots agree as functions of the last angle up to $\theta'=c\theta+\psi$ with real $c\ne0$ and $\psi$, on an interval. Then $c=1$, and

$$\alpha'=e^{-i\psi}\alpha,\qquad \beta'=e^{-i\psi}\beta,\qquad n'=n,\qquad d'=d,\qquad p'=p,\qquad r'=r .$$

The second description therefore has the same prism, with its angle measured from an origin shifted by $\psi$, the same distance to the screen, and the same incoming ray relative to the prism.

*Proof.* The identity holds for all continuations. By (T) the physical germ of the first description continues to all four of its sheets, which are four different functions. The second description has at most four continuations in its last angle, one for each choice of signs, so its four sheets are these same four functions.

*The sense of rotation.* If $c<0$, then $\zeta\to\infty$ means $\zeta'\to0$. By Lemma 5.1 for the second description at $\zeta'\to0$, the component $y_+$ stays bounded on all four sheets. For the first description at $\zeta\to\infty$ it is unbounded on three. So $c>0$, and then $\zeta'=e^{i\psi}\zeta^{c}$ with growth $\zeta^{c}$ against $\zeta$ gives $c=1$.

*Matching.* Each description has exactly one sheet that stays bounded as $\zeta\to\infty$, so these coincide, and $a_0=a_0'$, $a_1=e^{-i\psi}a_1'$. The unbounded sheets correspond by a permutation $\pi$: sheet $i$ of the first is sheet $\pi(i)$ of the second, so $\kappa_i=e^{i\psi}\kappa_{\pi(i)}'$, $\lambda_i=e^{-i\psi}\lambda_{\pi(i)}'$ and $\Pi_i=\Pi_{\pi(i)}'$. By Lemma 6.1 applied to the second description, $h+d'=\tfrac12(\ell'-\Pi_2'/\ell')$ with $\ell'=(\Pi_1'-\Pi_2')/(2h)$. In terms of the first description this number is $H_{ij}$ with $i=\pi^{-1}(1)$, $j=\pi^{-1}(2)$. It must be real and positive. By Lemma 6.2 this forces $(i,j)=(1,2)$, so $\pi$ is the identity.

*Equality.* Now $\Pi_1'=\Pi_1$ and $\Pi_2'=\Pi_2$, so Lemma 6.1 gives $\ell'=\ell$, $\delta_a'=\delta_a$ and $d'=d$. Then $\beta'=-\kappa_1'/\ell'=e^{-i\psi}\beta$ and $\alpha'=e^{-i\psi}\alpha$, hence $k'=e^{i\psi}k$. Next $r_+'=a_{0,+}'/\bar\ell=r_+$ and $p_+'=\overline{\delta_a}r_+=p_+$. Finally $\nu'=a_{1,-}'Z^2/(\ell k')=\nu$, and $n'=n$ because both exceed one. ∎

## 7. Identification of the last angle

Proposition 6.4 compares two descriptions along the angle of the last prism. Its use requires that the angle of the last prism in one description correspond to the angle of the last prism in the other. This section derives that correspondence from the dependence of the square roots on the angles.

**Lemma 7.1 (branch locus of the continuation, proved for every chain).** Let $\mathcal Z_k\subset\mathbb C^m$ be the zero set of the radicand of face $k$, taken over all continuations of the earlier roots. It is a locally finite union of irreducible analytic hypersurfaces. If face $k$ belongs to prism $j$, every one of them is invariant under translation in $\theta_{j+1},\dots,\theta_m$. Every germ of $\mathfrak F_\chi$ continues meromorphically along any path that avoids $\bigcup_k\mathcal Z_k$. So a hypersurface around which $\mathfrak F_\chi$ has nontrivial monodromy is a component of some $\mathcal Z_k$. A small loop around a component of $\mathcal Z_k$ that is not a component of any $\mathcal Z_l$, $l< k$, returns every earlier root to itself.

*Proof.* The momentum after face $k$ is $(q-\mu s,Z+\mu)$ with $\mu=(E-P)/D$. It is a polynomial in the earlier momentum, the slope and the root $E$, so momenta are finite wherever the roots are, and a root is analytic wherever its radicand is not zero. The radicand of face $k$ involves the momentum before it and the slope of prism $j$, hence only $\theta_1,\dots,\theta_j$. Positions are rational in momenta and slopes, with denominators $Z$ and $P$, so they add poles and no branching. The last sentence holds because the earlier roots are analytic near a general point of such a component. ∎

For a hypersurface $H\subset\mathbb C^m$ let $\mathop{\mathrm{St}}(H)$ be the complex subspace of all $\tau$ with $H+t\tau=H$ for every $t\in\mathbb C$, and let $V_j=\mathop{\mathrm{span}}\nolimits_{\mathbb C}(e_{j+1},\dots,e_m)$. By Lemma 7.1 a component of $\mathcal Z_k$ for a face of prism $j$ has $\mathop{\mathrm{St}}\supseteq V_j$.

**Lemma 7.2 (criterion for the stabilizer $V_j$, proved).** Let $H$ be given near one of its points as $\zeta_j=\beta(\theta_1,\dots,\theta_{j-1})$. Then $\mathop{\mathrm{St}}(H)=V_j$ if and only if the functions $\partial_{\theta_1}\log\beta,\dots,\partial_{\theta_{j-1}}\log\beta$ and the constant $1$ are linearly independent. For $j=1$ this always holds.

*Proof.* $\tau=(\tau',\tau_j,\tau'')$ lies in $\mathop{\mathrm{St}}(H)$ exactly when $\beta(\theta'+t\tau')=e^{it\tau_j}\beta(\theta')$ for all $t$, that is $\tau'\cdot\nabla\log\beta=i\tau_j$ identically. A solution with $(\tau',\tau_j)\ne0$ is a linear relation among the listed functions, and conversely. ∎

For the entrance face of prism $j$ the zeros are explicit. With $(q_+,q_-,Z)$ the momentum of the ray entering prism $j$, a function of the earlier angles, $c=\sqrt{D_a\nu}$ and $\eta=\pm1$,

$$\alpha q_-\zeta_j^2-2(Z-i\eta c)\zeta_j+\bar\alpha q_+=0. \tag{7.1}$$

**Condition (S) (computed).** For a configuration $(\chi,\theta^0)$ with $m\ge2$ prisms: (S1) for every root $\beta$ of (7.1) for the last prism, the Hessian of $\log\beta$ in the earlier angles is nonsingular at $\theta^0$; (S2) if $m=3$, the same for the middle prism, as a function of $\theta_1$; (S3) the entrance radicand of prism $m-1$ has four simple zeros at the angles before it; (S4) at $\theta^0$ the spot on each of the eight sheets on which the entrance root of prism $m-1$ is reversed and the roots before it are physical differs from the spot on each of the four sheets on which all roots before the last prism are physical.

A nonsingular Hessian implies the independence required in Lemma 7.2: differentiating a relation $\sum_ic_i\thinspace\partial_i\log\beta+c_0=0$ gives $\mathop{\mathrm{Hess}}(\log\beta)\thinspace c=0$, so $c=0$ and then $c_0=0$. All four conditions are open, so they hold at configurations near $(\chi,\theta^0)$.

**Lemma 7.3 (proved from (T), (S)).** Let the configuration $(\chi,\theta^0)$ satisfy (T) and (S), let $\chi'$ be any chain with $m\ge2$ prisms, and suppose $f_\chi(\theta)=f_{\chi'}(C\theta+\delta)$ for $\theta$ near $\theta^0$, $C\in GL_m(\mathbb R)$. Then $Ce_m$ is a multiple of $e_m$.

*Idea.* The angle of the last prism affects two square roots, and the angle of the next-to-last prism affects two more. The surface on which the entrance root of the next-to-last prism vanishes is invariant under translation of the last angle and of no other. The second description must contain the same surface. There a surface that is invariant in exactly one direction belongs to the next-to-last prism, unless it belongs to the last one. The latter case would require five different functions in a family of at most four.

*Proof.* Write $A(\theta)=C\theta+\delta$, so $\mathfrak F_\chi=\mathfrak F_{\chi'}\circ A$. Let $g_0$ be the common germ at the base point $\theta^0$.

*Choice of the base point.* The loops below go around points where the complex line $\theta^0+\mathbb Ce_{m-1}$ or $\theta^0+\mathbb Ce_m$ meets a surface. When $\theta^0$ moves in a real neighborhood, such a point moves over a part of the surface that no proper analytic subset of the surface contains. All conditions are open and the identity of the two spots holds near $\theta^0$, so $\theta^0$ can be moved slightly until none of these points lies on a second component of the sets $\mathcal Z_l$ or $A^{-1}(\mathcal Z_l')$. A small loop around such a point then surrounds one surface only, in both descriptions.

*A surface from the next-to-last prism.* Move only $\theta_{m-1}$ from $\theta^0$ to a simple zero of the entrance radicand of prism $m-1$ (S3), go once around it and return. This loop $e$ maps $g_0$ to a germ on which that root is reversed and the earlier roots are physical. By (S4), $e\thinspace g_0\ne g_0$. So the component $H_e$ of $\mathcal Z_{2m-3}$ through that zero is a surface of nontrivial monodromy, and by (S2) and Lemma 7.2, $\mathop{\mathrm{St}}(H_e)=V_{m-1}=\mathbb Ce_m$.

*Its image.* $A(H_e)$ is a surface of nontrivial monodromy for $\mathfrak F_{\chi'}$. By Lemma 7.1 it is a component of $\mathcal Z_{k'}'$ for a face $k'$ of some prism $j'$ of $\chi'$, so $\mathbb C\thinspace Ce_m=\mathop{\mathrm{St}}(A(H_e))\supseteq V_{j'}'$. Hence $\dim V_{j'}'\le1$ and $j'\ge m-1$. If $A(H_e)$ is a component of $\mathcal Z_{k'}'$ for a face of prism $m-1$ of $\chi'$, then $\mathbb Ce_m=V_{m-1}'\subseteq\mathbb C\thinspace Ce_m$ and the lemma holds.

*Exclusion of the other case.* Suppose $A(H_e)$ is a component only of zero sets of faces of the last prism of $\chi'$. Let $H_a$ be the component of $\mathcal Z_{2m-1}$ through a simple zero of the entrance radicand of the last prism of $\chi$ on the line $\theta^0+\mathbb Ce_m$. By (S1), $\mathop{\mathrm{St}}(H_a)=0$. If its meridian acts nontrivially, $A(H_a)$ is a component of $\mathcal Z_{k''}'$ with $V_{j''}'\subseteq0$, so it also belongs to the last prism of $\chi'$ only. By Lemma 7.1, the meridians of $A(H_e)$ and $A(H_a)$, and all their conjugates by loops based at $A\theta^0$, return every root of $\chi'$ before its last prism to itself. The germs at $A\theta^0$ with given earlier roots are at most four. So the group $\Gamma$ generated by $e$ and by the conjugates of the meridian of $H_a$ moves $g_0$ to at most four germs.

On the other hand, let $G$ be the group of Lemma 6.3 for the last prism of $\chi$ at the earlier angles of $\theta^0$, and let $a\in G$ be the loop in the last angle that runs to a simple zero of the entrance radicand, once around it, and back. It reverses the entrance root, so it exchanges the two pairs of sheets. Number the sheets so that the pairs are $\lbrace1,2\rbrace$ and $\lbrace3,4\rbrace$. If $a$ has order four it permutes the four sheets cyclically. Otherwise $a=(13)(24)$ after renumbering inside the pairs, and with the element $b=(12)$ of $G$ the conjugate $bab^{-1}=(23)(14)$ and $a$ generate a group that moves sheet 1 to each of the others. In both cases the conjugates of $a$ by elements of $G$ generate a group that is transitive on the four sheets. These conjugates are conjugates of the meridian of $H_a$, so they lie in $\Gamma$. So $\Gamma g_0$ contains the four sheets of the last prism over the physical earlier roots, which are four different functions by Lemma 5.1 and (T). It also contains $e\thinspace g_0$, which is different from all four by (S4). These are five different germs, which contradicts the bound of four. ∎

## 8. Rigidity

For a chain $\chi$ with $m\ge2$ prisms let $\chi^-$ be the chain of its first $m-1$ prisms with the screen moved to the plane of the entrance vertex of prism $m$. The spot map of $\chi^-$ is the point where the line of the ray entering prism $m$ crosses that plane. The ray may meet the tilted entrance face of prism $m$ before it reaches that plane, so the last flight of $\chi^-$ can have negative length. Nothing below uses its sign. For $\chi^-$ the word physical refers to its faces and to the legs between them, which are faces and legs of $\chi$. For a configuration $(\chi,\theta^0)$ put $(\chi,\theta^0)^-=(\chi^-,(\theta^0_1,\dots,\theta^0_{m-1}))$.

**Definition.** $\mathcal N_m$ is the set of configurations with $m$ prisms such that (N) holds for the last prism at the earlier angles of the configuration and, if $m\ge2$, $(\chi,\theta^0)^-\in\mathcal N_{m-1}$. $\mathcal G_m$ is the set of configurations in $\mathcal N_m$ such that (T) and Lemma 6.2(b) hold for the last prism, (S) holds if $m\ge2$, and $(\chi,\theta^0)^-\in\mathcal G_{m-1}$ if $m\ge2$.

All these conditions are open, so each holds at nearby configurations.

**Lemma 8.0 (genericity).** $\mathcal N^\ast$ is open and dense in $\mathcal P$, and $\mathcal G^\ast$ is open and dense in $\mathcal U$.

*Proof.* All the conditions are open. Density is shown separately for the two sets, because a competing setup may lie in any component of $\mathcal P$ while the generating setup lies in $\mathcal U$.

*First density.* $\mathcal N^\ast$ is dense in $\mathcal P$. Fix a level and $k\in\lbrace0,1\rbrace$. The quantities in (N) are $q_-$, $\alpha$, $\beta$, $\nu$, $\ell$, $X_{ab}$, $\alpha D_b-X_{ab}$ and $\kappa_3$, where $q_-$, $\ell$ and $\delta_a$ belong to the ray that enters the last prism of that level at the angles of $\mathop{\mathrm{conf}}\nolimits_k$. Each is an analytic function on $\mathcal P$ where the earlier ones in the list are not zero. It is enough to show that none of them vanishes on a nonempty open subset $O$ of $\mathcal P$. The slopes and the index of a prism are coordinates, $\nu=n^2-1>0$, and $X_{ab}$ and $\alpha D_b-X_{ab}$ are nonzero polynomials in the slopes. With everything else fixed, the map from the incident ray $(b,s_0)$ to the ray that enters a given prism is a local diffeomorphism of the four-dimensional space of rays, because each refraction and each flight is invertible. So on $O$ the entering ray covers an open set of real rays. On an open set of real rays $q_-$ is not identically zero, because $q_-=0$ only for a ray parallel to the axis. Also $\mathop{\mathrm{Im}}\ell=\mathop{\mathrm{Im}}(p_-/r_-)=(p_1r_2-p_2r_1)/|r|^2$, which vanishes only for a ray that lies in a plane through the axis, so $\ell$ is not identically zero. Finally $\delta_a=p_-/r_-$ covers an open subset of $\mathbb C$, $\ell=\delta_a+\lambda_0$ with $\lambda_0>0$ the distance from the entrance vertex to the screen of that level, and

$$X_{ab}\thinspace\kappa_3=X_{ab}\thinspace\rho\thinspace(\delta_a+\lambda_0)-2(\alpha+\rho)\bigl(\alpha h+\delta_a(\alpha-\beta)\bigr)$$

is affine in $\delta_a$ with coefficient $X_{ab}\rho-2(\alpha+\rho)(\alpha-\beta)$. This coefficient is a rational function of the slopes and is not identically zero: for small slopes $X_{ab}\approx2\alpha-\beta$ and $\rho\approx\alpha-\beta$, so it is close to $-(\alpha-\beta)(2\alpha-\beta)$. So $\kappa_3$ is not identically zero on $O$.

*Second density.* $\mathcal G^\ast$ is dense in $\mathcal U$. Each condition in (T), (S) and Lemma 6.2(b), at a given level and at $\mathop{\mathrm{conf}}\nolimits_k(x)$, holds as soon as a certain function $\Phi_i$ is not zero at $x$, where $\Phi_i$ is analytic on all of $\mathcal U$:

- (T1), (S3): the discriminant of the quartic $\zeta^2E_a^2$ times its two end coefficients. The coefficients are polynomials in the momentum of the entering ray, the slope and $\nu$.
- (T2): the discriminant of the polynomial $\zeta^4N$ of degree eight times its two end coefficients.
- (T3), Lemma 6.2(b): the numerators of $\kappa_i-\kappa_j$ and of $\mathop{\mathrm{Im}}H_{ij}\thinspace|\ell_{ij}|^2$. The $\kappa_i$ and $\lambda_i$ are rational in the slopes, $\ell$ and $\delta_a$, with denominators that are quantities of (N).
- (S1), (S2): the product over the four zeros $\beta$ of the entrance radicand of $\det\mathop{\mathrm{Hess}}(\log\beta)$. By implicit differentiation each factor is a rational function of $\beta$ and of the coefficients of the quartic and their first and second derivatives in the earlier angles, with denominator a power of $\beta$ times a power of the derivative of the quartic at $\beta$. The product over the four zeros is symmetric in them, so it is a rational function of the coefficients and their derivatives whose denominator is a power of the discriminant and of the end coefficients. $\Phi_i$ is its numerator times the function of (T1).
- (S4): for an indeterminate $t$, the product over the $8\times4$ pairs of sheets of $(y_+-y_+')+t\thinspace(y_--y_-')$, multiplied by the denominators $Z$ and $P$ of all these sheets. It does not change when the sign of one of the roots that vary over the sheets is reversed, so each coefficient of this polynomial in $t$ is a polynomial in the parameters, in the physical roots and in the radicands. (S4) holds where the polynomial in $t$ is not zero, so $\Phi_i$ is any coefficient that is not zero at $x_0$.

Every $\Phi_i$ is the restriction of such an expression to the real set $\mathcal U$, so it is analytic on all of $\mathcal U$, with no excluded subset. At $x_0$ every condition holds for $k=0,1$ and at every level (Section 9), so every $\Phi_i(x_0)\ne0$. Since $\mathcal U$ is connected, the zero set of the product of the $\Phi_i$ and of the numerators of the quantities of (N) is a proper analytic subset of $\mathcal U$. Its complement is open and dense, and it is contained in $\mathcal G^\ast$. ∎

**Theorem 8.1 (rigidity).** Let $m\le3$, let $(\chi,\theta^0)\in\mathcal G_m$, let $\chi'$ be a chain with $m$ prisms, the same thicknesses and the same $L_0$, and let $C\in GL_m(\mathbb R)$, $\delta\in\mathbb R^m$ with $(\chi',C\theta^0+\delta)\in\mathcal N_m$. Suppose $f_\chi(\theta)=f_{\chi'}(C\theta+\delta)$ for $\theta$ near $\theta^0$. Then $C=I$, and $\chi'$ has the same indices, gaps, screen distance and incident ray as $\chi$, and its slope vectors are those of $\chi$ with prism $j$ rotated by $-\delta_j$.

*Proof.* Induction on $m$.

*Step 1.* If $m\ge2$, Lemma 7.3 gives $Ce_m=c\thinspace e_m$. So $\theta_m'=c\thinspace\theta_m+\psi(\theta_1,\dots,\theta_{m-1})$ with $\psi$ affine, and the other primed angles are an invertible affine function $A^-$ of $\theta_1,\dots,\theta_{m-1}$ alone. If $m=1$ this holds trivially with $\psi$ constant.

*Step 2.* Fix earlier angles near $\theta^0$. The last prisms of $\chi$ and $\chi'$, with the rays that enter them and their screens, satisfy the hypotheses of Proposition 6.4: the entering rays are real, (N), (T) and Lemma 6.2(b) hold for $\chi$, (N) holds for $\chi'$, and the spots agree as functions of the last angle with $\theta_m'=c\theta_m+\psi$. Hence $c=1$, $n_m'=n_m$, $d'=d$, the slopes of the last prism of $\chi'$ are $e^{-i\psi}$ times those of $\chi$, and the two entering rays coincide relative to the last prism. The slopes are constants and not zero, so $e^{i\psi}$ does not depend on the earlier angles. So $\psi$ is a constant $\delta_m$ and $C=\mathop{\mathrm{diag}}(C^-,1)$.

*Step 3.* If $m=1$ the entering ray is the incident ray and the proof is complete. If $m\ge2$, the entering rays coincide for all earlier angles near $\theta^0$, in particular their crossing points with the plane of the entrance vertex of the last prism. That is $f_{\chi^-}=f_{\chi'^-}\circ A^-$ near $(\theta^0_1,\dots,\theta^0_{m-1})$. Since $(\chi,\theta^0)^-\in\mathcal G_{m-1}$ and the corresponding configuration of $\chi'^-$ lies in $\mathcal N_{m-1}$, the induction hypothesis gives $C^-=I$ and equality of the first $m-1$ prisms up to rotation, of the gaps between them, of the incident ray, and of the screen distance of $\chi^-$, which is the gap in front of prism $m$. ∎

With Section 3 this proves the Theorem of Section 0.

**Remark 8.2 (unequal thicknesses).** Let $\tilde{\mathcal P}$ be the set of pairs $(x,h)$, $h=(h_1,h_2,h_3)\in(0,\infty)^3$, such that $x$ is a physical setup for the thicknesses $h$, and let $\tilde{\mathcal U}$ be its connected component through $(x_0,(1,1,1))$. The minors of Lemma 2.2 and the functions $\Phi_i$ are analytic on all of $\tilde{\mathcal U}$ and are not zero at $(x_0,(1,1,1))$, so the zero set $B$ of their product has dimension at most 26. Fix $h$. On a connected component $W$ of the slice $\lbrace x:(x,h)\in\tilde{\mathcal U}\rbrace$ on which the product is not identically zero, the proof of the Theorem applies with $\mathcal U$ replaced by $W$. If the product vanishes identically on some component, the slice of $B$ over $h$ has dimension 24. The set of such $h$ is definable and has dimension at most $26-24=2$. So for every thickness triple outside a set of dimension at most two the conclusion of the Theorem holds on every component of the slice. For equal thicknesses it holds on the component of the reference setup, which is the Theorem. Nothing is claimed for a particular unequal triple until the listed quantities are evaluated at one setup with those thicknesses.

## 9. Computed quantities

Reference setup $x_0$ ($h_j=1$, $L_0=2$, rates in turns per exposure):

| | prism 1 | prism 2 | prism 3 |
|---|---|---|---|
| rate $N_j$ | 0.065 | −0.095 | 0.035 |
| entrance slope $\sigma^a_j$ | (0.020, 0.035) | (−0.030, 0.015) | (0.025, −0.020) |
| exit slope $\sigma^b_j$ | (0.205, 0.080) | (0.110, −0.120) | (0.150, 0.095) |
| index $n_j$ | 1.475 | 1.525 | 1.500 |

$g=8/3$, $d=125/3$, $s_0=(0.0175,-0.0262)$, $b=(2/3,-1)$.

| Item | Used in | Kind of check | Result | Script and log |
|---|---|---|---|---|
| $x_0$ is physical at 23 sample times; rank $J=24$ and rank $[J,TJ]=45$ | Lemma 2.2 | interval arithmetic, 300 bits | certified: $\lVert I-RA\rVert_\infty\le4.3\times10^{-79}$ for a $45\times45$ submatrix; smallest normalized singular value $5.2\times10^{-9}$ | [certificates.py](../units_2026_12_30/certificates.py) rank, [log](../units_2026_12_30/certificate_rank.log) |
| Formulas of Lemma 5.1 and Corollary 4.2 | Sections 4 to 6 | proved in the text, compared with direct continuation | relative error below $5\times10^{-17}$ at $T=45$, two random setups | [check_readout.py](check_readout.py), [log](check_readout.log) |
| (N), all three levels, $k=0,1$ | $\mathcal N$ | interval arithmetic, 300 bits | every quantity at least 0.031 in absolute value | [certificates.py](../units_2026_12_30/certificates.py) generic, [log](../units_2026_12_30/certificate_generic.log) |
| (T1), (T2) | Prop. 6.4, Lemmas 6.3 and 7.3 | interval arithmetic, inclusion discs | discs of radius below $10^{-82}$ around the zeros, separated by at least $6.3\times10^{-4}$ for $E_a^2$ and $2.3\times10^{-3}$ for $N$; end coefficients at least $8.1\times10^{-11}$ | same |
| (T3) | Prop. 6.4 | interval arithmetic | $\lvert\kappa_i-\kappa_j\rvert\ge1.7$ | same |
| Lemma 6.2(b) | Prop. 6.4 | interval arithmetic | $\lvert\mathop{\mathrm{Im}}H_{ij}\rvert\ge1.6$ for the four incorrect labelings; the enclosures of $H_{12}$ and $H_{21}$ contain $h+d$ and $-d$ | same |
| (S1), (S2) | Lemma 7.3 | interval arithmetic, exact second derivatives | $\lvert\det\mathop{\mathrm{Hess}}\log\beta\rvert\ge0.041$ for every zero | same |
| (S3) | Lemma 7.3 | interval arithmetic | it is (T1) one level down | same |
| (S4) | Lemma 7.3 | interval arithmetic | smallest distance at least 0.0039 at level 2 and 5.6 at level 3 | same |

"Level $L$" means the chain of the first $L$ prisms of $x_0$ with its screen as in Section 8, and $k=0,1$ are the configurations of the first two exposures. Every number in the table is a certified lower bound, or a certified upper bound where "below" is stated.

**Method of certification.** The script [certificates.py](../units_2026_12_30/certificates.py) runs the interval code of [certify_rank.py](certify_rank.py) and [certify_generic.py](certify_generic.py) on the numbers above. The coordinates of $x_0$ are read as exact numbers and every operation is carried out on intervals with outward rounding at 300 bits. Complex numbers are boxes. A division is accepted only if the divisor box is certified to exclude zero, so the denominators that occur in Lemma 8.0 are certified nonzero along the way. A square root of a box is taken on a branch fixed by its midpoint. Both signs of every root that varies are then listed, so the choice of branch does not matter.

*Simple zeros.* Let $p$ have degree $n$ and leading coefficient $c$, and let $z_1,\dots,z_n$ be distinct points. Put $\gamma_i=p(z_i)/\bigl(c\prod_{j\ne i}(z_i-z_j)\bigr)$. Interpolation at the $z_i$ gives $p(z)=c\prod_j(z-z_j)\bigl(1+\sum_i\gamma_i/(z-z_i)\bigr)$. At a zero of $p$ the sum has absolute value one, so some term is at least $1/n$, that is $\lvert z-z_i\rvert\le n\lvert\gamma_i\rvert$ for some $i$. So the discs of radius $n\lvert\gamma_i\rvert$ around the $z_i$ contain all zeros, and by continuity in the values $p(z_i)$ a disc that meets no other disc contains exactly one [Smith 1970]. The script takes the $z_i$ from a floating-point root finder, bounds $\lvert p(z_i)\rvert$ from above and the other factors from below, and checks that the discs are pairwise disjoint.

*Hessians.* The momentum of the ray that enters the last prism is carried through the earlier faces as a Taylor series of order two in the earlier angles, with interval coefficients. This gives the coefficients of the quartic $\zeta^2E_a^2$ with their first and second derivatives. The derivatives of a zero $\beta$ follow from the implicit function formulas, evaluated on the disc of that zero.

The same quantities were first evaluated in floating point at 50 digits, with the Hessians taken from finite differences ([check_generic.py](check_generic.py), [log](check_generic.log)). The two scripts share the formulas and no code. The certified bounds agree with the floating-point values to the four digits printed. That evaluation used thickness 3 and reference distance 6, so its lengths are three times the ones here.

## 10. Scope and limitations

1. The proof has not been formalized. The theorems for square entrance faces are checked in Lean. The present one has a written proof whose computed steps are certified by interval arithmetic. The certificates are the output of two scripts and were not checked by a proof assistant.
2. The domain is the component $\mathcal U$ of the reference setup. Whether the physical set $\mathcal P$ is connected is not determined here. Competing setups are unrestricted in $\mathcal P$. Proposition D of [unknown_times.md](../unknown_times_2026_12_30/unknown_times.md) removes the restriction to $\mathcal U$ and does not require $\mathcal P$ to be connected.
3. The number 23 is what the rank test of Section 2 requires. No claim is made about fewer consecutive positions. Positions at chosen times are treated in [timed_positions.md](../timed_positions_2026_12_30/timed_positions.md).
4. The theorem is about exact data. At the reference setup with 200 exposures an RMS misfit $\epsilon$, in thicknesses, leaves the first index free by about $1600\thinspace\epsilon$ ([sensitivity24.log](../units_2026_12_30/sensitivity24.log)). Section 7 of the manuscript treats data with error.
5. A beam exactly on the rotation axis is in the exceptional set for every wedge shape: the rank is 23 ([check_wedges.log](check_wedges.log)).
6. Thicknesses are prescribed. The Theorem is for equal thicknesses, and Remark 8.2 states what the proof yields for unequal ones. The two gaps are equal, as in the manuscript. The rigidity theorem itself allows different gaps and different thicknesses.
7. The conditions of Section 9 are certified at one reference setup. The theorem gives no information on the size of the exceptional set near a given setup.
