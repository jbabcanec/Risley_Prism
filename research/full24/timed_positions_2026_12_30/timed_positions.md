# Identification of rotating wedge prisms from positions at chosen times

December 30, 2026. Written proof. The computed steps are certified by interval arithmetic. The proof has not been checked in Lean or by anyone outside the project. A separate AI review found no fatal error, repeated the computations with code of its own, and led to the corrections listed in the [README](README.md).

**Summary.** A beam passes two or three prisms that rotate at constant rates and marks a screen. Both faces of every prism are tilted by arbitrary amounts in arbitrary directions. The thicknesses are known and equal, and the gaps are equal. The setup has 18 unknowns for two prisms and 24 for three. The exposure times are known. If they can be chosen, 10 exact positions identify almost every setup of two prisms and 13 identify almost every setup of three. All times but the last are arbitrary different times. The last may be any time outside a countable set that depends on the others, so a time drawn at random serves with probability one. The rates are not restricted. With 9 and 12 positions this fails for every choice of the times. For consecutive exposures at which every rotor turns by less than half a turn from one to the next, 17 positions suffice for two prisms and 23 for three.

| | two prisms | three prisms |
|---|---:|---:|
| unknowns | 18 | 24 |
| positions that suffice at chosen times | 10 | 13 |
| positions that are too few for every choice of the times | 9 | 12 |
| positions that suffice at consecutive exposures, less than half a turn per exposure | 17 | 23 |

In the [paper of December 30, 2026](../../../manuscript/edition_2026_12_30/README.md) Theorem E(b) and Theorem E(c) are the two parts of Theorem 1, and Theorem F is the part of Theorem 2 on two prisms.

The last entry of the table is, for three prisms, the theorem of the note [general_wedge_proof.md](../audit_2026_12_29/general_wedge_proof.md), called the *general note* below. Its model, notation, conditions (N), (T), (S) and Theorem 8.1 are used as they stand. Two lemmas are taken from the note [unknown_times.md](../unknown_times_2026_12_30/unknown_times.md), called the *second note*.

## 0. Statements

Let $m\in\lbrace2,3\rbrace$ be the number of prisms and put $K=3m+3$. A *setup* is a point

$$x=(N_j;\ \sigma^a_j,\sigma^b_j;\ n_j;\ g;\ d;\ s_0;\ b)\in\mathbb R^{2K},\qquad 2K=6m+6,$$

as in the general note, with $g>0$, $d>0$, thickness 1 for every prism and a given reference distance $L_0\ge0$. The slopes $\sigma^a_j,\sigma^b_j$ are those at time zero. Here the rates $N_j$ are any real numbers, in turns per unit of time, and $\omega_j=2\pi N_j$. A setup is *read* at a time $t$ if it is physical there, that is, if the ray passes all strict tests of the general note at the rotor angles $\omega_jt$. Its position on the screen is then $P(x,t)\in\mathbb R^2$.

For a finite set $T$ of times let $\mathcal P_T\subset\mathbb R^{2K}$ be the set of setups with $n_j>1$, $g>0$, $d>0$ that are read at every time in $T$. It is open. A statement holds for *almost every* setup of $\mathcal P_T$ if it holds outside a set of measure zero.

**Theorem E.** Let $T=\lbrace t_1,\dots,t_K\rbrace$ consist of $K=3m+3$ different times.

(a) At almost every setup of $\mathcal P_T$ the derivative of the $K$ positions in the $2K$ unknowns is invertible.

(b) There is a countable set $Q\subset\mathbb R$ that depends only on $m$ and $T$ and has the following property. Let $t\notin Q$. For almost every setup $x$ read at the $K+1$ times $t_1,\dots,t_K,t$, no other setup with all indices at least one gives the same $K+1$ positions at these times.

(c) There is a nonempty open set of setups in $\mathcal P_T$ for each of which another setup in $\mathcal P_T$ gives the same $K$ positions at the times $T$. The indices of the first prisms of the two setups differ, and the rates of both setups can be required to lie below any given bound.

With fewer than $K$ positions there are fewer equations than unknowns. Almost every setup then lies on a manifold of dimension at least two of setups with the same positions (Section 5). So $3m+4$ is the least number of positions that can suffice for almost every setup.

**Theorem F (two prisms, consecutive exposures).** Let $m=2$ and let $\mathcal P$ be the set of setups with $\lvert N_j\rvert< 1/2$, $n_j>1$, $g>0$ and $d>0$ that are physical at the exposures $t=0,1,\dots,16$. There is a set $\mathcal E\subset\mathcal P$ of dimension at most 17 such that two setups $x\in\mathcal P\setminus\mathcal E$ and $y\in\mathcal P$ with the same 17 positions are equal.

**Remarks.** (i) *Whole extra turns.* Suppose that all differences between the times in $T\cup\lbrace t\rbrace$ are integer multiples of one interval $\Delta$. If every rate is raised by $1/\Delta$ and every slope at time zero is turned by the angle $-2\pi t_1/\Delta$, all rotor angles at these times change by whole turns and the positions stay the same. So every such $t$ lies in $Q$. The set $Q$ also contains $T$, since by the proof of (c) there are pairs of regular setups with the same positions at the times $T$. (ii) *Displaced exposure.* The exposures $0,1,\dots,K-1$ and a last one at the time $K+\delta$ suffice for all $\delta$ outside a countable set. This set contains every rational $\delta$: for $\delta=p/q$ in lowest terms the rates $N_j$ and $N_j+q$ give the same positions. If the rates of both setups are restricted to $\lvert N_j\rvert< B$ for a given $B$, the same proof gives a smaller countable set, and extra turns no longer put $p/q$ into it as soon as $q\ge2B$. (iii) The set of measure zero in (b) depends on the times. (iv) *Reference distance.* The computations below use $L_0=2$. By Remark (iv) of the general note, moving the reference plane from $L_0$ to $L_0'$ replaces $b$ by $b+(L_0-L_0')s_0$ and changes no ray, no test and no rate. This is a linear change of the unknowns with determinant one. So the statements hold for every $L_0\ge0$ with the same set $Q$.

## 1. Genericity at arbitrary times

Section 1 of the second note shows that a computed quantity that is different from zero at one physical setup is different from zero at almost every one, for exposures at the times $0,1,\dots,M-1$. The same is needed here for arbitrary times.

Let $T$ consist of $M$ different times $t_1,\dots,t_M$. Choose real numbers $\eta_1,\dots,\eta_r$ that are linearly independent over $\mathbb Q$ and integers $m_{il}$ with $t_i=\sum_lm_{il}\eta_l$. This is possible because the rational span of the times has a finite basis, which can be divided by a common denominator. Different times have different integer vectors $m_i=(m_{i1},\dots,m_{ir})$.

**Coordinates.** Let $\mathcal P_T^\circ$ be the open dense part of $\mathcal P_T$ where no entrance slope is zero. Use the coordinates of Section 1 of the second note, with $w_j=e^{i\varphi_j}$ for the phases, and replace each $v_j=e^{i\omega_j}$ by the $r$ numbers

$$V_{jl}=e^{i\omega_j\eta_l},\qquad l=1,\dots,r .$$

At the exposure $t_i$ the rotor angle enters through $w_j\prod_lV_{jl}^{m_{il}}$, which is abbreviated $w_jV_j^{m_i}$. Let $K_0$ be the field of rational functions over $\mathbb C$ of all these coordinates, where the $w_j$, the $V_{jl}$ and the remaining coordinates are independent variables.

**Lemma 1.1.** The $2mM$ square roots of the ray traces at the times $T$ generate a field of degree $2^{2mM}$ over $K_0$.

*Proof.* This is Lemma 1.1 of the second note with the monomials $V_j^{m_i}$ in place of the powers $v_j^k$. Its proof uses the powers in two ways. First, replacing $w_l$ by $w_lV_l^{m_i}$ for the earlier prisms maps the trace at the angles $\varphi$ to the trace at the exposure $t_i$. Second, the radicands of prism $j$ at two exposures $t_i$ and $t_{i'}$ have no common zero in $w_j$. Their zeros are $\beta V_j^{-m_i}$ and $\beta'V_j^{-m_{i'}}$, where $\beta,\beta'\ne0$ are algebraic over the field $L$ generated by the earlier prisms and all coordinates except $w_j$ and $V_j$. If two of them were equal, the monomial $V_j^{m_{i'}-m_i}$ would be algebraic over $L$. It is not, because its exponent vector is not zero and the $V_{jl}$ are independent variables over $L$. The rest of the proof is unchanged. The conditions (T1) and (T2) that it requires are certified at the reference configuration for the first, the second and the third prism. $\blacksquare$

**Lemma 1.2 (lifting).** Let $\Phi$ be an analytic germ at a point $(a^\ast,V(\omega^\ast))$ of $\mathbb C^p\times\mathbb C^{mr}$ that is algebraic over $\mathbb C(a,V)$, where $V(\omega)=(e^{i\omega_j\eta_l})_{jl}$ with real $\omega\in\mathbb R^m$. Let $S\subset\mathbb C^p$ be a real analytic submanifold through $a^\ast$ of real dimension $p$ whose tangent space at $a^\ast$ spans $\mathbb C^p$ over $\mathbb C$. If $\Phi(a,V(\omega))=0$ for all $a\in S$ near $a^\ast$ and all $\omega$ near $\omega^\ast$, then $\Phi=0$.

*Proof.* If $\Phi\ne0$, its minimal polynomial has a nonzero constant term. After clearing denominators $\Phi$ satisfies a polynomial equation over $\mathbb C[a,V]$ whose constant term $p(a,V)$ is not zero, and $p(a,V(\omega))=0$ on the set in question. Write $p=\sum_\nu p_\nu(a)V^\nu$ with $\nu\in\mathbb Z^{m\times r}$. On $V=V(\omega)$ the monomial $V^\nu$ is the exponential $e^{i\omega\cdot c_\nu}$, where $c_\nu\in\mathbb R^m$ has the entries $\sum_l\nu_{jl}\eta_l$. Different $\nu$ have different $c_\nu$ because the $\eta_l$ are independent over $\mathbb Q$, and exponentials with different frequency vectors are linearly independent on every open set. So every polynomial $p_\nu$ vanishes on $S$ near $a^\ast$, hence near $a^\ast$ in $\mathbb C^p$ by the assumption on $S$, hence identically. This contradicts $p\ne0$. $\blacksquare$

**Lemma 1.3 (genericity at arbitrary times).** Let $\Phi$ be a function on $\mathcal P_T^\circ$ given by one rational expression in the coordinates, their complex conjugates and the physical square roots, with a denominator that vanishes nowhere on $\mathcal P_T^\circ$. If $\Phi$ is different from zero at one point of $\mathcal P_T^\circ$, its zero set has measure zero.

*Proof.* As in Lemma 1.2 of the second note, complex conjugates may be removed, and by Lemma 1.1 the variety $Y$ of all values of the coordinates and of the successive nonzero square roots is smooth and has only one component. The physical roots map $\mathcal P_T^\circ$ into $Y$. Near a point of $\mathcal P_T^\circ$ the image consists of the points $(a,V(\omega))$, where $a$ collects all coordinates except the $V_{jl}$. It runs over an open part of a real submanifold as in Lemma 1.2, on which the conjugation fixes, inverts or exchanges coordinates. If $\Phi$ vanished on a nonempty open part of $\mathcal P_T^\circ$, it would vanish on such a set. The germ of $\Phi$ on $Y$ is algebraic over $\mathbb C(a,V)$, so it would be zero by Lemma 1.2. Then $\Phi$ would vanish on $Y$, hence at every point of $\mathcal P_T^\circ$, against the assumption. So $\Phi$, which is real analytic on the open set $\mathcal P_T^\circ$, vanishes on no nonempty open subset, and its zero set has measure zero. $\blacksquare$

The complement of $\mathcal P_T^\circ$ in $\mathcal P_T$ has measure zero, so a statement for almost every setup of $\mathcal P_T^\circ$ holds for almost every setup of $\mathcal P_T$.

## 2. The derivative at 3m + 3 times

**Lemma 2.1 (computed, interval arithmetic).** Let $x_0$ be the reference setup of Section 7 and let $P(x,t)=\sum_{k\ge0}c_k(x)\thinspace t^k$ near $t=0$. The derivative of $(c_0,\dots,c_{K-1})\in\mathbb R^{2K}$ in the $2K$ unknowns is invertible at $x_0$.

**Proof of Theorem E(a).** For $\kappa>0$ let $x_\kappa$ be $x_0$ with every rate multiplied by $\kappa$. Then $P(x_\kappa,t)=P(x_0,\kappa t)$. For small $\kappa$ the rotor angles of $x_\kappa$ at the times $T$ are close to zero, so $x_\kappa\in\mathcal P_T$. Let $J_x(t)$ be the $2\times2K$ matrix of the derivatives of $P(x,t)$ in the unknowns. The derivatives in the slopes, indices, lengths and the incident ray satisfy $J_{x_\kappa}(t)=J_{x_0}(\kappa t)$, and those in the rates satisfy the same identity up to the factor $1/\kappa$. So the $2K\times2K$ determinant of $x_\kappa$ at the times $t_i$ is $\kappa^{-m}$ times the determinant of $x_0$ at the times $\kappa t_i$.

Now let $\tau_1,\dots,\tau_K$ be different times near zero. Passing from the values of a function at the $\tau_i$ to its divided differences is a linear map of determinant $\prod_{i< i'}(\tau_{i'}-\tau_i)^{-1}$. Applied to the rows of both coordinates it gives

$$\det\bigl(J_{x_0}(\tau_i)\bigr)_i=\pm\prod_{i< i'}(\tau_{i'}-\tau_i)^2\ \det\bigl(J_{x_0}[\tau_1,\dots,\tau_k]\bigr)_{k=1,\dots,K},$$

where $J_{x_0}[\tau_1,\dots,\tau_k]$ is the divided difference of order $k-1$. As all $\tau_i\to0$ the last determinant tends to the determinant of the derivatives of $c_0,\dots,c_{K-1}$, which is not zero by Lemma 2.1. With $\tau_i=\kappa t_i$ and $\kappa$ small the left side is therefore not zero.

So the determinant of the $K$ positions is different from zero at one setup of $\mathcal P_T^\circ$, because the entrance slopes of $x_0$ are not zero. In the coordinates of Section 1 it is an expression of the kind in Lemma 1.3, up to the Jacobian determinant of the change of coordinates, which is nowhere zero on $\mathcal P_T^\circ$. The derivative of a square root is the derivative of its radicand divided by twice the root, the derivative in $\omega_j$ at the exposure $t_i$ is $t_i$ times the derivative in $\varphi_j$, and the denominators are positive on $\mathcal P_T$. They are $1+s\cdot s$ for the slope $s$ of a face, $1\pm a_+a_-$ for the incident ray, and the quantities of the strict tests: the axial momentum $Z$, the root $E$, and $Z-s\cdot q$ and $1-s\cdot q/Z$ for a ray of momentum $(q,Z)$ at a face of slope $s$. By Lemma 1.3 its zero set in $\mathcal P_T^\circ$ has measure zero, and so has its zero set in $\mathcal P_T$. $\blacksquare$

## 3. Setups that share a piece of path

For a setup $x$ let $\chi_x$ be its chain with the slopes at time zero and $f_{\chi_x}$ the spot map, so that $P(x,t)=f_{\chi_x}(\omega t)$. Let $\mathop{\mathrm{conf}}\nolimits_t(x)=(\chi_x,\omega t)$ be its configuration at time $t$, and let $\mathcal G_m\subset\mathcal N_m$ be the sets of configurations of $m$ prisms defined in Section 8 of the general note.

**Proposition 3.1.** Let $x$ and $y$ be setups that are physical at a time $t_\ast$, with $\mathop{\mathrm{conf}}\nolimits_{t_\ast}(x)\in\mathcal G_m$ and $\mathop{\mathrm{conf}}\nolimits_{t_\ast}(y)\in\mathcal N_m$. Let the rates of $x$ be linearly independent over $\mathbb Q$, and those of $y$ as well. If $P(x,t)=P(y,t)$ for all $t$ near $t_\ast$, then $x=y$.

*Proof.* Let $\omega$ and $\omega'$ be the angular rates of $x$ and $y$. Let $\eta_1,\dots,\eta_\rho$ be a basis over $\mathbb Q$ of the span of the $2m$ numbers $\omega_j,\omega_j'$, scaled so that $\omega=\mathsf A\eta$ and $\omega'=\mathsf A'\eta$ with integer $m\times\rho$ matrices. By the independence of the rates both matrices have rank $m$. The $\eta_i$ are rational combinations of the $2m$ numbers, so the two matrices stacked have rank $\rho$. The two sides of $f_{\chi_x}(\omega t)=f_{\chi_y}(\omega't)$ are algebraic functions of the exponentials $u_i=e^{i\eta_it}$. By Lemma 2.1 of the second note the identity therefore holds with independent angles,

$$f_{\chi_x}(\mathsf A\tau)=f_{\chi_y}(\mathsf A'\tau)\qquad\text{for }\tau\in\mathbb R^\rho\text{ near }t_\ast\eta. \tag{3.1}$$

Let $\mathsf A'v=0$. The right side does not change when $\tau$ moves in the direction $v$. As $\mathsf A$ has rank $m$, the points $\mathsf A\tau$ cover a neighborhood of $\omega t_\ast$, so $f_{\chi_x}(\theta)=f_{\chi_x}(\theta+\epsilon\thinspace\mathsf Av)$ for $\theta$ near $\omega t_\ast$ and small real $\epsilon$. The Rigidity Theorem (Theorem 8.1 of the general note) applies to $\chi_x$ and itself with $C=I$ and $\delta=\epsilon\mathsf Av$, because $\mathcal N_m$ is open. It states that the slopes of $\chi_x$ do not change when prism $j$ is turned by $-\delta_j$. They are not zero by (N), so $\epsilon\mathsf Av\in2\pi\mathbb Z^m$ for all small $\epsilon$, and $\mathsf Av=0$. So $\ker\mathsf A'\subset\ker\mathsf A$. Both kernels have dimension $\rho-m$, so they are equal, and since the stacked matrix is injective they are zero. Hence $\rho=m$.

Now $\mathsf A$ and $\mathsf A'$ are invertible and (3.1) reads $f_{\chi_x}(\theta)=f_{\chi_y}(C\theta)$ near $\omega t_\ast$ with $C=\mathsf A'\mathsf A^{-1}$ and $C\omega t_\ast=\omega't_\ast$. The Rigidity Theorem with $\delta=0$ gives $C=I$ and $\chi_y=\chi_x$. Then $\mathsf A'=\mathsf A$ and $\omega'=\omega$. $\blacksquare$

**Lemma 3.2.** Fix a time $t$. The setups that are physical at $t$ and for which the rates are linearly dependent over $\mathbb Q$ or $\mathop{\mathrm{conf}}\nolimits_t(x)\notin\mathcal G_m$ form a set of measure zero. The same holds with $\mathcal N_m$ in place of $\mathcal G_m$.

*Proof.* Rational dependence confines the rates to countably many hyperplanes. By Lemma 1.2 of the second note with $M=1$, the configurations outside $\mathcal G_m$ or outside $\mathcal N_m$ lie in a set of smaller dimension in the space $\mathcal P_1$ of physical configurations. That lemma holds for two prisms by the same proof. The functions of Lemma 8.0 of the general note that define these sets are different from zero at the reference configuration (Section 7). For fixed rates the map from $x$ to its configuration at time $t$, described by the slopes at that time, is a diffeomorphism in the remaining unknowns. So the preimage of a set of smaller dimension has measure zero. $\blacksquare$

## 4. Proof of Theorem E(b)

Let $F:\mathcal P_T\to\mathbb R^{2K}$ send a setup to its $K$ positions at the times $T$. It is real analytic. Let $\mathcal R\subset\mathcal P_T$ be the open set where $DF$ is invertible and $\mathcal C$ its complement in $\mathcal P_T$. By (a) $\mathcal C$ has measure zero.

**The manifold of pairs.** Let

$$\mathcal Z=\lbrace(x,y)\in\mathcal R\times\mathcal R:\ x\ne y,\ F(x)=F(y)\rbrace .$$

The map $(x,y)\mapsto F(x)-F(y)$ has a surjective derivative on $\mathcal R\times\mathcal R$. So $\mathcal Z$ is an analytic manifold of dimension $2K$ with a countable base, and since $DF(x)$ and $DF(y)$ are invertible, both projections $\pi_1(x,y)=x$ and $\pi_2(x,y)=y$ are local diffeomorphisms from $\mathcal Z$ to $\mathcal R$. In particular $\pi_1$ and $\pi_2$ map sets of measure zero to sets of measure zero, and the preimages of sets of measure zero under them have measure zero.

For a time $t$ let $\mathcal Z(t)\subset\mathcal Z$ be the open set of pairs in which both setups are physical at $t$, and put $h_t(x,y)=P(x,t)-P(y,t)$ on $\mathcal Z(t)$. It is real analytic. Let $Q$ be the set of all $t$ for which $h_t$ vanishes on some nonempty open subset of $\mathcal Z(t)$.

**Claim.** $Q$ is countable.

*Proof.* Suppose that $Q$ is uncountable. Let $O_1,O_2,\dots$ be a countable base of $\mathcal Z$ of nonempty open sets. For every $t\in Q$ there is an $l$ with $O_l\subset\mathcal Z(t)$ and $h_t=0$ on $O_l$. So there is one $l$ for which the set $T_l$ of all such $t$ is uncountable. An uncountable set of real numbers contains one of its accumulation points. Let $t_\ast\in T_l$ be an accumulation point of $T_l$.

By Lemma 3.2 at the time $t_\ast$ and the properties of $\pi_1$ and $\pi_2$, almost every pair $(x,y)\in O_l$ satisfies the assumptions of Proposition 3.1 on the configurations and the rates. Fix such a pair. Both setups are physical at $t_\ast$, hence for $t$ near $t_\ast$, and both paths are analytic there. They agree at all $t\in T_l$ near $t_\ast$, and these accumulate at $t_\ast$. So they agree for all $t$ near $t_\ast$, and Proposition 3.1 gives $x=y$. This contradicts $x\ne y$ on $\mathcal Z$. $\blacksquare$

The set $Q$ depends only on $m$ and $T$ (Remark (iv) for $L_0$).

**Conclusion.** Let $t\notin Q$ and let $x$ be a setup that is read at the $K+1$ times and does not lie in one of the following three sets, each of which has measure zero.

1. The set $\mathcal C$.
2. The $x\in\mathcal R$ with $F(x)\in F(\mathcal C)$ or $F(x)\in F(\mathcal W)$, where $\mathcal W$ is the set of setups with $g>0$ and $d>0$ that are physical at the times $T$ and have at least one index equal to one and the others at least one. $F(\mathcal C)$ has measure zero by Sard's theorem. $F$ extends analytically to a neighborhood of $\mathcal W$ in $\mathbb R^{2K}$, in which $\mathcal W$ has measure zero, and a continuously differentiable map between spaces of equal dimension maps sets of measure zero to sets of measure zero. So $F(\mathcal W)$ has measure zero. $F$ is a local diffeomorphism on $\mathcal R$, so the preimage in $\mathcal R$ of a set of measure zero has measure zero.
3. The set $\pi_1(\lbrace(x,y)\in\mathcal Z(t):h_t(x,y)=0\rbrace)$. As $t\notin Q$, the analytic function $h_t$ vanishes on no nonempty open subset of $\mathcal Z(t)$, so its zero set has measure zero, and so has the image under $\pi_1$.

Suppose that a setup $y\ne x$ with all indices at least one gives the same $K+1$ positions. It has a positive gap and a positive screen distance, as every setup here. By 1 and 2, $x\in\mathcal R$, $y\notin\mathcal W$ and $y\notin\mathcal C$, so $y\in\mathcal R$ and $(x,y)\in\mathcal Z(t)$ with $h_t(x,y)=0$. This is excluded by 3. $\blacksquare$

## 5. Proof of Theorem E(c) and the case of fewer positions

**Lemma 5.1 (computed, interval arithmetic).** There are two different setups $x_A$ and $x_B$ with $n_j>1$, $g>0$ and $d>0$, both physical at time zero and with different indices of the first prism, with $c_k(x_A)=c_k(x_B)$ for $k=0,\dots,K-1$, at both of which the derivative of $(c_0,\dots,c_{K-1})$ is invertible.

**Proof of Theorem E(c).** For $\kappa>0$ let $G_\kappa(x)\in\mathbb R^{2K}$ be the list of the divided differences of orders $0,\dots,K-1$ of the function $s\mapsto P(x,s)$ at the nodes $\kappa t_1,\dots,\kappa t_K$, and let $G_0(x)=(c_0(x),\dots,c_{K-1}(x))$. Divided differences are integrals of derivatives over a simplex, so $G_\kappa(x)$ and its derivative in $x$ are continuous in $(\kappa,x)$ for small $\kappa\ge0$ and $x$ near $x_A$ or $x_B$. By Lemma 5.1, $G_0(x_A)=G_0(x_B)$, and $DG_0$ is invertible at $x_B$. By the implicit function theorem for the equation $G_\kappa(y)=G_\kappa(x)$ near $(\kappa,x,y)=(0,x_A,x_B)$ there are disjoint neighborhoods $A$ of $x_A$ and $B$ of $x_B$ and a $\kappa_1>0$ such that for every $\kappa\in[0,\kappa_1]$ and every $x\in A$ the equation has a solution $y_\kappa(x)\in B$. The neighborhoods and $\kappa_1$ can be taken so small that all setups in $A$ and $B$ are physical at the times $\kappa t_i$. For $\kappa>0$ the nodes are different, so the divided differences determine the values at the nodes, and $P(y_\kappa(x),\kappa t_i)=P(x,\kappa t_i)$ for all $i$. Multiply all rates of $x$ and of $y_\kappa(x)$ by $\kappa$. The two resulting setups are different, are read at the times $T$ and have the same $K$ positions there. As $x$ runs through $A$, the first of them runs through a nonempty open set. For small neighborhoods the first indices differ as those of $x_A$ and $x_B$ do. Since $\kappa$ can be taken as small as desired, so can all rates. The second setup is therefore not one of the setups with whole extra turns of Remark (i). $\blacksquare$

**Fewer positions.** Let $M< K$ positions be given at any times. The map from the setups to $\mathbb R^{2M}$ is analytic, and on an open set whose complement has measure zero its rank is locally constant. Near a point of this set the setups with the same positions form a manifold of dimension at least $2K-2M\ge2$.

## 6. Two prisms, consecutive exposures

**Proof of Theorem F.** The proof of the general note applies with 18 unknowns, two phases and the rank $2\cdot18-2=34$ in place of 24, three and 45. Lemma 2.1 and Proposition 2.3 there hold for every number of prisms, and Theorem 8.1 covers two prisms. The ranks 18 and 34 are certified at the reference setup of two prisms for 17 consecutive exposures. The conditions (N), (T), (S) and Lemma 6.2(b) are certified for the chain of the first two prisms at the configurations of the first two exposures. Lemma 1.2 and Proposition D of the second note extend the statement to every component of the physical set, by the same proof for two prisms. $\blacksquare$

## 7. Computed quantities

**Reference setups.** For three prisms the setup $x_0$ of Section 9 of the general note. For two prisms its first two prisms with the same incident ray, the gap $8/3$ and the screen distance $8/3$. The screen then lies in the plane of the first vertex of the third prism, so this is the chain called level 2 in the general note. For Lemma 2.1 the angular rates are $1.3$, $-1.9$ and $0.7$ radians per unit of time, in the ratios of the rates of $x_0$. A common factor in the rates does not affect the rank.

| Item | Used in | Kind of check | Result | Log |
|---|---|---|---|---|
| Conditions (N), (T), (S) and Lemma 6.2(b) of the general note at the configurations of the first two exposures, for the chains of the first one, two and three prisms | $\mathcal G_m$, $\mathcal N_m$, Lemma 1.1 | interval arithmetic, 300 bits | every quantity certified nonzero | [certificate_generic.log](../units_2026_12_30/certificate_generic.log) |
| Lemma 2.1, two prisms, 9 coefficients | Theorem E(a) | interval arithmetic, 300 bits | $\Vert I-RA\Vert\le4.2\times10^{-83}$ for the $18\times18$ matrix | [certify_taylor2.log](certify_taylor2.log) |
| Lemma 2.1, three prisms, 12 coefficients | Theorem E(a) | the same | $\le5.7\times10^{-81}$ for the $24\times24$ matrix | [certify_taylor3.log](certify_taylor3.log) |
| Lemma 5.1, two prisms | Theorem E(c) | interval Newton step in a box of half width $10^{-40}$ | the box contains exactly one solution, both derivatives are invertible, first index 1.4669 and 1.4214 | [certify_pair2.log](certify_pair2.log) |
| Lemma 5.1, three prisms | Theorem E(c) | the same | first index 1.5057 and 1.4685 | [certify_pair3.log](certify_pair3.log) |
| Ranks 18 and 34 for 17 consecutive exposures, two prisms | Theorem F | interval arithmetic, 300 bits | $\le3.9\times10^{-79}$ | [certify_rank2.log](certify_rank2.log) |

Three further checks are not used in the proofs of Theorems E and F.

- The ranks 24 and 45 of the general note for 23 consecutive exposures of three prisms are confirmed by this code, which shares only the interval library with the code of that note ([certify_rank3.log](certify_rank3.log)).
- Two different setups of three prisms with the same positions at the twelve exposures $0,\dots,11$ at ordinary rates ([certify_example3.log](certify_example3.log)). The rates are close to $0.068$, $-0.087$ and $0.038$ turns per exposure. The first index is 1.4867 in one setup and 1.4761 in the other, the third 1.4877 and 1.5073. The positions at the exposure 12 differ by $1.4\times10^{-3}$ and at the exposure 17 by $2\times10^{-2}$.
- The same for two prisms and nine exposures ([certify_example2.log](certify_example2.log)), with first indices 1.4988 and 1.4365.

**Method.** [jets.py](jets.py) carries the spot as a power series in time whose coefficients carry their derivatives in all unknowns. With intervals as numbers every coefficient and every derivative is enclosed. [certify.py](certify.py) shows that a matrix is nonsingular by an approximate inverse $R$ with $\Vert I-RA\Vert< 1$. For the pairs it evaluates the derivative on the whole box and checks that the Newton step maps the box into its interior. [find_pair.py](find_pair.py) found the pairs: between a setup where the determinant is positive and one where it is negative the determinant vanishes, the map folds, and two setups on the two sides of the fold have the same image. The setups are in [setups.py](setups.py) and in the four JSON files.

## 8. Scope and limitations

1. The positions and times are exact. Section 7 of the manuscript treats positions with error.
2. The proof is not constructive. No explicit last time outside $Q$ is known, but a time drawn at random lies outside $Q$ with probability one.
3. For consecutive exposures with less than half a turn per exposure the least number of positions is not known. It is at most 17 for two prisms and 23 for three. It is at least 10 and 13: the examples of Section 7 are regular at both setups, so by the implicit function theorem every setup near the first one has a second setup with the same 9 or 12 positions, and with fewer positions the count at the end of Section 5 applies.
4. The thicknesses are known and equal, and with three prisms the two gaps are equal. For unequal thicknesses the argument of Remark 5.1 of the second note applies to Theorem E(a), Theorem E(b) and Theorem F: the square roots do not contain the thicknesses, and the functions that must not vanish are polynomials in them, so these statements hold for all triples of thicknesses outside a set of dimension at most two, and for all pairs outside a set of dimension at most one. Theorem E(c) requires two solutions and is not covered by that argument. By the implicit function theorem at the setup $x_B$, with the thicknesses as parameters, it holds for thicknesses close to equal ones.
5. Exceptional setups exist. For a beam along the axis of rotation the derivative of the positions has rank 16 of 18 for two prisms and 23 of 24 for three, and for a first rotor at rest 12 of 18 and 19 of 24, at equally and at unequally spaced times alike. For a second or third rotor at rest, for equal rates, for rates in the ratios $1:-2:3$ and for identical catalogue wedges the rank is full at the setups tried, so no other setup close by gives the same positions. Whether a distant setup does is not known. These ranks were computed with 60 digits and without intervals ([special_setups.py](special_setups.py), [special_rank2.log](special_rank2.log), [special_rank3.log](special_rank3.log)). The statements of Remarks (i) and (ii) on whole extra turns were checked in the same way ([special_alias.log](special_alias.log)).
