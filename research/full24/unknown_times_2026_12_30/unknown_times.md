# Identification of three general wedges without exposure times

December 30, 2026. Written proof. It has not been checked in Lean or by anyone outside the project. Two separate AI reviews found no gap in the proof, and their corrections are included. The first replayed the computations. The second computed the ranks in floating point with code of its own.

**Summary.** Consider three prisms of equal known thickness with equal gaps, each with two arbitrarily tilted faces. For almost every setup and almost every choice of the exposure times, 23 exact spots at unknown times and in unknown order determine the prisms, the incident ray, the distances, the ratios of the three rates, the relative times and the order of the spots. The origin, the unit and the direction of time cannot be determined without recorded times. With 21 spots or fewer, infinitely many other setups produce the same spots, again for almost every setup and choice of times. Equally spaced times are a special case that these statements do not cover (Section 8, item 4).

Theorem A is Theorem 2 of the manuscript. Corollary B and Proposition C are the statements about arcs and about 21 positions that follow it there. Proposition D completes the proof of Theorem 1 of the manuscript. These numbers are those of the edition of December 29, 2026. In the [paper of December 30, 2026](../../../manuscript/edition_2026_12_30/README.md) the results on unknown times are described in Section 8, and Proposition D belongs to Theorem 2.

This note extends an argument of December 13 ([untimed_exact.md](../../../archive/full18/research/full18/clock_invariance_2026_12_13/untimed_exact.md), [arcs.md](../../../archive/full18/research/full18/clock_invariance_2026_12_13/arcs.md)), which covers prisms with square entrance faces and requires 17 spots. The additional ingredient for general wedges is the Rigidity Theorem of the note [general_wedge_proof.md](../audit_2026_12_29/general_wedge_proof.md), called the *general note* below. Its model, notation and Theorem 8.1 are used as they stand.

## 0. Statements

A *setup* is a point $x=(N_1,N_2,N_3;\sigma^a_j,\sigma^b_j;n_j;g;d;s_0;b)\in\mathbb R^{24}$ as in the general note, Section 0, with $g>0$, $d>0$, equal thicknesses 1 and a given $L_0\ge0$. The computations use $L_0=2$, and Remark (iv) of the general note carries the results to every other value. Here the rates $N_j$ are any real numbers, in turns per unit of time. A setup is *read* at real times $t_1,\dots,t_m$ if it is physical at each of them. The record is the list of the $m$ screen points.

**Affine change of time.** For real $A$ and $B\ne0$ replace every time $t$ by $A+Bt$, every rate $N_j$ by $N_j/B$, and the slopes at time zero by those that give every face the same orientation as before at corresponding times. The rays and the screen points are unchanged. A record without times can therefore determine a setup at most up to an affine change of time.

A set is called *small* if it is a countable union of sets that are definable in $\mathbb R_{\rm an}$ and have smaller dimension than the space they lie in. A small set has measure zero and is meager.

**Theorem A (unknown times and unknown order).** Let $m\ge23$. There is a small set $\mathcal E$ in the space of all setups with $m$ reading times such that the following holds for every $(x;t)\notin\mathcal E$. If a setup $y$ with $n_j'\ge1$, read at some times $t_1',\dots,t_m'$, gives the same $m$ points in any order, then a single affine change of time maps $x$ to $y$ and maps the time of each point in $x$ to its time in $y$.

**Corollary B (identification from an arc).** The following holds for every setup $x$ outside a small set. If the path of another setup $y$ contains an arc of the path of $x$, as a set of points and however short, then $x$ and $y$ differ by an affine change of time.

**Proposition C (insufficiency of 21 spots).** Let $m\le21$. For all $(x;t)$ outside a small set there is a continuum of setups that give the same $m$ points at suitable times, no two of them related by an affine change of time.

Without times, the least number of spots that suffices for almost every setup and almost every choice of times is therefore 22 or 23.

**Proposition D (extension of the theorem of the general note to the whole physical set).** That theorem (23 consecutive exposures, $|N_j|<1/2$) is stated for the connected component $\mathcal U$ of the reference setup. The restriction is not needed: there is a set $\mathcal E_1\subset\mathcal P$ of dimension at most 23 such that $F(y)=F(x)$ implies $y=x$ for all $x\in\mathcal P\setminus\mathcal E_1$ and $y\in\mathcal P$. A family of lower dimension, such as prisms with square entrance faces, can still lie in $\mathcal E_1$.

## 1. Extension from the reference setup

Let $M\ge1$ and let $\mathcal P_M$ be the set of setups with $|N_j|<1/2$ that are physical at the exposures $k=0,\dots,M-1$, with angles $\theta_j=\varphi_j+k\omega_j$, $\omega_j=2\pi N_j$. For $M=1$ the rates have no effect and are omitted. Only the slopes at that one time enter, so $\mathcal P_1$ is the set of physical configurations, of dimension 21. Where the entrance slopes are not zero, $(\hat\chi,\theta)$ with the 18 shape numbers $\hat\chi$ of the general note and three angles modulo $2\pi$ are coordinates on it. For $M\ge2$ the dimension is 24.

**Coordinates.** Let $\mathcal P_M^\circ$ be the open dense part of $\mathcal P_M$ where no entrance slope is zero. There the frame of each prism can be rotated so that its entrance slope is $(r_j,0)$ with $r_j=|\sigma^a_j|>0$ at angle zero. Use $w_j=e^{i\varphi_j}$, $v_j=e^{i\omega_j}$ (absent if $M=1$), $r_j$, the exit slopes in the null form $\sigma_\pm$, $n_j$, $g$, $d$, $b_\pm$, and for the incident momentum the numbers $a_\pm$ with $q_\pm=2a_\pm/(1+a_+a_-)$ and $Z=(1-a_+a_-)/(1+a_+a_-)$, where $a_-=\overline{a_+}$ for a real ray. These are 24 numbers, or 21 if $M=1$. Let $K_0$ be the field of rational functions of these coordinates over $\mathbb C$. The trace through the six faces at exposure $k$ uses field operations and six successive square roots, two for each prism.

**Lemma 1.1 (independent roots).** The $6M$ square roots generate a field of degree $2^{6M}$ over $K_0$.

*Proof.* The proof is by induction over the prisms in beam order. Suppose the claim holds for the prisms before prism $j$. Let $L$ be the field generated by the roots of the earlier prisms over the rational functions of all coordinates except $w=w_j$ and $v=v_j$. The earlier roots do not involve $w$ or $v$, so $w$ and $v$ are algebraically independent over $L$ and over its algebraic closure $\bar L$. Let $K$ be the algebraic closure of $\bar L(v)$. It is enough to show that the $2M$ roots of prism $j$ have degree $2^{2M}$ over $K(w)$.

*Entrance roots.* At exposure $k$ the entrance radicand is $a_k(wv^k)$, where $a_k(\zeta)$ is a Laurent polynomial with coefficients in $L$. By condition (T1) of the general note $a_0$ has four simple zeros, none of them $0$ or $\infty$: this holds at the reference setup, and by the induction hypothesis a nonzero value at one point makes the discriminant and the end coefficients nonzero elements of the field $L$. Replacing $w_l$ by $w_lv_l^k$ for $l< j$ maps exposure $0$ to exposure $k$, so every $a_k$ has this property. The zeros of $a_k(wv^k)$ in $w$ are $\beta v^{-k}$ with $\beta\in\bar L$. For $k\ne k'$ there is no common zero, because $v^{k-k'}\notin\bar L$. So every product of different entrance radicands has a simple zero and is not a square in $K(w)$. The $M$ entrance roots $E_k$ therefore generate an extension $K'$ of $K(w)$ of degree $2^M$.

*Exit roots.* At exposure $k$ the exit radicand is $B_k=R_k+S_kE_k$ with $R_k,S_k\in\bar L[(wv^k)^{\pm1}]$. By (T2) and the same two remarks, $N_k=R_k^2-S_k^2E_k^2$ has eight simple zeros in $w$, of the form $\gamma v^{-k}$ with $\gamma\in\bar L$. Let $w_\ast$ be one of them. For $k'\ne k$ neither $N_{k'}$ nor the radicand $E_{k'}^2$ vanishes at $w_\ast$. If $E_k^2\ne0$ at $w_\ast$, then $K'$ is unramified over $w_\ast$ and $B_k\cdot(R_k-S_kE_k)=N_k$ has valuation one at each place above $w_\ast$. Both factors are regular there, and $E_k\mapsto-E_k$ exchanges them, so $B_k$ has valuation one at some place above $w_\ast$. If $E_k^2=0$ at $w_\ast$, then $E_k$ is a local parameter at a place above $w_\ast$. Since $N_k$ has a simple zero, $R_k(w_\ast)=0$ and $S_k(w_\ast)\ne0$, so $B_k$ has valuation one there. In both cases $B_{k'}$ is regular and not zero at that place for $k'\ne k$, because $N_{k'}(w_\ast)\ne0$. So no product of different $B_k$ is a square in $K'$, and the $M$ exit roots generate an extension of degree $2^M$. $\blacksquare$

**Lemma 1.2 (genericity in every component).** Let $\Phi$ be a function on $\mathcal P_M$ given by one rational expression in the coordinates, their complex conjugates and the physical roots, with a denominator that vanishes nowhere on $\mathcal P_M$. If $\Phi$ is different from zero at one point of $\mathcal P_M$, its zero set has smaller dimension than $\mathcal P_M$.

*Proof.* By continuity $\Phi$ is also different from zero at a point of $\mathcal P_M^\circ$. On $\mathcal P_M^\circ$ conjugation only fixes, inverts or exchanges coordinates ($r_j$, $n_j$, $g$, $d$ are real, $\bar w_j=1/w_j$, $\bar v_j=1/v_j$, $\overline{\sigma_+}=\sigma_-$, $\overline{b_+}=b_-$, $\overline{a_+}=a_-$), and the physical roots are real, so conjugates may be removed. Let $Y$ be the variety of all $(x,E)$, where $x$ is a complex value of the coordinates and $E$ a choice of the $6M$ successive roots, none of them zero and no denominator zero. The projection of $Y$ to the coordinates is a local isomorphism, so $Y$ is smooth and each of its components covers an open dense part of the coordinate space. The functions on the generic fiber form the ring $K_0[E_1,\dots,E_{6M}]$ with the $6M$ quadratic relations. By Lemma 1.1 this ring is a field, so $Y$ has only one component. The physical roots embed $\mathcal P_M^\circ$ in $Y$, near each point like $\mathbb R^D$ in $\mathbb C^D$, $D=\dim\mathcal P_M$. If $\Phi$ vanished on an open part of $\mathcal P_M$ it would vanish on an open part of $Y$, hence on $Y$, hence at every point of $\mathcal P_M^\circ$. So its zero set has no interior. It is definable because the rates are bounded, so its dimension is less than $D$. $\blacksquare$

**Proof of Proposition D.** The general note uses that $\mathcal U$ is connected in two places: in Step 1 of Section 3, for the minors of $J$ and $[J,TJ]$, and in the second half of Lemma 8.0, for the functions $\Phi_i$. In both places a function that is not zero at $x_0$ has to be not identically zero on any open set. All these functions are of the kind in Lemma 1.2 with $M=23$: derivatives of a root $E$ are derivatives of its radicand divided by $2E$, and the note shows that the $\Phi_i$ have no poles on physical setups. Both steps therefore hold on all of $\mathcal P$, and the rest of the proof is unchanged. $\blacksquare$

**The conditions used below.** Let $\mathfrak n(\chi,\theta)$ be the product of the numerators of the quantities in condition (N) at the three levels, so that $\mathcal N_3$ is the part of $\mathcal P_1$ where $\mathfrak n\ne0$. Let $\mathcal G^+$ be the set of configurations in $\mathcal G_3$ at which the $2\times3$ matrix $\partial_\theta f_\chi$ has rank two. Both sets are open. The reference configuration of time $0$ lies in both (Section 7). By Lemma 1.2 with $M=1$ the complements of $\mathcal N_3$ and of $\mathcal G^+$ in $\mathcal P_1$ are contained in sets of dimension at most 20.

## 2. Elimination of time

For $\hat\chi\in\mathbb R^{18}$ (shape data, every entrance slope along the positive first axis) and angles $\theta$ let $f_{\hat\chi}(\theta)$ be the spot. For a setup with $N_1\ne0$ and nonzero entrance slopes the rotor angles move along a line. We use the angle $s$ of the first prism as the parameter:
$$\theta_c(s)=(s,\ \alpha_2+\lambda_2s,\ \alpha_3+\lambda_3s),\qquad \lambda_j=N_j/N_1,\quad \alpha_j=\varphi_j-\lambda_j\varphi_1 .$$
The path is $F_c(s)=f_{\hat\chi}(\theta_c(s))$ with $c=(\hat\chi,\alpha_2,\alpha_3,\lambda_2,\lambda_3)\in\mathbb R^{22}$, and the reading times become $s_i=\varphi_1+2\pi N_1t_i$. We put $\lambda_1=1$ and $\alpha_1=0$. The map $(x;t)\mapsto(c;s)$ is a submersion onto its image, and two pairs $(x;t)$ with the same $(c;s)$ differ by an affine change of time.

Let $\mathcal X_m\subset\mathbb R^{22+m}$ be the open set of all $(c;s_1,\dots,s_m)$ that are physical at every $s_i$, and
$$\mathcal F(c;s)=(F_c(s_1),\dots,F_c(s_m))\in\mathbb R^{2m}.$$
Cover the parameters by countably many bounded open boxes. On a box the angles are bounded, so $\mathcal X_m$ and $\mathcal F$ are definable in $\mathbb R_{\rm an}$ there.

**Lemma 2.1 (lifting).** Let $\eta_1,\dots,\eta_d$ be real numbers that are linearly independent over $\mathbb Q$ and $u_i(s)=e^{i\eta_is}$. Let $\Phi$ be an analytic germ at the point $u(s_\ast)$ of $\mathbb C^d$ that is algebraic over $\mathbb C(u_1,\dots,u_d)$. If $\Phi(u(s))=0$ for $s$ near $s_\ast$, then $\Phi=0$.

*Proof.* If $\Phi\ne0$, its minimal polynomial has a nonzero constant term, and after clearing denominators $\Phi$ satisfies a polynomial equation over $\mathbb C[u]$ whose constant term $p(u)$ is not zero. Then $p(u(s))=0$ for $s$ near $s_\ast$. But $p(u(s))$ is a combination of exponentials $e^{i(k\cdot\eta)s}$ with different frequencies and coefficients that are not all zero, so it is not zero. $\blacksquare$

**Good descriptions.** Call $c$ *good* if

- (G1) $1,\lambda_2,\lambda_3$ are linearly independent over $\mathbb Q$, and
- (G2) neither $\mathfrak n(\hat\chi,\cdot)$ nor $\partial_\theta f_{\hat\chi}(\cdot)$ vanishes identically on an open set of physical angles.

**Lemma 2.2.** The set of $c$ that are not good is small in $\mathbb R^{22}$. If $c$ is good, then on every interval on which $c$ is physical (a) $\mathfrak n(\hat\chi,\theta_c(s))$ has only isolated zeros, and (b) $F_c$ is not constant.

*Proof.* (G1) fails on countably many lines in the $(\lambda_2,\lambda_3)$ plane. The zero sets of $\mathfrak n$ and of $\partial_\theta f$ in $\mathcal P_1$ have dimension at most 20 by Section 1, so the $\hat\chi\in\mathbb R^{18}$ over which one of them has a three-dimensional fiber form a semialgebraic set of dimension at most 17. For the second statement let $z_j=e^{i\theta_j}$. The function $\mathfrak n(\hat\chi,\cdot)$ and the components of $f_{\hat\chi}$ are algebraic over $\mathbb C(z_1,z_2,z_3)$, and up to constant factors the $z_j(s)$ are exponentials with the frequencies $1,\lambda_2,\lambda_3$. If one of (a), (b) failed on an interval, Lemma 2.1 would make $\mathfrak n(\hat\chi,\cdot)$, or $f_{\hat\chi}$ minus a constant, zero on an open set of angles, against (G2). $\blacksquare$

## 3. Setups with a common arc

We use a theorem of Ax for one derivation [Ax 1971; stated for several derivations in Kirby, arXiv 1801.08765, Theorem 5.1]. Let $\mathcal K$ be a field of characteristic zero with a derivation $D$ and field of constants $C$, and let $x_j,y_j\in\mathcal K$, $y_j\ne0$, $Dy_j=y_jDx_j$, $j=1,\dots,n$. If no combination $\sum m_jx_j$ with integers $m_j$, not all zero, lies in $C$, then
$$\mathop{\mathrm{trdeg}}\nolimits_CC(x_1,\dots,x_n,y_1,\dots,y_n)\ge n+1 .$$

**Proposition 3.1.** Let $c$ and $c'$ be good. Let $J$ be an interval on which $c$ is physical with $(\hat\chi,\theta_c(s))\in\mathcal G^+$ for all $s\in J$. Let $\psi:J\to\mathbb R$ be real analytic with $\psi'\ne0$ everywhere, let $c'$ be physical on $\psi(J)$, and suppose $F_c(s)=F_{c'}(\psi(s))$ on $J$. Then there is an integer $\nu$ with
$$\psi(s)=s+2\pi\nu,\qquad\hat\chi'=\hat\chi,\qquad\lambda'=\lambda,\qquad\alpha_j'\equiv\alpha_j-2\pi\nu\lambda_j\pmod{2\pi}\quad(j=2,3).$$

*Proof.* Steps 1 and 2 hold for every point $s_\ast$ of $J$. Step 3 chooses it.

*Step 1.* We show that $\psi$ is affine. Work in the field of germs of meromorphic functions of a complex variable at $s_\ast$, with derivation $d/ds$ and constants $\mathbb C$. Suppose $\psi$ is not affine. Apply Ax's theorem to the six functions
$$x_j=i(\alpha_j+\lambda_js),\qquad x_j'=i(\alpha_j'+\lambda_j'\psi(s)),\qquad y_j=e^{x_j},\quad y_j'=e^{x_j'}\qquad(j=1,2,3).$$
If an integer combination of the $x_j,x_j'$ is constant, then $ps+p'\psi(s)$ is constant for the corresponding combinations $p$ of $1,\lambda_2,\lambda_3$ and $p'$ of $1,\lambda_2',\lambda_3'$. As $\psi$ is not affine, $p=p'=0$, and all integers vanish by (G1). So the twelve functions generate a field of transcendence degree at least 7 over $\mathbb C$. The $x_j,x_j'$ lie in $\mathbb C(s,\psi)$. So the field $\mathbb C(y,y')$ has transcendence degree at least 5.

On the other hand, both components $Y_\pm$ of the common path are algebraic over $\mathbb C(y_1,y_2,y_3)$ and over $\mathbb C(y_1',y_2',y_3')$, two fields of transcendence degree at most 3. And $Y_+,Y_-$ are algebraically independent: if $P(Y_+,Y_-)=0$ for a polynomial $P\ne0$, then by Lemma 2.1 $P(f_+,f_-)=0$ for all angles near $\theta_c(s_\ast)$, so the spot would be confined to a curve, although $\partial_\theta f_{\hat\chi}$ has rank two at $\theta_c(s_\ast)$. Hence $\mathbb C(y,y')$ has transcendence degree at most $2+(3-2)+(3-2)=4$. This is a contradiction.

*Step 2: three common frequencies.* Now $\psi(s)=As+B$ with $A\ne0$. Let $\eta_1,\dots,\eta_d$ be a basis over $\mathbb Q$ of the span of the six numbers $\lambda_j$, $A\lambda_j'$, scaled so that $\lambda=\mathsf M\eta$ and $A\lambda'=\mathsf M'\eta$ with integer $3\times d$ matrices. By (G1) both matrices have rank three. The $\eta_i$ are rational combinations of the six numbers, so the two matrices stacked have rank $d$. By Lemma 2.1, applied to the difference of the two sides as a function of $u_i=e^{i\eta_is}$,
$$f_{\hat\chi}(\alpha+\mathsf M\tau)=f_{\hat\chi'}(\alpha'+B\lambda'+\mathsf M'\tau)\qquad\text{for }\tau\in\mathbb R^d\text{ near }s_\ast\eta. \tag{3.1}$$
Let $\mathsf M'v=0$. The right side does not change when $\tau$ moves in the direction $v$. As $\mathsf M$ has rank three, $\alpha+\mathsf M\tau$ covers a neighborhood of $\theta^0=\theta_c(s_\ast)$, so
$$f_{\hat\chi}(\theta)=f_{\hat\chi}(\theta+\epsilon\thinspace\mathsf Mv)\qquad\text{for }\theta\text{ near }\theta^0\text{ and small real }\epsilon .$$
This is the hypothesis of the Rigidity Theorem for the chain $\hat\chi$ and itself, with $C=I$ and $\delta=\epsilon\mathsf Mv$. Here $(\hat\chi,\theta^0)\in\mathcal G_3$, and $(\hat\chi,\theta^0+\delta)\in\mathcal N_3$ for small $\epsilon$. The theorem states that the slope vectors of $\hat\chi$ do not change when prism $j$ is turned by $-\delta_j$. They are not zero, so $\epsilon\mathsf Mv\in2\pi\mathbb Z^3$ for all small $\epsilon$, that is $\mathsf Mv=0$. So $\ker\mathsf M'\subset\ker\mathsf M$. Both kernels have dimension $d-3$, so they are equal, and since the stacked matrix is injective they are zero. So $d=3$.

*Step 3: rigidity.* Now $\mathsf M$ and $\mathsf M'$ are invertible, and (3.1) reads $f_{\hat\chi}(\theta)=f_{\hat\chi'}(C\theta+\delta)$ near $\theta^0$ with $C=\mathsf M'\mathsf M^{-1}$ and $C\theta^0+\delta=\theta_{c'}(\psi(s_\ast))$. By Lemma 2.2(a) for $c'$ we may choose $s_\ast\in J$ so that $(\hat\chi',\theta_{c'}(\psi(s_\ast)))\in\mathcal N_3$. The Rigidity Theorem gives $C=I$, and $\hat\chi'$ is $\hat\chi$ with prism $j$ turned by $-\delta_j$. In both chains the entrance slopes point along the positive first axis, so $\delta\in2\pi\mathbb Z^3$ and $\hat\chi'=\hat\chi$. From $\mathsf M'=\mathsf M$ we obtain $A\lambda'=\lambda$. The first components are $A=1$, so $\lambda'=\lambda$. Then $\delta=\alpha'-\alpha+B\lambda$. Its first component is $B$, so $B=2\pi\nu$, and the other two give the statement about $\alpha'$. $\blacksquare$

## 4. Dimension count

Let $m\ge23$. A *partner* of $(c;s)\in\mathcal X_m$ is a $(c';s')\in\mathcal X_m$ with $\mathcal F(c';s')=\mathcal F(c;s)$. Index $i$ is *isolated* for this pair if $(s_i,s_i')$ is an isolated point of
$$I_{c,c'}=\lbrace(u,u'):F_c(u)=F_{c'}(u')\rbrace,$$
where $u$ and $u'$ run over the parameters at which $c$ and $c'$ are physical.

**Lemma 4.1.** The set of $(c;s)$ that have a partner for which every index is isolated is small.

*Proof.* It suffices to argue in each box. Being isolated is a definable condition, and a definable set of isolated points is finite. So the set of all such quadruples $(c;s;c';s')$ is definable with finite fibers over $(c,c')\in\mathbb R^{44}$. Its dimension is at most 44, and so is the dimension of its projection to $(c;s)$. The space of $(c;s)$ has dimension $22+m\ge45$. $\blacksquare$

**Lemma 4.2.** Let $c$ and $c'$ be good, let $(s_i,s_i')\in I_{c,c'}$ not be isolated, and let $(\hat\chi,\theta_c(s_i))\in\mathcal G^+$. Then the conclusion of Proposition 3.1 holds for $\hat\chi',\lambda',\alpha'$ with some integer $\nu$, and $s_i'=s_i+2\pi\nu$.

*Proof.* By curve selection there is a definable curve $(u(\tau),u'(\tau))$, $0<\tau<\epsilon$, in $I_{c,c'}\setminus\lbrace(s_i,s_i')\rbrace$ that tends to $(s_i,s_i')$ as $\tau\to0$. For small $\tau$ each component is analytic and is constant or strictly monotone. They are not both constant. If only $u$ were constant, $F_{c'}$ would be constant on an interval, and if only $u'$ were, $F_c$ would be, against Lemma 2.2(b). So on short intervals $u'=\psi(u)$ with $\psi$ analytic and $\psi'\ne0$, and $u$ is arbitrarily close to $s_i$, so that $(\hat\chi,\theta_c(u))\in\mathcal G^+$. Proposition 3.1 applies, and the integer $\nu$ is the same along the curve. Let $\tau\to0$ in $u'=u+2\pi\nu$. $\blacksquare$

**Lemma 4.3 (self-intersections of the path).** The set of $(c;s)$ for which $F_c(s_i)=F_c(u)$ for some $i$ and some physical $u\ne s_i$ is small.

*Proof.* Exclude the small set where $c$ is not good or $(\hat\chi,\theta_c(s_i))\notin\mathcal G^+$ for some $i$. It is small by Lemma 2.2 and Section 1, since $(c;s)\mapsto(\hat\chi,\theta_c(s_i))$ is a submersion to $\mathcal P_1$. If $(s_i,u)\in I_{c,c}$ is not isolated, Lemma 4.2 with $c'=c$ gives $u=s_i+2\pi\nu$ and $\nu\lambda_j\in\mathbb Z$, so $\nu=0$ by (G1) and $u=s_i$. Hence every pair $(s_i,u)\in I_{c,c}$ with $u\ne s_i$ is isolated. In a box there are finitely many for each $c$, so $s_i$ is confined to a finite set that depends on $c$, and the dimension is at most $22+m-1$. $\blacksquare$

Let $\mathcal X^\ast$ be the set of $(c;s)\in\mathcal X_m$ such that $c$ is good, $(\hat\chi,\theta_c(s_i))\in\mathcal G^+$ for all $i$, and $(c;s)$ is in neither of the sets of Lemmas 4.1 and 4.3. Its complement is small.

**Lemma 4.4.** Let $(c;s)\in\mathcal X^\ast$ and let $(c';s')$ be a partner with $c'$ good. Then there is an integer $\nu$ with $\hat\chi'=\hat\chi$, $\lambda'=\lambda$, $\alpha_j'\equiv\alpha_j-2\pi\nu\lambda_j$ modulo $2\pi$, and $s_i'=s_i+2\pi\nu$ for every $i$.

*Proof.* By Lemma 4.1 some index is not isolated, and Lemma 4.2 gives everything except the last statement for the other indices. Now $\theta_{c'}(u)\equiv\theta_c(u-2\pi\nu)$ modulo $2\pi$, so $F_{c'}(u)=F_c(u-2\pi\nu)$. Hence $F_c(s_i'-2\pi\nu)=F_{c'}(s_i')=F_c(s_i)$ for every $i$, and $s_i'-2\pi\nu=s_i$ by Lemma 4.3. $\blacksquare$

**Lemma 4.5 (rank).** Outside a small set the derivative of $\mathcal F$ has rank $22+m$.

*Proof.* Otherwise there is an open box on which the rank is a constant $r<22+m$. By the constant rank theorem there are coordinates $(p,q)\in\mathbb R^r\times\mathbb R^{22+m-r}$ on a smaller box in which $\mathcal F$ depends on $p$ only. The complement of $\mathcal X^\ast$ has measure zero, so by Fubini's theorem there is a $p$ for which almost every $q$ gives a point of $\mathcal X^\ast$. All these points are partners of each other and all are good. By Lemma 4.4 each has only countably many partners among them, but there are uncountably many. $\blacksquare$

## 5. Proof of Theorem A

*Order.* Suppose that a competing setup gives the same points in another order. Its times are arbitrary numbers, so they may be numbered by the points to which they belong. In the following the two records agree as lists.

Exclude the $(x;t)$ with $N_1=0$ or with an entrance slope equal to zero, and pass to $(c;s)$ for the others. Preimages of small sets under this submersion are small. Suppose $(c;s)\in\mathcal X^\ast$ and $D\mathcal F$ has rank $22+m$ at $(c;s)$.

*Good competitors.* Let the competing setup $y$ have $n_j'>1$, entrance slopes different from zero and $N_1'\ne0$, and let its $c'$ be good. By Lemma 4.4 the two chains are equal, $\theta_{c'}(s_i')\equiv\theta_c(s_i)$ modulo $2\pi$ at every exposure, $N_j'/N_1'=N_j/N_1$, and $2\pi N_1't_i'+\varphi_1'=2\pi N_1t_i+\varphi_1+2\pi\nu$. So $t_i'=A+Bt_i$ with $B=N_1/N_1'$ and $N_j'=N_j/B$, and every face has the same orientation at corresponding times. This is an affine change of time.

*Remaining competitors.* Their records form families of lower dimension. There are three kinds.

1. $n_j'>1$, entrance slopes not zero, $N_1'\ne0$ and $c'$ not good. By Lemma 2.2 the $c'$ lie in a countable union of definable sets of dimension at most 21, and $s'$ has $m$ coordinates.
2. Some $N_l'\ne0$, and moreover $N_1'=0$, or an entrance slope is zero, or an index is one. An affine change of time gives $N_l'=1$ and $t_1'=0$. Then the setup has 23 free coordinates with at least one more condition, and there are $m-1$ times.
3. All rates are zero. Then the record is one point repeated $m$ times.

In each case the records lie in a countable union of images of definable sets of dimension at most $21+m$. On the open set where $D\mathcal F$ has rank $22+m$ the map $\mathcal F$ is locally injective, so there the preimage of a definable set of dimension at most $21+m$ has dimension at most $21+m$. The set of $(c;s)$ that have a competitor of this kind is therefore small. $\blacksquare$

**Remark 5.1 (unequal thicknesses).** The square roots of a trace do not contain the lengths. So Lemmas 1.1 and 1.2 hold for every given triple $h=(h_1,h_2,h_3)$ of thicknesses, and they also hold when the three thicknesses are added to the coordinates. In the second form the zero set of a function that is not zero at the reference setup has dimension at most $D+2$, where $D=\dim\mathcal P_M$. So the triples $h$ for which this zero set fills an open part of the setups with thicknesses $h$ form a set of dimension at most two. For every other triple Theorem A, Corollary B and Propositions C and D hold with the thicknesses $h$ in place of $(1,1,1)$, because the Rigidity Theorem allows any given thicknesses. A particular triple is covered as soon as the computed items of Section 7 are checked at one setup with that triple.

## 6. Proof of Corollary B and Proposition C

*Corollary B.* Take $m=23$. The exceptional set in $\mathcal X_m$ is a countable union of definable sets of dimension at most $21+m$. For each of them, the $c$ over which its fiber has dimension $m$ form a definable set of dimension at most 21. For every other $c$ all these fibers have dimension less than $m$, so $(c;s)$ lies outside the exceptional set for almost every $s$ with $(c;s)\in\mathcal X_m$. Let the path of $y$ contain the arc $F_c(J)$ with an open interval $J$ on which $c$ is physical. Choose $s\in J^{23}$ outside the exceptional set. Every $F_c(s_i)$ is a point of the path of $y$, so $y$ gives the same 23 points at suitable times. Theorem A applies. $\blacksquare$

*Proposition C.* $\mathcal F$ maps an open part of $\mathbb R^{22+m}$ to $\mathbb R^{2m}$, and $2m<22+m$. Exclude the points $(c;s)$ near which the rank of $D\mathcal F$ is not constant, those with $c$ not good, and those with $F_c'(s_i)=0$ for some $i$. This is a small set: for the last part, $F_c$ is not constant by Lemma 2.2(b), so in a box $s_i$ is confined to a finite set that depends on $c$. Near any other point $(c;s)$ the points of $\mathcal X_m$ with the same record form a manifold $S$ of dimension at least $22-m\ge1$.

Near $(c;s)$ a point $(c';s')$ of $S$ is determined by $c'$ alone. Indeed $F_{c'}(s_i')=F_c(s_i)$, and since $F_c'(s_i)\ne0$ the map $F_{c'}$ is one-to-one near $s_i$ for all $c'$ near $c$. So a continuum of different $c'$ occurs on $S$. If the setups of $c'$ and $c''$ differ by an affine change of time, then $\hat\chi''=\hat\chi'$, $\lambda''=\lambda'$ and $\alpha_j''=\alpha_j'+2\pi\mu_j-2\pi\nu\lambda_j'$ with integers $\mu_j,\nu$. A class of setups related by affine changes of time therefore contains only countably many of the $c'$, so there is a continuum of classes. One setup from each class gives the assertion. $\blacksquare$

## 7. Computed quantities

| Item | Used in | Kind of check | Result | Where |
|---|---|---|---|---|
| Conditions (N), (T), (S) and Lemma 6.2(b) of the general note at the reference configuration of time 0, at all three levels | $\mathcal G_3$, $\mathfrak n$, Lemma 1.1 | interval arithmetic, 300 bits | every quantity certified nonzero | [certificate_generic.log](../units_2026_12_30/certificate_generic.log) |
| Ranks 24 and 45 for 23 consecutive exposures at the reference setup | Prop. D | interval arithmetic, 300 bits | certified | [certificate_rank.log](../units_2026_12_30/certificate_rank.log) |
| $\partial_\theta f$ has rank two at the reference configuration of time 0 | $\mathcal G^+$, (G2) | interval arithmetic, 300 bits | a $2\times2$ determinant is at least 20.4 | [check_times.py](check_times.py) spot, [check_spot.log](check_spot.log) |

Two further checks are not used in the proof. They test its predictions at one setup. With 23 unequal times the derivative of $\mathcal F$ at the reference setup has rank $45=22+23$, as Lemma 4.5 states for almost every setup and choice of times ([check_rank23.log](check_rank23.log)). With 22 unequal times it has rank $44=22+22$ ([check_rank22.log](check_rank22.log)). At that setup 22 spots without times therefore also determine the setup locally, up to an affine change of time. Whether 22 spots suffice globally is open.

## 8. Scope and limitations

1. The results concern exact spots and include no error bound. With errors and unbounded time intervals between spots the compatible rates are dense, so the rates are not determined ([free_times.md](../../../archive/full18/research/full18/clock_invariance_2026_12_13/free_times.md)).
2. The proof is not constructive. The solver of [direct24_2026_12_30](../direct24_2026_12_30/README.md) requires spots in known order and equally spaced in time.
3. Patterns that close exactly, with rates in integer ratios, belong to the exceptional set.
4. The times are in general position. Equally spaced times are a special case that Theorem A does not cover. For consecutive exposures in known order the general note applies, with the same times for the competing setup.
5. The thicknesses are known. The statements assume equal thicknesses, which serve as the unit of length. Remark 5.1 treats unequal ones.
6. The exceptional set has measure zero. The note does not describe it further and gives no estimate of the distance of a given setup from it.

## References

J. Ax. "On Schanuel's conjectures." Annals of Mathematics 93, 252-268 (1971). [10.2307/1970774](https://doi.org/10.2307/1970774)

J. Kirby. "Variants of Schanuel's conjecture." [arXiv 1801.08765](https://arxiv.org/abs/1801.08765) (2018).

L. van den Dries and C. Miller. "Geometric categories and o-minimal structures." Duke Mathematical Journal 84, 497-540 (1996).
