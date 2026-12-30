# Three general wedges

**December 29, 2026 · Supersedes item 1 of the audit record in this folder**

The audit first described the gap as "one of eight arrangements", meaning which face of each prism is square to the axis. That framing was wrong. A prism is a wedge with two faces and each face has its own tilt. A square face is the special case of zero tilt. The model has to take any such wedge, three of them.

## What real prisms look like

- Catalogue wedges are drawn with one face square to the barrel and one tilted face. Thorlabs PS810: 3°53′ wedge, 4.72 mm thick, BK7 ([catalogue page](https://www.thorlabs.com/catalogpages/789.pdf)).
- The scan-pattern literature names the faces the same way: "'a' denotes a diopter perpendicular to the optical axis (O.A.) and 'b' a tilted one", with pairs ab-ab, ab-ba, ba-ba and ba-ab ([Duma and Dimb 2021](https://www.mdpi.com/2076-3417/11/18/8451), Figure 2).
- A mounted prism is not square. The calibration model of a real unit, the Livox Mid-40, starts from "a perpendicular face (P) and an angled face (A)" in the order PA-AP and then gives every face normal of each prism a tilt error: "Each prism is affected by tilt errors and has a unique axis of rotation" ([Brazeal, Wilkinson and Hochmair 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8309668/)). Its prisms are 18° wedges of index 1.51 at −4664 and 7294 rpm.

So the object that reflects reality is a wedge whose two faces are both tilted with respect to the rotation axis, by any amount and in any direction.

## Model

Prism $j$ turns about the axis at rate $N_j$. In its own frame the entrance face has slope vector $\sigma^{a}_j$ and the exit face has slope vector $\sigma^{b}_j$, two numbers each. At time $t$, with $\theta_j=2\pi N_jt$,

$$\text{entrance: } z=\zeta_j+(R(\theta_j)\sigma^a_j)\cdot x,\qquad \text{exit: } z=\zeta_j+h_j+(R(\theta_j)\sigma^b_j)\cdot x .$$

The glass thickness at $x$ is $h_j+R(\theta_j)(\sigma^b_j-\sigma^a_j)\cdot x$. The difference $\sigma^b_j-\sigma^a_j$ is the wedge vector and points to the thick side. A catalogue wedge with its square face toward the source has $\sigma^a_j=0$, the same wedge turned round has $\sigma^b_j=0$, an isosceles wedge has $\sigma^a_j=-\sigma^b_j$, and a wedge tilted in its mount has both nonzero and not parallel. The phase of a rotor is the direction of its slope vectors at $t=0$.

Every face obeys one law. A plane $z=c+s\cdot x$ separates index $m_a$ from $m_b$. With incoming optical momentum $(q,Z)$,

$$P=Z-s\cdot q,\quad D=1+s\cdot s,\quad E=\sqrt{P^2+D\Delta},\quad \Delta=m_b^2-m_a^2,\quad \mu=\frac{\Delta}{P+E},\quad (q,Z)\mapsto(q-\mu s,\ Z+\mu).$$

**Unknowns.** Three rates, twelve face slopes, three indices, gap, screen distance and the incident ray: 24, with prescribed thicknesses and one common gap. The manuscript's 18 are the subfamily $\sigma^a_1=\sigma^a_2=\sigma^a_3=0$ with that fact assumed known. Wedges whose two tilts lie in one plane have 21.

Code: [wedge.py](wedge.py). It reproduces all eight one-square-face arrangements of [stack.py](stack.py) to $9\times10^{-15}$ mm.

## What the numbers say for three general wedges

All checks are numerical, at random setups, with complex-step derivatives at 50 digits. Logs: [check_wedges.log](check_wedges.log), [check_wedges_sens.log](check_wedges_sens.log), [check_one_two.log](check_one_two.log).

| Question | Result |
|---|---|
| Does the record pin all 24 unknowns locally? | Yes. Rank 24 of 24 at four random general setups and at the Figure 8 wedges in four orientations. |
| Does the rank condition behind Appendix A.2 hold? | Yes. Rank $[J,TJ]=45=2\cdot24-3$, the largest possible. The same method then needs $2m\ge45$, that is **23 consecutive positions** in place of 17. |
| Wedges with both tilts in one plane (21 unknowns) | Rank 21 and 39. Twenty positions. |
| Is a catalogue wedge a special point? | No. With the first faces square but not assumed square the rank is still 24. The record itself says that the face is square. |
| Shorter chains | One general wedge: rank 11 of 11. Two: 18 of 18. |
| Beam exactly on the rotation axis | Rank 23 of 24 for every wedge shape. The first prism then acts only through the ray it emits in its own frame, which has four coordinates, while the prism has five parameters. |
| Price of the generality | At the Figure 8 wedges the weakest direction is 0.022 µm per unit for 24 unknowns against 0.14 with the first faces known to be square. It is again the first glass index, now traded against both tilts of the first prism. |

## What is proved and what is not

- **Proved in Lean:** the subfamily with all first faces square and known to be square (18 unknowns, 17 positions, and the ten-exposure theorem).
- **Carries over to general wedges without change:** scale invariance, the affine dependence on lengths, the identity $J_\omega=TJ_\phi$, and the abstract step of Appendix A.3. That step uses only the time structure and the rank condition. It reduces any second explanation to a tick-by-tick identity $f_\chi(\theta)=f_{\chi'}(C\theta+\delta)$ between the two spot maps on the torus of rotor angles.
- **Does not carry over:** Appendix A.4, which turns that identity into equality of the prisms in beam order. It starts from the line through a fixed centre, and that line exists only when the last prism has a square first face.

## A way to do the ordering step for any wedge

Write a transverse vector in the coordinates $v_\pm=v_x\pm iv_y$, so that $u\cdot v=\tfrac12(u_+v_-+u_-v_+)$. A face of a rotor at angle $\theta$ has $s_+=\sigma_+\zeta$ and $s_-=\sigma_-/\zeta$ with $\zeta=e^{i\theta}$, and $s\cdot s=\sigma_+\sigma_-$ does not depend on $\zeta$. Continue the angle of one prism to imaginary infinity, $\zeta\to\infty$, with everything else fixed.

**Lemma A (a face at infinity).** Let a ray with momentum $(q,Z)$, $q_-\ne0$, $Z\neq0$, meet such a face. On the root with $E/P\to1$, as $\zeta\to\infty$:

1. the hit point tends to the point of the ray where $x_-=0$, whatever the slope and the position of the face;
2. the momentum tends to $(q_++\Delta/q_-,\ q_-,\ Z)$.

*Proof.* $P=Z-\tfrac12(\sigma_+\zeta q_-+\sigma_-q_+/\zeta)=-\tfrac12\sigma_+q_-\zeta\thinspace(1+O(1/\zeta))$. On the stated root $\mu=\Delta/(P+E)=\Delta/(2P)\thinspace(1+O(P^{-2}))$, so $\mu s_+\to-\Delta/q_-$, $\mu s_-\to0$ and $\mu\to0$. This is item 2. For item 1, the ray $x^0+\tau r$ with $r=q/Z$ meets the plane where $\tau(1-s\cdot r)=c-z^0+s\cdot x^0$. Both $s\cdot r$ and $s\cdot x^0$ are dominated by their $\zeta$ terms, so $\tau\to-x^0_-/r_-$. ∎

**Corollary (a prism at infinity is air).** A prism has $\Delta=+\nu$ at its entrance and $-\nu$ at its exit, $\nu=n^2-1$. After the entrance the ray starts from a point with $x_-=0$ and has the same $q_-$ and $Z$ as before, so it meets the exit face at the same point, and there $q_+$ returns to its original value. The outgoing ray tends to the incoming ray. The spot therefore tends to the spot of the chain with that prism removed, with error $O(1/\zeta)$. The same holds for $\zeta\to0$ with the roles of $+$ and $-$ exchanged, and for several prisms sent away together.

**Check** ([check_infinity.log](check_infinity.log), 80 digits, random general wedges). Distance to the spot of the reduced chain at $T=-\mathop{\mathrm{Im}}\theta=12,18,24$: 16.5, 0.041, 0.00010 for prism 1; 18.8, 0.047, 0.00012 for prism 2; 12.7, 0.032, 0.000079 for prism 3. Each step of 6 in $T$ divides the error by $e^6$. Two prisms sent away together at different rates reach the chain without both.

**The other roots of the last prism** ([check_lastprism.log](check_lastprism.log)). For the last prism the three other choices of roots do not stay bounded. With $\ell$ the axial distance from the point $x_-=0$ of the incoming ray to the screen,

$$y_+/\zeta\to-\sigma^b_+\thinspace\ell\ \text{ on }(+,-),\qquad y_+/\zeta\to-\sigma^a_+\thinspace\ell\ \text{ on }(-,+),$$

and a third nonzero constant on $(-,-)$. The two formulas agree with the computed values to 12 digits. They are derived the same way as Lemma A and are stated here without a written proof. For a prism that is not last the other roots can stay bounded (limits near 327 and 576 mm in the test), so the stripping has to start at the screen.

**What this gives.** The identity $f_\chi(\theta)=f_{\chi'}(C\theta+\delta)$ holds between analytic functions, so it holds for their continuations.

1. Turning the last prism alone changes two square roots. Turning an earlier one changes four or six. The last rotor is therefore recognisable in both descriptions.
2. Along the last angle exactly one of the four sheets stays bounded, in both descriptions. Its limit is the spot map of the chain with the last prism removed. So the two descriptions also agree with one prism fewer.
3. Repeat down to the bare beam.
4. Climb back. At each level the incoming ray is already known, and the growth constants above give the two face slopes of the last prism directly. The sense of rotation is fixed because the growth is in $y_+$ and not in $y_-$.

Nothing in these steps looks at how a prism is cut. The same argument would cover any number of prisms.

**Written out.** The full argument is in [general_wedge_proof.md](general_wedge_proof.md): statement for 24 unknowns and 23 positions, the reduction to an identity between spot maps, the prism at infinity, the read-off of the last prism from its four sheets, the lemma that tells the last prism apart, the induction, and the list of computed conditions. The rank at 23 positions is certified by interval arithmetic ([certify_rank.log](certify_rank.log)). The other computed conditions are floating-point evaluations at 50 digits ([check_generic.log](check_generic.log)). The proof is written, not formalised.
