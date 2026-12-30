# Exact continuous tracking through the full field

Keep the hardware, calibrated model and rest-at-acquisition convention of [the optical benchmark](optical_theory.md). Let the true target $z$ be any path in the closed 9.9 mm disk with $|\dot z|\le V$ and $|\ddot z|\le B$ almost everywhere (Lipschitz velocity). At $B=1$ mm/s² and $V=0.0409$ mm/s, the controller below tracks $z$ **exactly at every instant**. Every shaft stays below 0.303 rad/s and 1 rad/s², and the modeled ray clears all six apertures at every instant. This strengthens the positive-tolerance construction in [extension.md](extension.md). Exact tracking concerns the ideal model; a numerical or hardware implementation needs its own error allowance.

## Use history for the director, and the actual spot for the inverse

Write $Q(z,g)=(g,\ g+P(\mathrm{Rot}(-g)z))$ for the three motor angles on the 2 mm parked-wedge inverse sheet. Write $G(z)=\arg z-\beta(|z|)$ for the director of the outer radial sheet. The central sheet is chosen through the $s=0.2$ preimage as in the [handoff proof](extension.md). Throughout their common regular region,

$$
             Q(z,G(z))=q_{\rm outer}(z)
$$

as continuous angular lifts up to constant full turns. Use the optical bounds $L=0.507,C=1.097$ for the first and second derivatives of each parked-shaft inverse coordinate and $L_o=0.668,C_o=0.520$ for each outer-shaft inverse coordinate. The true $\beta$ on the radial sheet has $|\beta'|\le0.017$, $|\beta''|\le0.022$ from 1.57 mm up to 9.9 mm. Extend it affinely below 1.57 mm for purposes of scheduling only. The optical replay checks the underlying ring starts strictly below 1.57 mm.

Use $k=0.02$, $c=0.07$, $h=1.65$, $H=1.98$ in mm, and $R=2$ mm. For $V>0$ form the running average $u$ of the targets over the preceding $k/V$ seconds with constant prehistory. Thus $|u-z|\le e=k/2$, $|u'|\le V$, $|u''|\le 2V^2/k$. Feed $u$ to the raw director in [extension.md](extension.md), holding below the inner threshold and acquiring the outer bearing with its 0.50/0.40 mm hysteresis and 1.50 mm lock. Extend its initial angular lift constantly before time zero. Average this raw angle over $c/V$ seconds and call the result $b(t)$.

For $|u|\le h$ use $Q(z,b)$. For $h\le|u|\le H$ let $w=\chi(|u|)$, where $\chi=3s^2-2s^3$ on $s=(|u|-h)/(H-h)$, clipped at its endpoints. Use

$$
   g=(1-w)b+wG(z),\qquad q=Q(z,g).
$$

For $|u|\ge H$ use $q_{\rm outer}(z)$ directly. The taper always has $|z|\le H+e<2$, and all points in the director averaging window have $|u(t')|\ge h-c=1.58>1.57>1.50$. The entire window therefore follows the true outer bearing $G(u)$ throughout a taper. The straight segment from $u$ to $z$ stays above $h-e>1.57$. Choose the angular lift of $G(z)$ nearest $b$ on the taper; the explicit discrepancy below is less than 0.029 rad. At its endpoints $\chi'=0$, so both angular positions and velocities match. In neighborhoods of the outer join the true optical branches agree for the actual $z$, including its radial derivative. A pasted $C^1$ rule with uniformly bounded almost-everywhere acceleration on the three regions is globally $C^{1,1}$ here: near each join both formulas extend with Lipschitz first derivatives to a common open overlap and the clipped cubic is $C^{1,1}$. This remains true under arbitrarily repeated crossings. All optical outputs are $z$ itself. At an initially resting target the target average and director average start with zero velocity, as do the commanded shafts.

## Bounds retaining the physical acceleration cancellation

For the inner mode the reference rate and acceleration are bounded by $K V$ and $(2K/c)V^2$ with $K$ given in [extension.md](extension.md). Direct differentiation of $Q(z,b)$, using $|z|\le h+e$, gives the first row of the table below. For the outer mode the original optical bounds suffice.

On the taper define

$$
\begin{aligned}
G_1&=\sqrt{(h-e)^{-2}+0.017^2},&
J&=(h-e)^{-2}+0.017/(h-e)+0.022,\\
G_s&=\sqrt{(h-c)^{-2}+0.017^2},&
J_s&=(h-c)^{-2}+0.017/(h-c)+0.022,\\
D&=cG_s/2+eG_1,&p&=1.5/(H-h),\quad p_2=6/(H-h)^2 .
\end{aligned}
$$

Here $|G(z)-b|\le D$ follows by integrating the history of the locked angle and the straight segment from $u$ to $z$. Throughout its averaging window the raw angle is $G(u)$, and therefore $|b'|\le G_s V$ and $|b''|\le D_2 V^2$, with $D_2=\min(2G_s/c,2G_s/k+J_s)$. The first acceleration estimate follows by differencing the two endpoint angular velocities. The second follows by averaging the chain-rule acceleration of $G(u)$. Also $|w'|\le pV$ and $|w''|\le (2p/k+p/h+p_2)V^2$. Consequently

$$
\begin{aligned}
|g'|&\le SV,\qquad S=\max(G_1,G_s)+pD,\\
|g''-w\thinspace DG(z)\thinspace z''|&\le W V^2,\qquad
W=\max(J,D_2)+2p(G_s+G_1)+(2p/k+p/h+p_2)D .
\end{aligned}
$$

For each scalar shaft component the parked inverse gives

$$
|Q_z|\le L,\quad |Q_{zz}|\le C,\quad
|Q_g|\le T=1+RL,\quad |Q_{zg}|\le M=CR+L,\quad |Q_{gg}|\le N=CR^2+LR .
$$

These follow by differentiating $\mathrm{Rot}(-g)z$ and its angular derivative, both with Euclidean norm at most $R$; the first bound on $Q_z$ also includes the first, target-independent director component. The symmetric scalar Hessian bound on directional squares controls its full operator norm by polarization.

In the second derivative of $Q(z,g)$ the coefficient multiplying the **actual** target acceleration is

$$
       Q_z(z,g)+w Q_g(z,g)\thinspace DG(z).
$$

At $g=G(z)$ it is a convex combination of $Q_z(z,G(z))$ and the derivative of the true radial inverse $q_{\rm outer}(z)$. Thus its operator norm at that point is at most $\max(L,L_o)$. Changing the director to $g$ costs at most $(M+NG_1)D$ by the mean-value theorem on the angular lift. Each intermediate parked inverse in that argument remains in the certified disk. The remaining terms of the second derivative have magnitude at most $[TW+C+2MS+N S^2]V^2$. This cancellation lets ordinary target accelerations be tracked from the actual measurement while the director repositions smoothly.

For bounds of the form $|q'|\le l V$ and $|q''|\le m B+n V^2$, the outward results are

| Mode | $l$ | $m$ | $n$ |
|---|---:|---:|---:|
| Inner | 7.391977 | 0.507 | 269.230613 |
| Taper | 2.040850 | 0.837452 | 96.700913 |
| Outer | 0.668 | 0.668 | 0.520 |

With $B=1$ and $V=0.0409$, the worst speed is at most 0.302332 rad/s and the worst acceleration is at most 0.999214 rad/s². The proof has no positive pointing-tolerance premise. Run the following command from the repository root to repeat the physical interval checks and all derivative budgets.

~~~powershell
python -B research/full18/tracking_limits_2026_11_20/extension_exact.py --replay-optics
~~~
