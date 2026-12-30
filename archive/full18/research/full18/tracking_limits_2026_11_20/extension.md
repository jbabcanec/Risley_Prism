# A causal lift over the full 9.9 mm disk in coupled Snell optics

On the centered, axial, equal-wedge bench of [the optical study](optical_theory.md), every target confined indefinitely to the closed disk of radius **9.9 mm** can be tracked within **0.01 mm Euclidean distance** at any speed up to **0.0396 mm/s**. Motor limits are **0.4 rad/s** and **1 rad/s²** on each of the three shafts. The target starts acquired at rest. A target acceleration cap of 1 mm/s² is admissible; the positive-tolerance construction also works with a speed cap alone. Every modeled ray passes all six aperture tests throughout. This is a lower bound for one exact calibrated design. No inference about the optimal speed follows from tightness of the chosen control budget.

## Two optical premises and a common inverse

The setup is axially symmetric. Simultaneously adding $\gamma$ to the shaft phases rotates the screen point by $\gamma$ and preserves the aperture radii. Park the first wedge and write $F(p)$ for its screen map with the other two angles as inputs. The interval cover in [radial_optics.py](radial_optics.py) certifies that all preimages of the 2 mm disk are regular. Its torus is compact, all optical guards pass, and a nonempty inverse sheet extends over that simply connected disk by proper covering. Its lift to angles in $\mathbb R^2$ satisfies the uniform bounds

$$
\Vert DP\Vert_{2\to\infty}\le0.507,\qquad
\sup_{|d|=1}\Vert D^2P[d,d]\Vert_\infty\le1.097.
$$

With the same first wedge parked, rotate the other two through the actual angles $\phi_2-s,\phi_3+s$, where $\phi_i$ are the calibrated mount angles. Denote the screen output of this configuration by $h(s)$. The exact interval calculation for $0.2\le s\le1.2$ proves that $r=|h(s)|$ increases strictly from below 2 mm to above 9.9 mm. Let $\beta(r)=\arg h(s(r))$. On the whole arc, $|\beta'|\le0.017$ and $|\beta''|\le0.022$. The inverse using the common rotation $\arg z-\beta(r)$ has Euclidean gradient norm at most 0.668 and Hessian norm at most 0.520 in each shaft coordinate.

Choose the inner sheet $P$ through the actual preimage at $s=0.2$. Since $|h|$ increases, unique lifting for a covering guarantees that $P(h(s))$ follows this particular native curve all the way to the join radius of 2 mm. The inverse derivative stays nonsingular through the join by the certified local inverse neighborhoods. This identifies both sections in their common frame. Extend $\beta$ to $0\le r<2$ by the affine function matching its value and first derivative at 2. Call the resulting $C^{1,1}$ function $\widetilde\beta$. This continuation is defined in the overlapping optical coordinate chart and imposes no physical condition there on $h$.

## Orienting the central sheet while the spot moves

Initially let $z$ be a target with speed $V>0$ and acceleration $B$. Write $r=|z|$ and $\theta=\arg z$ where used. In the central disk, **any** first director angle $\gamma$ is permitted. Taking the two other angles from $P(\mathrm{Rot}(-\gamma)z)$ and adding $\gamma$ to both gives the exact original point $z$. The control uses this freedom to align with the outer branch while the ray remains in the central disk.

Build a continuous unwrapped reference director $\gamma_0$. In the inner state hold it fixed. On reaching $r=0.50$ outward, enter the active state with $\delta$ chosen so that $\theta-\widetilde\beta(r)+\delta$ agrees with the held angle modulo a turn and $|\delta|\le\pi$. While active set

$$
\gamma_0=\theta-\widetilde\beta(r)+(1-\lambda(r))\delta,\qquad
\lambda(r)=\mathrm{clip}(r-0.50,0,1).
$$

Use the continuous angular lift matching the preceding angle. On falling to $r=0.40$ enter the fixed state with the current angle. At startup use the fixed state below 0.50, or the active state with $\delta=0$ elsewhere. Radii here and below are in mm. Each successive state change requires at least $0.1/V$ seconds. By $r=1.50$ every reference is locked to $\theta-\widetilde\beta(r)$ modulo a turn. Since the angular and radial unit directions are perpendicular, its speed is at most $KV$, with

$$
K=\max\left\lbrace\sqrt{(1/0.50)^2+(\pi+0.017)^2},
                  \sqrt{(1/0.40)^2+0.017^2}\right\rbrace.
$$

To meet the motor acceleration limit, average **the continuous real angle** $\gamma_0$ over the trailing window $c/V$ with $c=0.10$ mm. Call this average $\bar\gamma$. Its discrepancy from $\gamma_0$ is at most $D=Kc/2$, its speed is at most $KV$, and its acceleration is bounded by $(2K/c)V^2$ almost everywhere. Extend the initial angle constantly into the past.

Let $\chi(r)$ increase from 0 to 1 on $h=1.50$ to $H=2.00$, using $3x^2-2x^3$ with $x=(r-h)/(H-h)$, and stay constant elsewhere. The commanded director is

$$
\gamma=(1-\chi)\bar\gamma+\chi\gamma_0 .
$$

The entire taper is in the region in which $\gamma_0$ is locked and regular. The two endpoints have $\chi'=0$, so velocity is continuous across the joins; the construction admits an almost-everywhere acceleration bound. Use the central inverse with this director up to $r=H$. From there use the radial inverse with the fully locked director. At the join, the compensated central point is $r e^{i\widetilde\beta(r)}$. Its value and radial derivative at $H$ match $h(s(r))$, since $\chi=1$, $\chi'=0$ and $\widetilde\beta$ matches $\beta$ to first order. The optical sheet identity gives matching shaft positions up to the choice of angular lifts and matching shaft velocities. Piecewise bounded second derivatives then bound the global acceleration almost everywhere, including repeated radius crossings. The controller uses the target only through the present.

## Explicit acceleration and speed budgets

On the taper put $G=\sqrt{h^{-2}+0.017^2}$, $G_2=h^{-2}+0.017/h+0.022$, $P_1=1.5/(H-h)$ and $P_2=6/(H-h)^2$. There $|\gamma_0'|\le GV$ and $|\gamma_0''|\le GB+G_2 V^2$. This follows from the polar gradient, the $r^{-2}$ angular Hessian and the radial-function Hessian eigenvalues $\beta''$ and $\beta'/r$. The taper derivative is bounded by $P_1 V$ and its second derivative by $P_1 B+(P_2+P_1/h)V^2$. Product differentiation therefore gives, throughout the central region,

$$
\begin{aligned}
|\dot\gamma|&\le S V,\quad S=K+P_1D,\\
|\ddot\gamma|&\le U B+W V^2,\quad U=G+P_1D,\\
W&=\max(G_2,2K/c)+(P_1/h+P_2)D+2P_1(K+G).
\end{aligned}
$$

The compensated input $y=\mathrm{Rot}(-\gamma)z$ has speed at most $(1+HS)V$ and acceleration at most $(1+HU)B+(HW+2S+HS^2)V^2$. Substitution in the two central inverse derivative bounds, then inclusion of the outer inverse bounds, gives, for every shaft,

$$
|\dot q|\le9.165842 V,\qquad
|\ddot q|\le2.979518 B+337.785571 V^2 .
$$

Thus the same design has an exact, zero-tolerance speed guarantee whenever a target class meets these motor budgets. To cover the benchmark with target acceleration 1, feed the above lift the running average of the **actual target positions** over a second trailing window of length $T=2\epsilon/V$, with constant initial prehistory. Convexity of the disk keeps that target in the certified field. Its speed is at most $V$, its acceleration at most $V^2/\epsilon$, and its distance to the original motion at most $VT/2=\epsilon$. The motor angles derived from this target remain exactly on aperture-verified optical sheets. From rest the averaged target and all motor angles start with zero velocity.

With $V=0.0396$ and $\epsilon=0.01$, rational outward arithmetic gives shaft speed at most 0.362968 rad/s and acceleration at most 0.996938 rad/s². This guarantee applies to every admissible path on the entire 9.9 mm disk and its centered subdisks. A shifted, non-axial source, finite beam footprint, a different aperture or a different optical family requires its own radii and derivative certificates.

From the repository root, run the following command to replay both the physical interval domains and the final control budget.

~~~powershell
python -B research/full18/tracking_limits_2026_11_20/extension.py --replay-optics
~~~
