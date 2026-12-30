# Whole-field tracking speed of the stock triple: tighter bounds

This directory continues [the November 20 tracking study](../tracking_limits_2026_11_20/README.md). Same bench, same contract: centered axial source, three stock wedges (slope 0.0679, index 1.51509), 3 mm vertex thickness, 8 mm gaps, 120 mm to the screen, six 10.04 mm clear radii. Each shaft turns without a stop at up to 0.4 rad/s and 1 rad/s². The target starts at rest, stays in the field for all time and has acceleration at most 1 mm/s². The spot must stay within 0.01 mm per coordinate. The controller sees the target through the present and may pick its starting shaft angles, at rest. Everything concerns the ideal monochromatic center ray with exact observation and actuation.

Write V* for the largest target speed at which one causal controller works for every admissible target.

## Result

On the closed native disk (radius 13.761252593… mm), with the first spot allowed anywhere in the tolerance:

| | Before (Nov 20) | Now |
|---|---:|---:|
| Guaranteed speed, lower bound | 0.03071626 mm/s | **0.11 mm/s** |
| Guaranteed speed, upper bound | 1.58112024 mm/s | **1.073 mm/s** |
| Ratio of the two bounds | 51.5 | 9.8 |
| Proved gain over the best centered pair (pair ceiling 0.00510376 mm/s) | 6.0183× | **21.55×** |

The same controller gives 0.11 mm/s with zero modeled error on the closed 9.9 mm disk (was 0.0409 mm/s), and the same ceiling applies there, so the proved gain on that disk is also 21.55× (was 8.0137×).

Both new bounds are proved with rational and outward dyadic interval arithmetic on the exact Snell map. **The exact value of V* is still open.** It lies between 0.11 and 1.073 mm/s. The row "first hit exactly on target" of the November 20 table is not changed by this work.

## The ceiling: a timed break-away

**Statement.** No controller tracks every admissible target of speed at most 1.073 mm/s. This holds on every centered disk of radius at least 5.7 mm, for either acquisition rule, and even with full preview of the path after the break-away begins.

**Path.** The target ramps from rest onto a circle of radius $r_c = 2.68196$ mm about the axis and keeps the speed $s = 1.073$ mm/s. Its angular rate $s/r_c$ is then above the shaft cap $\Omega = 0.4$ rad/s, and its acceleration is $s^2/r_c < 0.43$ mm/s². At a time $T$ it leaves on an arc of radius $s^2/A$ that curves away from the axis through 1.2657 rad, then runs straight for 1.3992 mm, then brakes to rest. Speed never exceeds $s$ and acceleration never exceeds $A = 1$ mm/s². The break-away takes $\tau < 2.6622$ s and ends at radius $r_2 > 5.0554$ mm.

**Why it defeats every controller.** In the frame of shaft 1 the set of spots the instrument can produce is fixed. Opposite shaft 1 it reaches about 3.85 mm, and it reaches farther only at an angle away from that direction. Write $\varphi$ for the target bearing minus the angle of shaft 1.

1. On the circle, $\dot\varphi \ge s/r_c - \Omega > 0$, so $\varphi$ sweeps through every value. The shaft history on the circle does not depend on $T$, because the controller is causal.
2. During the break-away shaft 1 has rate at most $\Omega$ and acceleration at most $\Gamma = 1$ rad/s². Whatever its rate at time $T$, the set of angles it can reach after time $\tau \ge \Omega/\Gamma$ is an interval of half length at most $\Omega\tau - \Omega^2/(2\Gamma)$, and the center of that interval depends continuously on its rate at $T$.
3. The bearing change over the break-away is a fixed number. So the center of the reachable interval for $\varphi$ at the end is a continuous function of $T$ that tends to infinity. By the intermediate value theorem some $T$ puts it at $\pi$ modulo $2\pi$.
4. For that $T$, at the end of the break-away the spot is within $\mu = \Omega\tau - \Omega^2/(2\Gamma) + \iota < 0.98765$ rad of the direction opposite shaft 1, where $\iota = \arcsin(\sqrt2\thinspace\epsilon/r_2)$ is the angle the tolerance subtends. The spot radius must be at least $r_2 - \sqrt2\thinspace\epsilon > 5.0413$ mm.
5. An interval cover of the whole two-torus of the other two shaft angles proves that every spot in that sector has radius below 5.0413 mm. No admissible configuration is within tolerance of the target.

The cover uses 1808 cells with mean value enclosures and takes about 8 s. Reproduce with `escape_upper.py`. The circle-only winding argument of November 20 gave 1.5811 mm/s.

## The floor: a controller for the whole field

**Statement.** For every admissible target of speed at most 0.11 mm/s on the closed native disk, the controller below keeps the spot within 0.00981 mm of the target (Euclidean, hence per coordinate) at every time, with every shaft rate at most 0.3915 rad/s and every shaft acceleration at most 0.9767 rad/s², starting from shafts at rest. Every ray passes all transmission, forward travel and aperture checks.

### Outer section and rim compression

Put $u = (1, -1, -0.0794)$ and let $h(\tau)$ be the spot for shaft angles $\tau u$. Its radius $\rho(\tau)$ falls strictly from $R$ at $\tau = 0$; write $Y(\tau) = R - \rho(\tau)$ for the beam depth and $\beta(\tau)$ for the bearing of $h$. For a target at bearing $\theta$ and depth $x = R - r$ the outer section sets

$$q_j = \theta - \beta(\tau) + u_j\tau,\qquad \tau = T(x) = Y^{-1}(x + e(x)).$$

The spot is then at bearing $\theta$ and depth $x + e(x)$, so the error is exactly $|e(x)|$, radial. The profile $e$ is explicit: with $\psi(x) = p_0 + g_d x - c_0 L(e^{x/L} - 1)$,

- $e = \psi^2 - x$ on $[0, x_J]$,
- a short quadratic piece that brings $e'$ to zero,
- a constant up to depth 1.5 mm,
- a cubic step down to zero at depth 3.8 mm, and zero beyond.

It starts at $e(0) = 0.0098$ (the beam waits just inside the rim), dips to about $-0.0091$ near depth 0.06 mm and returns to about $+0.0098$. The proved bound is $\sup|e| \le 0.00981$ mm and $1 + e' \ge 0.42$.

The reason for this shape: at the rim the three wedges are aligned and depth grows only like the square of the opening $\tau$. If the beam waits a little inside the rim, $\tau$ can be made an almost affine function of target depth, so the shaft acceleration is the target acceleration times a bounded slope. With the direction $u$ (wedges 1 and 2 opening against each other, wedge 3 nearly still) that slope stays just under the cap. This is why the rim does not force the speed down at this tolerance the way the November 20 trimmed and time-averaged rim policy did.

**Radial speed near the rim.** Every admissible target has $\dot r^2 \le 2A(R - r)$. Its radial acceleration is $\ddot r = a_r + r\dot\theta^2 \ge -A$. If $\dot r = v > 0$ now, the radius grows by at least $v^2/(2A)$ before the radial speed can vanish, and the target must stay inside. If $\dot r = -v < 0$ now, then $\dot r \le -v + As$ at the time $s$ seconds earlier, so the radius was larger by at least $v^2/(2A)$ at time $v/A$ ago, and the target had been running at least that long because it started at rest.

**Demands.** With polar target velocity $(v_r, v_t)$ and acceleration $(a_r, a_t)$,

$$\ddot q_j = \frac{a_t}{r} - \frac{2v_rv_t}{r^2} + (u_j - \beta')\left[-T'\left(a_r + \frac{v_t^2}{r}\right) + T''v_r^2\right] - \beta''T'^2v_r^2 ,$$

with $T' = (1 + e')/Y'$ and $T'' = e''/Y' - (1 + e')^2Y''/Y'^3$. So with $W_j = |u_j - \beta'|$ and $w = \min(V^2, 2Ax)$,

$$|\ddot q_j| \le A\sqrt{r^{-2} + W_j^2T'^2} + \frac{2\sqrt w\thinspace V}{r^2} + W_j\left(\frac{|T'|V^2}{r} + |T''|w\right) + |\beta''|T'^2w,\qquad |\dot q_j| \le \frac Vr + W_j|T'|\sqrt w .$$

`outer_zone.py` evaluates these on 3685 cells in $\tau$ (mean value enclosures of $Y'$ and $\beta'$, natural enclosures of the second derivatives) and gets rate at most 0.1149 rad/s and acceleration at most 0.9767 rad/s² for all depths down to radius 4.5 mm at $V = 0.11$.

### Director zone

Inside radius $r_{t1} = 3.95$ mm shaft 1 is a director with angle $g(t)$ and shafts 2 and 3 solve the exact two-shaft inverse for the present target:

$$q = \big(g,\ g + P_2(y),\ g + P_3(y)\big),\qquad y = \mathrm{Rot}(-g)\thinspace z .$$

$P$ is the inverse of the map $(a, b) \mapsto$ spot for shaft angles $(0, a, b)$, on the sheet that contains the outer section. `pair_zone.py` proves that this map has no critical point over the convex region $D = \lbrace|y| \le 4.7\rbrace \cap \lbrace|y - (4.924, 0)| \le 7.8\rbrace \cap \lbrace y_1 \le 3.5\rbrace$, so over $D$ it is a covering and $P$ is a smooth single-valued inverse there. The spot is exactly the target in this zone.

**Reference.** $G(z) = \theta + c(r)$ is the angle of shaft 1 on the outer section, where $c(r) = \tau(r) - \beta(\tau(r))$ and $\tau(r) = Y^{-1}(R - r)$. Below $r = 3.4$ mm $c$ is continued affinely.

**Raw director.** It moves at the rate $\Omega_r = 0.18$ rad/s toward $G$ along its current direction. It reverses when the remaining angle in that direction exceeds $\pi + 0.3$. Once it has caught up it follows $G$, at rate at most $\Omega_r$. It is a continuous real function with Lipschitz constant $\Omega_r$.

**Director.** $g$ is the average of the raw director over the last 1.5 s (constant before the start). So $|\dot g| \le \Omega_r$, $|\ddot g| \le 2\Omega_r/1.5$ and $g$ is within $\Omega_r \cdot 1.5/2$ of the raw director.

**Envelope.** Let $C_1 \ge |c'|$ and $r_a = (\Omega_r^2/V^2 - C_1^2)^{-1/2}$. Define $E = \pi + 0.3$ on $[0, r_a]$ and $E' = -\big(\sqrt{\Omega_r^2/V^2 - r^{-2}} - C_1\big)$ beyond, cut off at zero. Then the remaining angle of the raw director never exceeds $E(r(t))$.

*Proof.* While the remaining angle $\rho$ is positive, $\dot\rho \le |\dot G| - \Omega_r$ and $|\dot G| \le |v_t|/r + C_1|v_r|$. Along the path $\frac{d}{dt}E(r) \ge -|E'||v_r|$. So where $\rho = E(r) > 0$ and $r > r_a$,

$$\frac{d}{dt}\big(\rho - E(r)\big) \le \frac{|v_t|}{r} + (C_1 + |E'|)|v_r| - \Omega_r \le V\sqrt{r^{-2} + (C_1 + |E'|)^2} - \Omega_r = 0 .$$

A reversal only lowers $\rho$. For $r \le r_a$ the bound is the trivial one. At the start $\rho = 0$. $\square$

With $V = 0.11$ the bound gives $r_a < 0.62$ mm and $E = 0$ from radius 3.3 mm on: the raw director is locked onto $G$ whenever the target is beyond 3.3 mm.

So in the frame of shaft 1 the target sits at radius $r$ and at an angle within $E(r) + 0.135$ rad of the direction $-c(r)$. For each 0.1 mm band of radius the checker selects every cell of the two-shaft cover that can meet that sector, proves the sector lies inside $D$, and bounds

$$|\dot q_j| \le |\nabla P_j|V + |Q_g|\thinspace|\dot g|,\qquad |\ddot q_j| \le |\nabla P_j|A + |Q_g|\thinspace|\ddot g| + \Vert\nabla^2P_j\Vert V^2 + 2|Q_{zg}|V|\dot g| + |Q_{gg}|\dot g^2 ,$$

where $Q_j(z, g) = g + P_j(\mathrm{Rot}(-g)z)$ and, with $J$ the quarter turn,

$$Q_g = 1 - \nabla P_j\cdot Jy,\qquad Q_{zg} = -\nabla^2P_j\thinspace Jy + J\nabla P_j,\qquad Q_{gg} = (Jy)^{\top}\nabla^2P_j\thinspace Jy - \nabla P_j\cdot y .$$

These are the exact first and second time derivatives of $q_j$, term by term. The worst band is 2.0 to 2.1 mm, where the director can still be 1.9 rad from its reference: rate at most 0.3915 rad/s, acceleration at most 0.958 rad/s². The two-shaft cover has 5712 cells on the director sheet.

### Taper

Between 3.95 and 4.5 mm the director is blended onto the reference, $g_c = g + \chi(r)(G - g)$ with the cubic step $\chi$. The whole averaging window is locked there, so $|G - g| \le 0.0245$ rad, and $|\dot g_c|$, $|\ddot g_c|$ are bounded by the product rule. The shafts are $Q(z, g_c)$ and the same derivative bounds apply: rate at most 0.071 rad/s, acceleration at most 0.697 rad/s². At 4.5 mm $g_c = G$ and $Q(z, G(z))$ is the outer section, because the outer section lies on the sheet of $P$. Since $\chi' = 0$ at both ends, shaft angles and rates are continuous across both joins, and accelerations are bounded almost everywhere, also under repeated crossings.

### Start

At the start the raw director and its past are set to $G(z_0)$, so every shaft starts at rest and the envelope starts at zero. For a target starting on the axis any director angle may be used.

## Checks that are not proofs

- `leaf_checks.py` compares the certified two-shaft cell bounds with floating point finite differences at random points: 4000 quantities, none above its bound, median ratio 0.75 on the coarse cover.
- The three derivative formulas for $Q$ were also compared with direct differencing of the composite map (agreement to $2\times10^{-7}$).
- `sim_check.py` drives the floating point reference implementation `controller.py` with admissible targets (tours over the field, rest to rest runs at the rim with slides, and a target that circles the axis faster than the director and breaks away when the director is worst aligned). Observed rates, accelerations and errors stay below the certified bounds in every zone.

## What limits each bound, and what is open

- The floor is set by the director zone (rate bound 0.3915 of 0.4). In floating point the same design reads about 0.12 mm/s, so finer cells would add little. The rim map alone has room to about 0.2 mm/s in floating point. A faster floor needs a better way to bring the director back after the target has circled the axis.
- The ceiling uses only the rate and acceleration caps of shaft 1 and the shape of its reachable set. It ignores the conditioning of the other two shafts near that set's edge.
- A coarse numerical solve of a one-coordinate rim game was inconclusive and is not used.
- The exact value of V*, and a controller that reaches it, remain open.

## Reproduce

Run from the repository root. All scripts are single threaded.

~~~powershell
python -B research/full18/tracking_boundary_2026_11_22/escape_upper.py
python -B research/full18/tracking_boundary_2026_11_22/whole_field.py
python -B research/full18/tracking_boundary_2026_11_22/leaf_checks.py
python -B research/full18/tracking_boundary_2026_11_22/sim_check.py
~~~

`whole_field.py` takes about four minutes and writes `whole_field_report.json`. The folder `scratch/` holds the floating point design studies used to choose constants; nothing in it is part of a proof.
