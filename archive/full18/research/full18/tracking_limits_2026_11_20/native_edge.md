# Tracking on the closed native three-wedge field

On the centered, axial, three-wedge bench the true outer radius is **13.761252593… mm**. Under a 0.01 mm Euclidean spot tolerance and shaft limits of 0.4 rad/s and 1 rad/s², a causal policy tracks **every path in that closed disk at 0.007 mm/s from an exact initial hit with all shafts at rest**. If the initial hit may use the same spot tolerance as the rest of the path, the guarantee rises to **0.03071626 mm/s**. Both rates apply at any duration, include the outermost circle and permit every target acceleration up to the benchmark 1 mm/s². The proofs only use the target speed bound. Acquisition permits choosing the initial orientation of each shaft. These are certified lower bounds on the optimal rates. The underlying optical constants, six aperture tests and centered-ray assumptions are recorded in [optical_theory.md](optical_theory.md).

## Continuing the inverse to alignment

The [inner policy](extension.md) joins a central inverse to an annular inverse with shape angles $(0,\phi_2-s,\phi_3+s)$ and common rotation. Its last configuration, at $s=1.2$, has angles $(0,a,b)$. Put $d=a+b$. The interval constants satisfy $a>0$, $b<0$, $d>0$, $a+2b<0$, and $a-b<\pi$. Continue the shape using

$$
q_1=0,\qquad q_2=a(1-t),\qquad q_3=(1-t)(b+dt),\qquad 0\le t\le1.
$$

The first positive gap $q_2$ decreases, the negative $q_3$ increases to zero, and $q_2-q_3$ decreases from $a-b$ to zero. For example $q_3'=a-2dt\ge a-2d=-a-2b>0$. The cosine of each gap therefore increases strictly before $t=1$. The [Gram-cube certificate](radial_optics.md) proves a positive partial derivative of squared spot radius in each cosine. Consequently $r(t)$ increases strictly up to alignment, at which it attains the true native maximum $R$. Writing $\beta(t)$ for the bearing of the unrotated optical output, the shafts $\theta+q_j(t)-\beta(t)$ produce the point of radius $r(t)$ and bearing $\theta$.

At $t=0$ the angle velocities are $(0,-a,a)$, precisely $a$ times the incoming shape velocities. Since the incoming radial velocity is positive, the angles and their radial derivatives agree at this join. This also holds for the compensated bearings. The resulting inverse is $C^{1,1}$ in local planar coordinates on compact annuli short of alignment. Its velocity is continuous at the join, with an almost-everywhere acceleration bound for paths crossing the join arbitrarily often.

Write $r_\ast=r(0.964)$. The interval proof gives $r_\ast>13.756415$ mm and $r_\ast>R-0.005$ mm. It validates $r'(t)>0$, a positive horizontal output coordinate, and the aperture checks on the **whole interval** $0\le t\le0.964$. For each compensated angle put $f_j(r)=q_j(t(r))-\beta(t(r))$. The screen gradient norm is bounded by $\sqrt{f_j'^2+1/r^2}$. The Hessian norm is bounded by $r^{-2}+\max(|f_j''|,|f_j'|/r)$, using the polar Hessian for $\theta$ and the radial/tangential eigenvalues for $f_j$. Outward interval differentiation gives edge bounds 3.473668 rad/mm and 365.162240 rad/mm². All optical subdivisions enclose their intervening orientations.

## Initialization within the requested tolerance

Use $e=0.01$ mm, $d_0=e/2$, a certified upper bound $M\ge R$, and $\lambda=1-d_0/M$. The contracted target $\lambda y$ always lies inside $r_\ast$ and loses at most $d_0$ in spot position. Follow its uniform trailing average over time $\tau=e/V$, taking the past target constant before the initial time. The filter adds at most $V\tau/2=e/2$ to spot error, yields speed at most $V$ and acceleration at most $2V/\tau=2V^2/e$, and starts with zero velocity. Convexity keeps its entire path in the trimmed disk.

Let $L,A,C$ be the maxima of the corresponding inner and outer bounds, so each shaft obeys $|\dot q|\le LV$ and $|\ddot q|\le A B_{\rm eff}+C V^2$. The inner coefficients include the time-dependent orientation choice. The outer gradient contributes to both $L$ and $A$, and its Hessian contributes to $C$. The rational bounds verify $LV\le0.4$ and $(2A/e+C)V^2\le1$ at $V=0.03071626$ mm/s. This construction starts at $\lambda y(0)$ with shafts at rest.

## Exact initial hit, including the aligned rim

Starting exactly at $y_0=y(0)$, move along its fixed bearing to $\lambda y_0$ over $T=2/3$ s. For $y_0=0$ simply hold the initial posture. On a nonzero ray select one of the following parameterizations. The choice also identifies the initial posture for the delayed controller.

1. If $|\lambda y_0|\le2$ mm, select the first shaft angle required at $\lambda y_0$ by the inner controller with constant prehistory. Hold it through acquisition and use the same central inverse sheet along the radial segment. That sheet extends over a 2.5 mm disk by the regular covering certificate. The segment stays within 2.005 mm. Proper covering over the larger disk extends the chosen inner sheet uniquely.
2. If $|\lambda y_0|>2$ mm and $|y_0|\le r_\ast$, interpolate the radius using the regular annular inverse, across the joined optical curves if necessary. Both endpoints belong to its domain. The fully locked director at the contraction endpoint is the one required by the delayed controller.
3. If $|y_0|>r_\ast$, interpolate the original **shape parameter** $t$ between the exact two inverse images of these radii. Strict monotonicity supplies them even at $|y_0|=R$, where $t=1$. An endpoint comparison verifies $r(0.94)< r_\ast-d_0$. Thus both parameters belong to $[0.94,1]$, a span of at most 0.06. Common rotation keeps the physical spot on the fixed ray. The interval proof checks the positive horizontal coordinate, all apertures and bounded first and second derivatives of $q_j(t)-\beta(t)$ up to $t=1$. This step avoids dividing by the vanishing radial derivative at alignment.

In each branch interpolate its chosen scalar with $H(u)=3u^2-2u^3$, $u=\text{time}/T$. It stays between the endpoints, starts and ends at rest, and satisfies $|H'|\le3/2$, $|H''|\le6$. If $D$ bounds the scalar displacement and $P_1,P_2$ bound the motor phase derivatives along it, the resulting shaft speed and acceleration are bounded by $3P_1D/(2T)$ and $(6P_1D+9P_2D^2/4)/T^2$. Taking $D\le0.005$ mm in the regular radial coordinates or $D\le0.06$ in the rim coordinate gives at most **0.125582 rad/s** and **0.756510 rad/s²**. During acquisition the spot departs from $y_0$ by at most $d_0$, so the error to the moving target stays below $d_0+VT$.

At time $T$, start the policy at $\lambda y_0$, on the same shaft posture and at rest, with reference $\lambda y(\text{time}-T)$ extended constantly into its initial past. The delay spends at most $VT$ of tracking error. Assign the remaining $b=e-d_0-VT$ to a uniform trailing average of length $2b/V$. Its acceleration is at most $V^2/b$. For $V=0.007$ mm/s, $b=1/3000$ mm. The exact rational checks give $LV\le0.4$ and $(A/b+C)V^2\le1$. This is a single causal, indefinitely repeatable tracking guarantee from exact acquisition for every initial spot and every admissible target, including tangential travel along the outer circle.

Reproduce the optical and motor certificates and the seam checks from the repository root.

```powershell
python -S -B research/full18/tracking_limits_2026_11_20/native_edge.py
python -S -B research/full18/tracking_limits_2026_11_20/native_edge_checks.py
```
