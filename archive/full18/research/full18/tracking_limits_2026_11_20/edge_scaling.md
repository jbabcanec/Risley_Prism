# Sharp tolerance exponent at the native three-prism rim

Fix the calibrated axial three-wedge instrument and the **entire closed disk of its own static radius** $R=13.761252\ldots$ mm. Let $V_{\rm rim}^\ast(\epsilon)$ be its greatest guaranteed target speed, with fixed positive shaft rate, shaft acceleration and target acceleration caps $\Omega,\Gamma,B$. The target starts at rest, remains in that disk, and the shafts start at rest. Initial poses can use the initial target position. With Euclidean tracking tolerance, as $\epsilon\downarrow0$ there exist instrument-dependent constants $0< c< C<\infty$ such that

$$
c\epsilon^{3/4}\ \le\ V_{\rm rim}^\ast(\epsilon)\ \le\ C\epsilon^{3/4}.
$$

The same exponent holds for coordinatewise tolerance by norm equivalence. The lower bound permits an exact initial beam hit. The upper bound permits any initial hit within tolerance and even preview. These statements are about the *static outer rim of this design*. The 9.9 mm interior field has a positive exact-tracking speed at $\epsilon=0$. The exponent gives the asymptotic order. A numerical bound at a given tolerance requires constants. Length and time units are fixed in the estimates below. [Static radius and derivatives](radial_optics.md) · [Interior disk policy](extension_exact.md) · [Native edge trajectory and physical guards](native_edge.py)

## Why any controller faces this limit

Write $F(q)$ for the two-coordinate optical output on the three-angle torus. Its smoothness and uniform physical guards give a finite global Hessian bound $H>0$ on the nonnegative squared-radius deficit $E(q)=R^2-|F(q)|^2$. Use the ordinary periodic lift to Euclidean angle coordinates. Taylor's upper bound at $q-\nabla E(q)/H$ gives $|\nabla E|^2\le2HE$. Applying this to $\sqrt{E+\delta}$ and taking $\delta\downarrow0$ shows that $\sqrt E$ is globally $\sqrt{H/2}$-Lipschitz, including at aligned configurations.

Start the target at the positive rim. Any allowed initial pose has $E(q(0))\le2R\epsilon$ for sufficiently small $\epsilon$. From motor rest, $|q(t)-q(0)|_2\le\sqrt3\thinspace\Gamma t^2/2$. Consequently, at $t=\epsilon^{1/4}$,

$$
R-|F(q(t))|\le \frac{E(q(t))}{R}
\le \frac{1}{R}\left(\sqrt{2R}+\Gamma\sqrt{3H/8}\right)^2\epsilon = K\epsilon .
$$

Tracking to tolerance requires the target's radial depth to be at most $(K+1)\epsilon$ at that time. A target can accelerate straight inward from rest with acceleration $B$ until it reaches $v=M\epsilon^{3/4}$ and then coast. Since $v/B< t$ for all sufficiently small $\epsilon$, its displacement at $t$ is $v t-v^2/(2B)=M\epsilon-O(\epsilon^{3/2})$. Choose any fixed $M>K+1$. The target can brake and remain inside the disk after this excursion. Any requested speed at least $M\epsilon^{3/4}$ therefore fails on an admissible motion. At zero tolerance the same rest-at-rim argument gives $O(t^4)$ available radial displacement against an allowed $B t^2/2$ departure.

## A matching construction for all target histories

Use the native outer arc with first shaft parked, parameter $s\in[0,1]$, and aligned pose at $s=1$. Write its two other relative angles as $A(1-s)$ and $(1-s)(b+(A+b)s)$ as in the native-edge certificate. They approach zero from opposite sides. The first decreases strictly and the second increases strictly: its derivative $A-2(A+b)s$ is positive at both endpoints, and $A+b>0$. All three absolute angle differences are strictly decreasing through the interior, smaller than $\pi$. Write $r(s)=|F(q(s))|$. The squared radius is a smooth function of the three pairwise cosines, with every partial derivative uniformly positive on the enlarged Gram cube. The contribution of the first moving shaft alone to $(r^2)'$ is bounded below by a positive constant times $A\sin(A(1-s))$, hence by a positive constant times $1-s$. Every cosine derivative is $O(1-s)$ since its angular difference vanishes linearly. The radial coordinate on this arc stays positive. Thus

$$
c_1(1-s)\le r'(s)\le c_2(1-s),\qquad
R-r(s)\asymp (1-s)^2 .
$$

The radius, beam bearing and shaft angles have bounded derivatives through second order in $s$ right up to alignment. Steer to a general target by common rotation through target bearing minus the arc's beam bearing. On the disk trimmed inward by $d$, the outer radial inverse and its angular part therefore have first derivatives $O(d^{-1/2})$ and second derivatives $O(d^{-3/2})$ with respect to target position. This uses $(r^{-1})'=1/r'$ and $(r^{-1})''=-r''/(r')^3$, with outer radii bounded away from zero. Interior and handoff bounds stay finite. At the inner end of the edge arc its angular tangent is proportional, with a positive factor, to that of the previous annular chart, giving matching first radial derivatives and bounded piecewise second derivatives.

Set $d=\epsilon/4$. Shrink the true target uniformly by $\lambda=1-d/R$ about the disk center, and average the result over a trailing window $\tau$ of order $\epsilon/V$, with constant initial prehistory. Convexity gives a path in the trimmed disk, speed at most $V$, acceleration at most $2V/\tau=O(V^2/\epsilon)$, and lag error at most $V\tau/2$. The interior policy and the attached radial inverse now require at most $O(V/\sqrt{\epsilon})$ shaft speed and $O(V^2/\epsilon^{3/2})$ shaft acceleration. Taking $V=c\epsilon^{3/4}$ with a sufficiently small positive constant $c$ meets both motor limits. All guards and apertures are inherited from the certified optical sheets. Choosing $\tau=\epsilon/(2V)$ spends at most $\epsilon/4$ on the average.

**Exact initial acquisition.** At rest first move from the true initial spot $z_0$ to $\lambda z_0$ along the same ray. For starts near the rim, move inward in the original angle-curve parameter with a cubic smoothstep, holding the output bearing fixed. If the initial and final arc parameters are $s_0\ge s_1$, integration of $r'(s)\ge c_1(1-s)$ gives $d\ge r(s_0)-r(s_1)\ge(c_1/2)(s_0-s_1)^2$. Hence the required parameter displacement is $O(\sqrt\epsilon)$ uniformly, including an exactly aligned start. The angle derivatives in that parameter are bounded. A rest-to-rest stroke over $T=D\epsilon^{1/4}$ uses $O(\epsilon^{1/4}/D)$ shaft speed and $O(1/D^2)$ acceleration, so a fixed sufficiently large $D$ suffices. For starts a fixed distance inside the rim, the radial stroke at constant target bearing uses bounded first and second angular derivatives and only $O(\epsilon)$ radial travel. At small radii keep the initial director fixed during this stroke; it can be chosen to equal the desired tracker's starting director at $\lambda z_0$. Its parked inverse is regular there. For other interior radii use the stationary initialization convention along that ray, including the matching branch joins. At $z_0=0$ the stroke is unnecessary.

During this initial motion the beam stays within $d+VT$ of the true target. Follow the trimmed, averaged target with an additional fixed delay $T$ thereafter, initialized at the identical pose and with constant prehistory. The total error is at most $d+VT+V\tau/2$. With the above choices $VT=cD\epsilon$; taking $cD\le1/2$ suffices for all future times. No constant in this construction depends on a selected target trajectory. The initial preparation is essential when demanding an exact initial hit of an unknown inward motion.
