# Global motor bounds for two and three equal planar wedges

Let the optical map be $F(q)=a\sum_j(\cos q_j,\sin q_j)$. The kick length $a>0$ is the same for each shaft and in both instruments. The target stays in the **closed** centered disk of radius $R\le2a$. Each shaft can turn continuously with $|\dot q_j|\le\Omega$. Tolerance here is Euclidean screen distance. The results apply when the usable aperture admits the configurations of the construction. This is the equal-kick paraxial model. The exact refracting interfaces, stop and wavelength need their own calculation.

An acquired start permits the controller to set the initial angles using the initial target position. Results identified as **every acquired configuration** allow an adversary to choose those angles subject to $F(q(0))=z(0)$. The controller sees target history through the present. An instantaneous velocity input means the almost-everywhere derivative of an absolutely continuous target, available from left differences almost everywhere. For bounded-acceleration results we specify rest or compatible initial velocities. Guarantees hold for infinite time.

## The pair obstruction

Use a target circle of radius $\epsilon< r\le R$. Its speed and acceleration are $r\omega$ and $r\omega^2$. A beam within $\epsilon< r$ has a continuous argument differing from that of the target by less than a quarter turn, since their scalar product stays positive. A nonzero pair output has each shaft less than a quarter turn from its argument, since $u_j\cdot(u_1+u_2)=1+u_1\cdot u_2>0$. Each shaft must therefore accrue mean rotation $\omega$ for indefinitely many cycles. This gives the upper bound $V_2\le\epsilon\Omega$ if $R>\epsilon$ and the allowed target acceleration satisfies $B>\epsilon\Omega^2$ (or has no cap). For each $V>\epsilon\Omega$, choose $r$ just above $\epsilon$ and $\omega$ just above $\Omega$. Strict slack allows a smooth ramp from rest along the circle before sustained circulation. In particular $V_2=0$ for exact tracking on every nonempty centered disk for any $B,\Omega>0$. This obstruction permits free choice of initial angles and even preview.

## Sharp triple theorem inside one kick

For $0< R< a$ and pure motor rate caps, the exact isotropic speed guaranteed **from every acquired configuration** is

$$
V_{3,\mathrm{all}}=a\Omega\sqrt{4-(1+R/a)^2}.
$$

The derivative columns are $a t_j$, where $t_j$ is the unit normal to rotor $j$. Their allowed velocity sums form a centrally symmetric polygon. Each edge is parallel to some $t_j$ because it is the vector sum of three line segments. Its centered inscribed radius is the smallest support in one of the perpendicular directions. Dividing by $a\Omega$ gives $\min_j\sum_{i\ne j}|\sin(q_i-q_j)|$.

Put $r=R/a$. Rotate a tested shaft to direction 1 in the complex plane and let the other two sum to $w=s e^{i\phi}$. Then $1-r\le s\le1+r$, $|1+w|\le r$, and their individual directions are $\phi\pm\arccos(s/2)$. The sum of their absolute transverse components is at least $\sqrt{4-s^2}|\cos\phi|$. The disk condition implies $|\cos\phi|\ge(1+s^2-r^2)/(2s)$. Squaring the desired bound and writing $x=s^2$ reduces it to the nonnegative expression

$$
(4-x)(x+1-r^2)^2-4x[4-(1+r)^2]
=((1+r)^2-x)[x^2+(4-x)(1-r)^2].
$$

The configuration $w=-(1+r)$ attains equality. The limiting velocity points radially inward from the edge of the field, so a path starting there can demand that direction. A speed beyond the bound is impossible even if the shaft rates jump at the initial instant. Bounded difference quotients must have a subsequence in the allowed motor cube, and differentiability of the optical map forces its image to equal the demanded initial velocity. The sharp upper bound uses immediate allowable target velocity under a pure rate cap.

For sufficiency, write $J\dot q=\dot z$. All solutions take the form $b+sk$, where $b$ is any particular inverse and $k$ consists of the signed two-by-two minors of $J$. On this entire compact preimage no two shafts are parallel or antiparallel: equal unit vectors give resultant at least one kick, and opposite ones leave precisely one kick. Every component of $k$ is therefore bounded away from zero. Intersect the three scalar intervals imposed by the rate cube and take their common midpoint. The preceding polygon inequality ensures it exists. This rate field is measurable in time and locally Lipschitz in the current angles, uniformly for bounded target velocities. Extending the midpoint formula a little outside the disk gives a local differential-equation solution. The chain rule keeps $F(q(t))=z(t)$, so the solution stays in the compact regular preimage and continues indefinitely. This supplies one causal policy for all target paths. The formula in [planar_tracking.py](planar_tracking.py) implements the rate choice.

For $a\le R\le2a$, the every-configuration speed at zero tolerance equals zero. Two forward shafts and one backward shaft produce radius $a$ and a rank-one derivative. An inward radial departure from this configuration is impossible at positive initial speed. The **chosen** initial configuration and a controller with memory allow a strictly positive guarantee throughout this larger field.

## A causal triple policy on the entire common disk

Normalize position by $a$, write $r=|z/a|$, and put $v=V/a$. Pick one shaft as a director, with angle $\psi$. The two remaining shafts solve for $w=z/a-e^{i\psi}$ by $q_{2,3}=\arg w\pm\arccos(|w|/2)$. A regular residual is sufficient for both shafts to follow continuously.

* In the inner state hold the director fixed. On reaching $r=1/4$ outward, select the closer of the two angles $\theta+\sigma\pi/3$, where $\theta=\arg z$ and $\sigma=\pm1$. Let $\delta$ be the signed difference between the held angle and this choice, reduced modulo a turn. The larger gap between the two choices is $4\pi/3$, so $|\delta|\le2\pi/3$.
* In the active state use the continuous angle $\psi=\theta+\sigma\pi/3+(1-\lambda)\delta$, with $\lambda=\max(0,\min(1,4r-1))$. On reaching $r=1/5$ inward, enter the inner state and hold the current director angle. The separated entry and exit thresholds give a positive minimum interval between successive switches for a given positive speed bound.
* At acquisition use any held angle when $r<1/4$. Otherwise initialize the active rule with $\delta=0$.

For $r\le1/2$, every director gives $1/2\le|w|\le3/2$. For $1/2\le r\le2$ the active rule has locked to $\theta+\sigma\pi/3$, giving $|w|^2=r^2-r+1\in[3/4,3]$. Thus the accumulated motion can never lead to a singular residual. When $\lambda$ is changing, $|\dot\psi|\le(4+8\pi/3)v$. When active with $r<1/4$, the bound is $5v$. The two others have exact inverse-gradient norm $2/(s\sqrt{4-s^2})\le8/\sqrt{15}$ on $1/2\le s=|w|\le\sqrt3$. Consequently

$$
\max_j|\dot q_j|\le L v,qquad L=\frac{8}{\sqrt{15}}(5+8\pi/3)<27.64.
$$

This establishes $V_3\ge a\Omega/L$ for exact tracking of every absolutely continuous path throughout the full closed disk $R=2a$. At positive $\epsilon$, the same policy still satisfies the tolerance. When the pair circle bound applies, $V_3/V_2\ge a/(L\epsilon)$ if $V_2>0$. This lower bound on the advantage and the inner-disk every-initial-state equality have different quantifiers.

There is a topological reason to retain memory. If $a< R\le2a$, a continuous single-valued exact triple inverse on the whole disk would make each shaft's winding around the outer boundary zero, because its phase extends over the disk. No shaft there can point opposite the output: the two remaining kicks can supply at most $2a$, so the resulting radius would be at most $a$. Each shaft must therefore have winding one along that boundary. The contradiction excludes a global continuous position-only inverse. Our policy uses the past and the chosen initial configuration.

## Acceleration limits for the same full disk

For any $\epsilon>0$, use the preceding Lipschitz lift with initial phases extended constantly into the past. Command the trailing time average of the **unwrapped shaft angles** over a window of length $\tau$. The motor speed stays within $Lv$ and the motor acceleration within $2Lv/\tau$ almost everywhere. The angular error per shaft is at most $Lv\tau/2$; the Euclidean spot error is at most the sum of the three kick chord lengths and hence at most $3aLv\tau/2$. The smoothed commands start acquired and at rest. Choosing $\tau=2Lv/\Lambda$ proves the positive speed bound

$$
V_3\ \ge\ \frac aL\min\negthinspace\left(\Omega,\sqrt{\frac{\epsilon\Lambda}{3a}}\right)
$$

with motor acceleration cap $\Lambda$, even for a speed-bounded target with no specified acceleration cap. For $v=0$ constant phases suffice. The comparison assumes the optical aperture admits the smoothed angle histories too.

**Exact tracking with a target acceleration cap.** Let the target velocity be Lipschitz with $|(z/a)'|\le v$ and $|(z/a)''|\le b=B/a$. Extend the reference director $\psi$ constantly into the past at acquisition and average its unwrapped angle over a trailing window of length $1/(4Kv)$, where $K=4+8\pi/3$. This changes its direction by at most $1/8$ radian, keeps its speed at most $Kv$, and bounds its acceleration by $8K^2v^2$. Now obtain the other two shafts from the **exact current target** and the smoothed director. Their new residual satisfies $3/8\le |w|\le\sqrt3+1/8$. In particular both inverse branches are regular everywhere. The remaining shafts start at rest if the target does.

On this enlarged annulus the inverse-gradient norms are at most $2.72$ and the inverse Hessian norms at most $12$. Indeed the angle Hessian has norm $1/s^2$ and the radial half-angle Hessian has norm $\max(1/(s\sqrt{4-s^2}),s/(4-s^2)^{3/2})$. In addition, $|w'|\le(1+K)v$ and $|w''|\le b+9K^2v^2$. The bounds $K<12.38$, $2.72(1+K)<37$ and $2.72\cdot9K^2+12(1+K)^2<5950$ prove that

$$
37v\le\Omega,\qquad 3b+5950v^2\le\Lambda
$$

suffice for **zero pointing error** on the entire common disk. This result and the tolerance-based averaging certificate are alternative sufficient conditions. Optimal speed with bounded motor acceleration remains open.
