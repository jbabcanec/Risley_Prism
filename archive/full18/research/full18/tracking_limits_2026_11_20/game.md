# Tolerance, winding and causal tracking

Fix one instrument. Let $F(q)$ be its output in a transverse coordinate plane at motor angles $q$, in radians. The allowed field is a closed disk about its origin of radius $R$. Each motor obeys $|\dot q_j|\le\Omega$ and $|\ddot q_j|\le B$. The target $x(t)$ stays in the field, starts from rest, and has Euclidean speed at most $V$ and acceleration at most $A$. Accelerations may be bounded almost everywhere. Positions and velocities are continuous. The admissible state also requires transmission, forward traversal and aperture clearance. These statements are about continuously actuated tracking.

At acquisition the controller may observe the starting target point and initialize a permitted motor configuration at rest. The guarantee means one causal rule works for every admissible subsequent target path for all $t\ge0$. Its output must stay in the prescribed error tube at every time. An adversarial path violating every possible motor motion is consequently a disproof even with perfect preview. Speed parameters above $\sqrt{2AR}$ describe the same target class. In fact, if the current speed is $s>0$, project the displacement over the time interval from $t-s/A$ to $t+s/A$ onto the current heading. Throughout that interval projected velocity is at least $s-A|t'-t|$, and $t\ge s/A$ because the target started at rest. The displacement is at least $s^2/A$ and at most the diameter $2R$. Rest-to-rest acceleration and braking along a diameter attain the bound. For $A=0$, the target stays still.

## Two-rotor obstruction for the exact axially symmetric optical map

Assume fixed axial launch, centered geometry, and an output in a plane on which a common instrument rotation acts by ordinary rotation. A centered screen coordinate and transverse angular direction are two different such outputs, with different physical units. The exact vector refraction and ray/plane intersections commute with this rotation. In complex notation,

$$
F(q_1,q_2)=e^{iq_1}h(q_2-q_1),\qquad h(d)=F(0,d).
$$

Use a continuous optical map over the relative angles under consideration. A global continuous extension before aperture clipping suffices. Let $H=\max_d|h(d)|$, or use any certified lower bound on this maximum below. This structure holds for unrestricted wedge strengths and axial separations. A tilted or decentered source requires its own symmetry analysis.

**Winding obstruction.** Suppose a periodic target loop avoids the closed error set about the origin, winds once about the origin in time $P$, and every point in its error tube satisfies $0<|y|< H$. Then a necessary condition for indefinite tracking is

$$
                          2\pi/P\le\Omega.
$$

The statement applies to a loop repeated after any finite entry transient. To prove it, the assumed tracking confines $d=q_2-q_1\pmod{2\pi}$ to a closed proper subset of the relative-angle circle on which $h$ stays nonzero. Compactness of the loop tube supplies uniform upper and lower radial cutoffs. After cutting the circle at an excluded relative angle, the continuous motion $d(t)$ lies in a single compact interval component. On that component a continuous real argument of $h$ exists and is bounded. The output angle accumulated in time $T$ therefore equals $q_1(T)-q_1(0)+O(1)$. The segment from a target position to any allowed output there stays away from the origin, since the error set is a convex disk or square. The target and output arguments then differ by a bounded amount. Divide by $T$ and let $T\to\infty$. A static hole or aperture clipping can make tracking impossible even earlier. For the equal planar pair, the same bound follows directly from $F=2k\cos((q_1-q_2)/2)e^{i(q_1+q_2)/2}$ whenever the output stays nonzero, without the exterior cutoff.

With Euclidean error tolerance $e$, choose a circle of radius $r>e$ with $r\le R$ and $r+e< H$. A counterexample exists whenever $V>r\Omega$ and $A>r\Omega^2$. Pick an angular rate strictly between $\Omega$ and both $V/r$ and $\sqrt{A/r}$. Ramp up along this circle from rest, keeping the tangential acceleration small enough that its vector sum with the normal acceleration remains within $A$. Then continue at the selected rate indefinitely. Taking $r\downarrow e$ gives

$$
 V_2^\ast\le e\Omega\quad \text{if } R>e,\ H>2e,\ A>e\Omega^2.
$$

At $e=0$ this forces a zero whole-field two-rotor speed for every $A>0$ under the symmetry and disk hypotheses. With coordinate-wise tolerance $\epsilon$, the circular proof works with $e=\sqrt2\thinspace\epsilon$. If the aperture already excludes a target point by more than the specified tolerance, even a static guarantee fails there.

**Sharper bound for coordinate-wise tolerance.** Consider the outer parallel curve of the square $[-\epsilon,\epsilon]^2$ at Euclidean distance $b>0$. Four straight sides each have length $2\epsilon$, with four quarter circles of radius $b$ joining them tangentially. Its perimeter is $8\epsilon+2\pi b$ and its maximum radius is $\sqrt2\epsilon+b$. For a tour at speed $s\le V$, the following conditions are sufficient for an obstruction:

$$
 \sqrt2\epsilon+b\le R,\quad 2\sqrt2\epsilon+b< H,\quad
 s^2/b< A,\quad s>\Omega(4\epsilon/\pi+b).
$$

The target stays strictly outside the square, the entire error tube avoids zero, and its winding exceeds the motor cap. The strict acceleration inequality allows the same gradual start from rest. For $A>16\epsilon\Omega^2/\pi$, the smaller root of $s=4\epsilon\Omega/\pi+\Omega s^2/A$ is an upper bound on the universal speed if the field and $H$ have room for loops with $b\downarrow s^2/A$ and $s$ slightly above that root. In the acceleration-unlimited limit its value is $4\epsilon\Omega/\pi$, under the strict field-room conditions. This constant is the strongest perimeter-only obstruction of this form for a simple loop separating the square from infinity. The convex hull of any such loop contains the square and its perimeter is at least $8\epsilon$. The rounded-square construction approaches that perimeter. It does not assert optimality among controllers or all adversarial motions.

For the matched example with field radius $0.50$ mm, $\epsilon=0.01$ mm per coordinate, $\Omega=0.4$ rad/s and $A=1$ mm/s², choose $b=27/10^6$ mm. The outer parallel curve is already strictly outside the error square along each side and at each rounded corner. Its threshold is

$$
s_0=0.4\left(4(0.01)/\pi+0.000027\right)<0.00510376\ {\rm mm/s}.
$$

Here $s_0^2/b<0.965$ mm/s². For **any** proposed $V>s_0$, choose $s>s_0$ sufficiently close that $s< V$ and the acceleration constraint stays strict. There is then a gradual ramp from rest and an obstructing tour. The field has ample room, and any pair covering even the static field satisfies $H\ge0.50-\sqrt2(0.01)$ mm. The pair maximum is therefore at most $s_0$. The limit root above gives about $0.005103376$ mm/s with a varying corner radius. For a Euclidean $0.01$ mm tube, the circular upper bound is exactly $0.004$ mm/s. A construction verifying all paths up to speed $1$ mm/s in this field reaches the kinematic saturation $\sqrt{2AR}=1$ mm/s and exceeds these pair upper limits by factors of at least $195$ and $250$, respectively. These are inequalities and do not determine the pair's best positive-tolerance speed.

**Uniform calibration perturbation.** Suppose measured or enclosed optics differ by at most $\eta$ (in the chosen error norm, at all admitted motor phases) from $c+e^{iq_1}h(q_2-q_1)$ for a fixed offset $c$. Any guaranteed tracking policy for the perturbed instrument at tolerance $\epsilon$ supplies a policy for that reference output at tolerance $\epsilon+\eta$ on the same motor paths. Apply the winding obstruction with this inflated tolerance to any qualifying loop about $c$ in the usable field. This extension needs a verified uniform calibration bound and sufficient field around $c$. Large intentional offsets can move the singular region entirely outside the requested field.

## Whole-instrument upper bound for the stock triple on a larger field

A third wedge can remove the small-radius winding obstruction while a separate one survives at larger radii. Fix the first rotor east by common rotational symmetry. Enclose both components of each other unit orientation independently in $[-1,1]$ and evaluate the coupled Snell trace once with outward arithmetic. This one box contains every physical triple orientation in the frame of rotor one. The enclosed screen $x$ coordinate is at least $-3.940068193$ mm. Every face radius squared is at most $1.253660$ mm², with transmission and forward travel checked. The admissible pose with both other rotors pointing west actually reaches the negative ray beyond $3.847232$ mm. Thus the first rotor's frame has a proven negative-ray cutoff $b_0<3.940068193$ mm. This is a property of the fixed native stock triple and its axial bench.

At any output radius greater than $b_0$, the complex screen vector relative to the first rotor avoids $(-\infty,0]$. Its principal argument stays bounded. Any continuously tracked target looping once per period $P$ with its entire allowable output tube beyond this radius therefore forces $2\pi/P\le\Omega$, by the winding proof above. This argument applies with any number of powered rotors whenever the analogous rotating-frame cutoff has been certified.

For coordinate error $\epsilon$, use the outer parallel curve of $[-\epsilon,\epsilon]^2$ at distance $b>b_0$. Every allowed output has distance at least $b$ from zero because each point on the curve is exactly $b$ from the error square. Its perimeter is $8\epsilon+2\pi b$ and maximum target radius is $\sqrt2\epsilon+b$. Whenever

$$
R>b_0+\sqrt2\epsilon,\qquad
A>\Omega^2(b_0+4\epsilon/\pi)^2/b_0,
$$

the speed guarantee of this triple is at most $\Omega(b_0+4\epsilon/\pi)$. Indeed, any larger speed cap admits a loop with $b$ slightly above $b_0$ and speed slightly above $\Omega(b+4\epsilon/\pi)$, still satisfying $s^2/b< A$ and permitting the gradual start from rest. At $\epsilon=0.01$ mm, $\Omega=0.4$ rad/s, $A=1$ mm/s², this gives **$V_3^\ast<1.581121$ mm/s** on every centered disk of radius at least 3.954211 mm, including the full native common disk when it contains this radius. The obstruction does not apply to the earlier 0.50 mm disk. Euclidean error uses a concentric circle instead and gives $V_3^\ast\le\Omega(b_0+\epsilon)$ when $R>b_0+\epsilon$ and $A>\Omega^2(b_0+\epsilon)$.

[Interval certificate, numerical controls and command-line replay](triple_upper.py)

## Positive speed even for the singular planar pair

Consider the equal thin-kick map $F=k(e^{iq_1}+e^{iq_2})$, with all phases allowed by the aperture and $R\le2k$. This is a benchmark optical model. For a point $re^{im}$, choose $q_1=m+d, q_2=m-d$ with $d=\arccos(r/(2k))$. At $r=0$ any mean angle $m$ is available.

To transfer between two points $p,z$ of the disk, rotate on the shorter arc at their smaller radius and change radius along the larger endpoint's ray. When an endpoint is zero its azimuth can be chosen as needed, allowing a preparatory zero-output rotation if the initial azimuth is already set. The entire output path belongs to both closed disks of radius $D=|p-z|$ about $p$ and $z$. For example, take $|p|\le|z|$. The arc increases its angular separation from $p$ monotonically to the endpoint-ray separation, with chord at radius $|p|$ bounded by $D$. Its distance to $z$ only decreases. On the radial segment use convexity of both disks and their inclusion of its endpoints. Reverse the path to cover the other order. The mean motor rotation is at most $\pi$, and the differential rotation at most $\pi/2$.

The rest-to-rest time for displacement $d\ge0$ under caps $\Omega,B>0$ is

$$
T(d)=
\begin{cases}
2\sqrt{d/B},& d\le\Omega^2/B,\\
d/\Omega+\Omega/B,& d>\Omega^2/B .
\end{cases}
$$

These are triangular and trapezoidal velocity profiles. Complete the two motions serially within $h=T(\pi)+T(\pi/2)$, stopping at their junction and waiting if needed. At time $ih$ observe the current target and transfer from its previous sample to this position. At $t=0$ the target is acquired at rest. Over every subsequent tick the output is within $Vh$ of the latest sample, and the target is within $Vh$ of the same sample. Thus the causal controller gives

$$
               V_2^\ast\ \ge\ \epsilon/(2h)
$$

for either Euclidean or component-wise tolerance, when guarantee speed is interpreted over meaningful target caps up to $\sqrt{2AR}$ (clip the displayed bound there if necessary). It includes the disk center and outer boundary, has bounded acceleration and requires no forecast of the target velocity. With unlimited motor acceleration it gives $\epsilon\Omega/(3\pi)$. Combined with the winding obstruction, the guaranteed positive-tolerance speed for this planar pair is of order $\epsilon$ at fixed positive $A,B,\Omega,R,k$ as $\epsilon\to0$. The constants on the two sides need not agree.

## Positive speed at every tolerance for the calibrated exact pair

The matched instrument admits a fixed choice of the final wedge slope with exact on-axis output at an opposed pose. A sign bracket for the continuous Snell map proves existence of this design parameter. The argument here assumes selection of that exact calibrated root. The derivative bounds hold throughout the enclosing slope bracket. The tracking policy uses the center-hitting design guaranteed in that bracket. [Calibration and optical derivative enclosures](tuned_pair.py)

Use the two motor angles $m+u/2,\ m+\pi-u/2$. Equivariance gives output $e^{im}H(u)$, where $H(0)=0$ and $u\in[0,U]$. Write $H=X+iY$. Suppose the closed-interval optical proof supplies

$$
|X'|\le c< a\le Y',\qquad Y(U)\ge R
$$

and aperture access throughout this region. Put $\eta=c/a$, $K=(1+\eta^2)/(1-\eta^2)$ and $J=2\eta/(1-\eta^2)$. Integration from zero gives $Y>0$ and $|X|\le\eta Y$ at every $u>0$. For $r=|H|$ we have $rr'=XX'+YY'\ge(1-\eta^2)YY'>0$. Thus each radius up to $R$ has one such $u$. Two consequences are

$$
|dH/dr|\le K,\qquad r\thinspace|d\arg H/dr|=\frac{|XY'-YX'|}{XX'+YY'}\le J .
$$

In particular for $0< r_0\le r_1$, the smaller radius times the shorter angular separation between $H(r_0)$ and $H(r_1)$ is at most $J(r_1-r_0)$, by integrating $J/r$ and using $r_0/r\le1$. Here $H(r)$ abbreviates evaluation at the corresponding $u$. Each nonzero sampled target $p$ has an anchor $(m,u)$ with $e^{im}H(u)=p$.

Between the previous sample $p$ and the just-observed sample $z$, rotate their common motor phase $m$ on the shorter arc at the smaller radius. Change $u$ at the phase belonging to the larger endpoint. Write $D=|p-z|$. A short bound follows from $|dH/dr|\le K$. For increasing radius, rotation endpoint $b=e^{im_z}H(r_p)$ is within $KD$ of $z$ and within $(1+K)D$ of $p$. Every point of the rotation is within that last chord length of $b$, hence within $(1+2K)D$ of $z$. The following $u$ motion stays within $KD$ of $z$. For decreasing radius the initial $u$ motion stays within $KD$ of $p$ and hence within $(1+K)D$ of $z$. The final rotation can only decrease its chord distance to $z$.

The twist bound improves the constant to $(1+2J)D$. For increasing radius, $b$ differs in angle from $z$ by $\delta$ with $r_p\delta\le JD$. Write $d$ for shorter angular distance. Each intermediate rotation point has angular distance to $z$ at most $d(\arg p,\arg z)+2\delta$, by the triangle inequality through the angular rotation endpoint. Moving it by at most $2r_p\delta$ on its circle therefore suffices to obtain an angular distance to $z$ no greater than that of $p$. The resulting distance to $z$ is at most $D$. During the following $u$ motion at radius $r\le r_z$, rotating to the ray through $z$ costs at most $J(r_z-r)$ in output distance, and the remaining radial distance is $r_z-r$. For decreasing radius, every point of the initial $u$ motion lies within $J(r_p-r)$ of the straight radial segment on the ray through $p$. This segment is within $D$ of $z$, since both ends are. The final short circular motion then decreases distance to $z$. These conclusions extend to $r_p=0$ or $r_z=0$ directly. The common phase can rotate at zero output, using the same motor time allowance, and all points on the remaining stroke have radius bounded by the nonzero endpoint's radius $D$.

Movement in $m$ takes at most $T(\pi)$ from rest to rest. On the $u$ leg the motor displacements are opposite, each bounded by $U/2$, so this leg takes at most $T(U/2)$ with rest at both ends. Set $h=T(\pi)+T(U/2)$. Initially acquire the target and hold for one tick. At time $ih$ the target has moved at most $Vh$ since the last sample, and the synchronized instrument is at rest at that previous sample. Execute its certified transition to the newly observed point over the next tick. The actual target can move at most an additional $Vh$ at any intermediate instant. Induction gives the tolerance-uniform lower bound

$$
       V_{2}^{\ast}(\epsilon)\ \ge\thinspace
       \min\negthinspace\left\lbrace\sqrt{2AR},\thinspace
       \frac{\epsilon}{[2+2\min(J,K)]h}\right\rbrace.
$$

It uses Euclidean output control and so also suffices for coordinate-wise tolerance of the same numerical value. All optical motions remain within radius $R$, with aperture checks inherited by common rotation. Positive tolerances can be arbitrarily small for this exact calibrated design. Together with the uniform winding upper, the optimized pair guarantee in this centered class is $\Theta(\epsilon)$ at fixed positive caps as $\epsilon$ tends to zero. When a fixed triple tracks the same field exactly at the target speed ceiling, its gain over that best pair is consequently $\Theta(1/\epsilon)$.

## Finite feedback certificate for other optical maps

A single continuous inverse section on the field is sufficient for tracking in some designs. The sample-and-transfer argument also permits memory of the chosen motor branch.

Cover the target field by finitely many cells $C_j$, choose representatives $c_j$, and certify $\sup_{x\in C_j}|x-c_j|\le\eta_j$. Use the norm corresponding to the required tolerance and let $v$ bound the target speed in that norm. Fix a tick duration $h$. For each cell keep a finite library of safe motor configurations, at rest, which can be acquired within its chosen error budget. For a transition $j\to k$, keep a directed edge from anchor $a$ to anchor $b$ only after certifying a rest-to-rest motor command of duration $h$, all motor rates and accelerations, continuous aperture validity, and the optical inequality

$$
      \sup_{0\le t\le h}|F(q_{ab}(t))-c_k|+\eta_k+vh\le\epsilon.
$$

The representative tube can be replaced by any stronger certified ray/target tube bound. The adjacency list $N(j)$ must include every cell the target can reach in $h$ from any point of $C_j$. A sufficient inclusion test is $|c_j-c_k|\le vh+\eta_j+\eta_k$.

Starting with all available anchors, repeatedly delete $a\in S_j$ if there exists $k\in N(j)$ for which no certified outgoing edge ends at an anchor of $S_k$. The decreasing iteration stabilizes after finitely many deletions. If every initial cell has a surviving, acquirable anchor, the surviving edges define one causal tracking policy. At its first tick the controller holds the acquired anchor; its error must remain within tolerance over this tick, for example via $|F(a)-c_j|+\eta_j+vh\le\epsilon$. At each subsequent tick it knows $j,a$ and the newly observed cell $k$. It selects a certified edge according to the retained response table and drives the motors while the target moves. At the next tick it is at its promised anchor at rest. Induction gives safety at every intermediate time over an unbounded horizon. The deletion algorithm computes exactly the greatest feasible subset of the supplied finite edge library. An empty library result leaves the underlying physical game undecided. The optical motion certificates themselves must be constructed independently for each instrument.

[Executable arithmetic and feedback-table filter](game.py) · [Deterministic checks](game_checks.py)
