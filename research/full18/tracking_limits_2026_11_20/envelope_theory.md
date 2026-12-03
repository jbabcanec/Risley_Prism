# A whole-field tracking value

Fix a closed field D, a target acceleration bound B, motor rate and acceleration bounds Ω and Γ, and a tolerance norm. Targets remain in D for infinite time, begin at rest, and have absolutely continuous velocities with the stated bound almost everywhere. Each motor can rotate continuously through any number of turns. A controller knows the acquired position and the target history through the current time. It chooses one configuration at rest on acquisition. The same controller must handle every allowed continuation. Optical and aperture constraints hold at every time. Measurement is exact with zero delay.

Let Eₚ(V) be the smallest worst-case screen error of any such controller on p wedges, allowing one fixed optical design to be selected from the specified family. Define the rated speed as the supremum of physically attainable target speeds V for which Eₚ(V) ≤ ε. For a disk of radius R with B finite, V can be capped at √(2BR). Project past and future motion onto the current velocity direction. Braking from speed v takes at least v²/(2B) distance on each side of the current position. Constant rest prehistory handles early times. The diameter is 2R. A rest-to-rest diameter crossing attains √(2BR) under acceleration of magnitude B. With an unrestricted numerical cap, a mechanism able to follow this entire target class would also pass every larger nominal cap.

## An exact characterization by branching targets

Suppose the design set is compact, the motor coordinates form a torus, and the allowed optical-volume graph is closed with continuous screen output there. For models with strict physical guards, use a design and angle domain on which those guards are uniformly satisfied, as on the certified bench. Consider all finite trees made from prefixes of admissible infinite target trajectories. At each shared prefix every branch must have identical past motor motion. The design is also shared across every branch and initial target position. Design choice precedes observing the target.

**The full tracking value Eₚ(V) equals the supremum over such trees of their optimal worst-case errors.** On any one tree the optimization uses complete knowledge of that tree while enforcing common-prefix responses. For the forward implication restrict a field-wide strategy to the tree. For the converse fix an error allowance e and assign one candidate motor trajectory to each infinite target. The space of rate- and acceleration-limited motor trajectories from rest is compact in local C¹ convergence, by uniform speed and equicontinuity of the velocity on bounded time intervals, followed by diagonal extraction. Take the product of these spaces and the compact design set. Bounds on the screen and apertures at fixed times are closed conditions. Equality of responses on a shared prefix is closed as well. Any finite collection of these conditions belongs to a finite tree on a finite time interval. The motions from that tree have extensions in the unrestricted motor space. Compactness gives a simultaneous assignment if every finite collection is satisfiable. Reading that assignment on the observed history gives a nonanticipating strategy. Applying the argument to decreasing e includes equality with the optimum whenever finite. This is an existence characterization; extracting an efficient implemented feedback policy from this product-space argument remains open.

The tree test itself has an exact outer approximation on nested knot refinements. At a knot retain the angular positions and velocities of all motors. For one unwrapped shaft, let u and v be consecutive velocities h seconds apart. Require |u|,|v| ≤ Ω and |v−u| ≤ Γh. For Γ>0 set

```
p = min(Ω, (u+v+Γh)/2)
M(u,v) = ph − [(p−u)² + (p−v)²]/(2Γ).
```

The exact displacement interval is [−M(−u,−v), M(u,v)]. Integrate the lesser of Ω, u+Γt and v+Γ(h−t) to obtain the upper endpoint. Negation gives the lower endpoint. Convex interpolation of the two velocity laws realizes every intermediate displacement. Zero acceleration forces a constant velocity. Coordinates at a branch point include the incoming velocity. Unwrapped displacements keep the motor windings consistent. Imposing the optical rows only at knots gives a necessary test. Failure at any depth excludes the full tree. If every nested dense refinement passes, compactness and continuity supply trajectories satisfying every intermediate optical row. A tree excludes the physical game only if its target prefixes themselves satisfy the stated motion and field conditions.

Together these results characterize the exact value on closed domains, including zero margin. They give a route to upper bounds using finite target trees, with motor reachability enforced exactly. The global lower bounds in this study instead construct explicit policies. The code implements the motor relation and specific validated comparisons. It does not enumerate all admissible trees or solve the general design optimization. [Exact motor edge arithmetic](envelope.py) · [Constructive feedback test](game.md)

## A finite-tolerance obstruction at the true field rim

Let the target start at the positive horizontal rim of the triple's entire native field, of radius R. Write f(q)=R−Fₓ(q). This is nonnegative for every phase configuration. Along any straight phase motion whose maximum shaft speed is at most one radian per unit time, a full-torus interval enclosure gives |f″|≤M with M≤15.92138689 mm/rad². This bound concerns straight phase motion in the proof and is uniform over directions. For every such direction v the global quadratic upper bound for f(q+s v), minimized over real s, implies |Df(q)v|≤√(2Mf(q)). Equivalently for any phase displacement d,

~~~text
f(q+d) ≤ (√f(q) + √(M/2) ‖d‖∞)².
~~~

Starting with resting motors bounds ‖d‖∞ by Γt²/2. Under exact initial acquisition f(q₀)=0, so by time t the inward change in the beam's x coordinate is at most MΓ²t⁴/8. A target that accelerates inward from rest at A to speed s≤At and cruises until t has already moved st−s²/(2A). It can then brake to rest inside the diameter whenever st≤2R. Thus any s for which this displacement exceeds ε+MΓ²t⁴/8 defeats the instrument. At t=0.22 s on the stated bench this gives a whole-native-field upper bound of **0.08188484 mm/s** for exact initial acquisition and subsequent coordinate tolerance 0.01 mm. If initial acquisition may start anywhere in the tolerance band, use f(q₀)≤ε in the square-root formula. The displayed finite speed ceiling uses exact initial acquisition. Setting ε=0 already gives a zero speed guarantee on the closed native disk because inward target displacement begins quadratically while the resting beam can initially move inward only quartically. [Outward optical and motor replay](rim_upper.py)

## Exact optical conditioning and acceleration in the equal-kick model

In the ideal plane let z=Σ exp(iqⱼ) for three equal kicks of length k. Work in a centered disk |z|≤s<1, with physical screen coordinates kz. Let J be the derivative of the *normalized* map z. If P=exp(iΣqⱼ), then Σ exp(2iqⱼ)=z²−2P conjugate(z). The smaller eigenvalue of JJᵀ is (3−|Σ exp(2iqⱼ)|)/2. Consequently the exact smallest singular value over this disk is

```
S = sqrt((3−2s−s²)/2).
```

The inequality is attained by one vector −1 and a conjugate pair whose real part is (1+s)/2. It quantifies every feasible configuration inside the disk. The separate polygon formula gives the sharp box-motor rate threshold for arbitrary acquired configurations. [Sharp rate theorem](planar.md)

For targets in a physical disk of radius R choose 0<λ≤1 with s=λR/k<1. Following the scaled target costs at most (1−λ)R screen error. Write v=λV/k and b=λB/k. The causal velocity law q′=J⁺(λ target′/k) yields the following sufficient bounds on each shaft

```
|q′| ≤ v/S,
|q″| ≤ b/S + √2 v²/S³.
```

The position equation follows by differentiating; uniform rank and compactness continue the lift indefinitely. Since ||J′||₂ ≤ ||q′||₂, differentiate the full-row-rank pseudoinverse to bound the acceleration. The two curvature terms are −J⁺J′q′ and (I−J⁺J)J′ᵀ(JJᵀ)⁻¹(λ target′/k). One lies in the row space, the other in its orthogonal complement, and each has Euclidean norm at most v²/S³. The target acceleration contributes at most b/S. Rest acquisition gives zero motor velocities. For example, at k=1, R=1/2, Ω=Γ=1 and B=1/2, three wedges can exactly follow every path of speed at most 1/2. For a Euclidean tolerance 1/200, the pair winding bound is 1/200. This factor of at least 100 concerns the stated ideal plane and motor model.
