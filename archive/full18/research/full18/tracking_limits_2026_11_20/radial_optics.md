# Static field endpoints and a continuous inverse over complete rings

Use the fixed bench and conventions of the [coupled tracking certificate](optical_theory.md). The interval computation has two independent coordinates to exploit. Rotating all wedges by the same amount rotates a centered input's spot by that amount. Reflecting every wedge angle in the horizontal axis reflects the screen spot. These identities hold in the coupled Snell and plane-intersection equations.

## Exact characterization of each pair's static field

Park the first active wedge at zero azimuth and write c=cos δ, where δ is the other wedge's relative azimuth. Express every transverse ray momentum as (qₓ, sin δ · qᵧ) and every transverse position as (x, sin δ · y). Use (1−c²) in the y term of each dot product. The screen radius squared is then S(c)=x²+(1−c²)y², with no angular singularity at c=±1. All refraction guards, axial flights and face clearances are checked. A first-derivative interval cover of the entire [−1,1] proves S′(c)>0 for each of the three possible placements. Thus the exact fields are the closed annuli [√S(−1), √S(1)], and evaluation at the two endpoints fixes their dimensions. These numerical enclosures round outwards in mm.

| Active slots | Inner radius | Outer radius |
|---|---:|---:|
| 1, 2 | [0.358093, 0.358094] | [9.486415, 9.486416] |
| 1, 3 | [0.706512, 0.706513] | [9.133506, 9.133507] |
| 2, 3 | [0.357403, 0.357404] | [8.784973, 8.784974] |

For three wedges use the three transverse unit vectors of their tilt directions as a redundant basis. Represent horizontal ray momenta and positions by their three coefficients. Each dot product in the Snell and propagation equations becomes the bilinear form with Gram entries (G_{ii}=1, G_{ij}=cos(	heta_i-	heta_j)). This represents the physical rays exactly even when the three vectors are linearly dependent. Extend the same rational and square-root expressions over the entire cube of three independent cosine coordinates in [−1,1]. The dyadic evaluator proves the expressions are defined there and the three partial derivatives of squared screen radius exceed **43.9914, 40.5447 and 37.5427 mm²**, respectively. Positive coordinatewise derivatives throughout that convex cube make the global maximum its corner (+1,+1,+1), which physical co-alignment realizes. This is a proof over all configurations, including the proper subset that can be realized by three planar vectors. Direct evaluation at co-alignment puts the outer radius in **[13.761252,13.761253] mm**. The separate central certificate gives radius zero. A connected orientation space produces every intermediate radius and axial symmetry sweeps all azimuths. Consequently the static full triple field is exactly this centered disk. Its outer radius exceeds the largest pair's by approximately **45.063%**. The square-root and division guards on actual rays, including all face radii, are independently covered by the full-torus computation below.

## A compatible three-stage inverse across all those radii

Let φ₂,φ₃ denote the same rational half-angle mounts that define the central inverse. On a reference arm of configurations choose angles (0,φ₂−s,φ₃+s) and call the resulting Snell spot h(s). For the entire interval 0.03 ≤ s ≤ 1.20 radians, the radial derivative d|h|/ds exceeds 6.125 mm/rad and hₓ remains positive. This supplies a single-valued real bearing β=arg h and a smooth scalar inverse s(r). For a target with bearing α, rotate all three angles jointly by α−β(s(r)). The attained field contains the entire annulus 0.219622 ≤ r ≤ 9.912364 mm. In particular every one of the three pair fields lies inside a *single* triple radial section, including the pairs' natural field boundaries.

On the ring, all shaft angles have the form θⱼ=α+gⱼ(r), with gᵢ=(constant)+kᵢs−β and kᵢ∈{0,−1,1}. Bearings can be lifted along arbitrarily winding trajectories. In the orthonormal radial and azimuthal basis the gradient length is √((g′)²+1/r²). The Hessian operator norm is bounded by 1/r²+max(|g″|, |g′|/r). Outward differentiation of the exact optical arm gives global constants L≤4.699 rad/mm and C≤32.480 rad/mm² for those two norms. Restricting the same section to r≥1.54 mm gives L≤0.668 and C≤0.520. These are upper bounds for one policy. They do not give the optimal dynamic rate at the radial boundaries of the pair.

The central and radial sections have matching phases at a handoff when the parked angle is set to ψ=α−β(s(r)). In the central inverse coordinates the target becomes h(s). For r up to 0.50 mm in their overlap, s<0.07 rad, and (−s,s) is inside the original contraction cube. Its uniqueness identifies the two inverse solutions. Extending that central branch to a larger disk preserves the match by continuation as long as h(s) remains in the disk.

## Extending the parked-wedge inverse

At parked first angle zero, let G be the periodic map from the two remaining motor angles to screen coordinates. The central solution establishes that the origin is in its image. For **every** point of the input two-torus, interval evaluation either separates its entire output cell from the closed 2.50 mm disk, or proves det DG ≠ 0 and bounds the inverse Jacobian and second derivatives on that cell. Positive propagation guards and aperture clearance hold on the whole torus. Compactness gives a neighborhood of the closed disk without critical values. Restricted to the preimage of a slightly larger open disk, G is a proper local diffeomorphism onto it. Indeed its image there is both open and relatively closed and contains the origin. The map is a covering. Every connected sheet over this simply connected disk is a smooth inverse, in particular the sheet containing the solution already certified at the origin. This proves existence and continuity for arbitrary target paths without assembling independent one-point solutions.

Dyadic interval arithmetic on a 96 × 96 angular cover proves L≤0.591 and C≤1.774 throughout the 2.50 mm disk. With 80 × 80 cells the 2.00 mm disk gives L≤0.507 and C≤1.097. The second derivative is obtained from D²P=−(DG)⁻¹D²G[DP,DP]. Differentiating the rotational form also bounds the complete three-angle forward displacement by 20.710 mm per radian of maximum shaft error, over *all* configurations. Every modeled face radius squared stays below 1.280 mm² in this full-torus calculation.

These constants are available to causal switching controllers. A radial section used by itself can also smooth each unwrapped ideal phase over a trailing time window. The same lag proof as for two wedges gives a whole-ring guaranteed rate whenever LV ≤ Ω and KL²V² ≤ εΓ. For K=20.71, L=4.699, ε=.01 and Γ=1 this yields at least .0046 mm/s, independently of target acceleration, on a field containing the complete reachable annulus of each pair. More efficient policies can exceed this conservative estimate.

~~~powershell
python -B research/full18/tracking_limits_2026_11_20/radial_optics.py
python -B research/full18/tracking_limits_2026_11_20/radial_checks.py
~~~
