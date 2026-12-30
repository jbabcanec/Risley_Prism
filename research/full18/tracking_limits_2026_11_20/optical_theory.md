# A whole-field certificate in coupled Snell optics

## Bench and target contract

Fix an axial input ray through the centered bench. In the model's millimetre units the input travels 6 mm to the first of three ordered optical slots. Every element has a flat entrance and 3 mm vertex thickness. The intervening gaps are 8 mm and the last exit vertex is 120 mm from the screen. Every active wedge has tangent slope 679/10000, inside the PS810 angle tolerance, and index 151509/100000. The inactive slot of any pair holds a plane-parallel plate of the same index. All six faces have the same 10.04 mm clear radius. The displacement output is the Cartesian spot on the fixed screen. The error metric here is Euclidean distance in mm, and the input screen tracks are specified for all time. This is an ideal calibrated center-ray model. [Underlying ray circuit](../practical_2026_11_18/timed_trace.py) · [Catalog-informed geometry assumptions](../realistic_yes_2026_11_18/hardware.md)

Both instruments can set each active shaft's phase continuously, with per-shaft speed at most 0.4 rad/s and acceleration at most 1 rad/s². The target is acquired initially at rest, with speed bounded by V and acceleration bounded by 1 mm/s² almost everywhere. The positive tolerance is 0.01 mm. Initial motor phases can be selected consistently with the acquired point. The controls below use the present or past target. A field is the entire specified closed subset of the screen. There is no assumption that a finite list of trajectories characterizes it. The numerical values are one explicit matched design comparison, with design speed and acceleration caps chosen for this calculation.

## Three wedges on a centered disk

Park the first wedge at angle zero. Take the two remaining mounting angles with half-angle tangents 2.0253 and −1.7538, and let p be their angular offsets in radians. Write F(p) for the exact screen hit and let K be the square |p|∞ ≤ 1/5. With the matrix

~~~
B = [ −0.1204   −0.2036 ]
    [  0.1566   −0.2035 ]
~~~

the executable interval proof establishes the following bounds throughout K.

| Quantity | Certified bound |
|---|---:|
| q = sup ‖I−B DF‖∞ | ≤ 0.355570 |
| ‖B F(0)‖∞ | ≤ 0.000012 |
| b = ‖B‖ from Euclidean coordinates to the maximum norm | ≤ 0.256780 |
| h = max component absolute Hessian sum of BF | ≤ 1.797609 |
| All six aperture radii squared | ≤ 0.400633 mm² |

For each target y, iterate the contraction p ↦ p+B(y−F(p)). It maps the closed cube into itself whenever q/5+‖B F(0)‖∞+b‖y‖₂ ≤ 1/5. The exact, unrounded budget gives a covered radius of at least 0.501889 mm, hence includes the entire **0.50 mm disk**. This constructs one inverse branch for every target in the disk, including the center. The shaft histories are obtained by following this single section, so arbitrary direction changes within the target acceleration class require no branch switching.

For the inverse P on this disk the Neumann bound gives L=b/(1−q) ≤ 0.398461 rad/mm for ‖DP‖₂→∞. Twice differentiating F(P(y))=y, then multiplying by B, gives ‖D²P[u,u]‖∞ ≤ C‖u‖₂² where C=hL²/(1−q) ≤ 0.442883 rad/mm². Thus every target with speed at most V and acceleration at most A has a phase command with

~~~
shaft speed ≤ L V
shaft acceleration ≤ L A + C V².
~~~

At V=1 mm/s and A=1 mm/s² these bounds meet the common motor limits with margin. The modeled screen error is exactly zero along the mathematical section. Numerical execution of its fixed point to a prescribed residual would consume part of a positive tolerance.

The same example reaches the maximum target peak speed allowed by the physical target contract on the disk. At any instant project the path onto its velocity direction. To attain speed v from rest uses at least v²/(2A) of forward displacement in that direction over the most recent v/A seconds. A further v²/(2A) of forward displacement is unavoidable over the next v/A seconds. The projection width of the disk is 1 mm, so v ≤ 1 mm/s. A rest-to-rest traverse along a diameter attains this speed by switching acceleration sign at the center. This statement uses an indefinitely confined target. It also holds on a finite interval with rest conditions at both ends. If a game formally increases the requested speed cap above 1, its target set has already saturated.

## Two matched wedges and a common reachable field

Rotating both active shafts through an angle rotates the entire output by that angle. On the central axial bench set the earlier active shaft to zero and write U(δ) for the resulting planar spot as the other shaft varies. Each physical position is Rot(θ)U(δ). A one-dimensional interval cover in δ proves:

| Active slots | Lower bound on Uₓ for every δ | Upper radius at opposed phases | Lower radius at aligned phases |
|---|---:|---:|---:|
| 1, 2 | 0.245636 mm | 0.358094 mm | 9.4864 mm |
| 1, 3 | 0.602650 mm | 0.706513 mm | 9.1335 mm |
| 2, 3 | 0.253576 mm | 0.357404 mm | 8.7849 mm |

Even a stationary target at the center is outside the 0.01 mm tolerance for each equal-wedge pair. This obstruction is due to the finite screen distance and the propagation through separated slots. It is specific to the specified optical design. The proof checks each possible placement of the passive plate. With either adjacent pair, continuity and rotation give every point in the common annulus 0.36 ≤ ‖y‖₂ ≤ 0.50 mm. All pair configurations used in the analysis have certified physical transmission, positive travel distance and positive aperture clearance.

The positive projection Uₓ also gives a restriction on *all* tracking policies. Let the target rotate indefinitely around a circle of radius ρ=0.36 mm. Any beam within ε < ρ has a continuous lifted angle whose difference from the target angle is bounded by π/2. Since Uₓ > 0, the beam angle likewise differs by a bounded amount from that of the first active shaft. Their long-run average winding rates must agree. The shaft limit caps sustainable target tangential speed at Ωρ = **0.144 mm/s**. For every requested V > Ωρ, choose a cruising speed strictly between Ωρ and min(V, √(Aρ)). The interval is nonempty here. Ramp the angular speed up slowly enough that the combined centripetal and tangential acceleration stays within A. This one admissible infinite path disproves a higher universal guarantee for either adjacent pair, even with exact feedback, nonzero tolerance, or look-ahead.

There is a constructive positive guarantee for the pair on the same annulus. For slots 2 and 3 set δ=π−s with 0.009 ≤ s ≤ 0.081. Write r=|U| and β=arg U. The code proves r′>0 throughout this interval and that the endpoints straddle the entire requested radius range. The section angles at target bearing φ are φ−β(s(r)) and φ−β(s(r))+π−s(r). Each shaft's angular gradient on the annulus has Euclidean norm

[
sqrt{r^{-2} + ((eta'(s)+j)/r'(s))^2},qquad j=0,1.
]

The interval upper bound is 27.234 rad/mm. The periodic bearing is unwrapped continuously along the target track. To limit shaft acceleration at positive tolerance, average these ideal unwrapped angles over a trailing window of duration τ, extending the initial phases constantly into negative time. If each ideal angle is LV-Lipschitz, this causal command has speed at most LV, acceleration at most 2LV/τ almost everywhere, and angular lag at most LVτ/2. The same interval cover gives global two-shaft Lipschitz constant K ≤ 9.157 mm/rad for screen displacement in Euclidean norm with motor differences in maximum norm. With the conservative L=28, K=10, V=.001 mm/s and τ=.056 s, the lag error is ≤.00784 mm, speed ≤.028 rad/s and acceleration ≤1 rad/s². This proves a positive whole-annulus pair capability with the same tolerance and caps.

Under the stated assumptions the pair's guaranteed speed therefore lies between 0.001 and 0.144 mm/s on the common annulus. The triple tracks every admissible path there. To compare speeds that targets can physically reach inside the annulus, take a straight chord tangent to its inner circle and traverse it rest-to-rest. The attainable peak is (sqrt{2Asqrt{0.50^2-0.36^2}}), over 0.833 mm/s. Thus the three-wedge guarantee on this area buys **at least 5.78 times** the upper limit for the pair. This gives a one-sided ratio. Neither the optimal pair control under positive tolerance nor the exact maximum attainable target speed on the annulus was needed to establish it.

## Implementation and replay

The interval trace specializes the coupled vector-Snell recursion to axial centered launch. The second-order angle jets enclose all partials in a closed rectangle. The fixed-point proof tiles K with 12 × 12 rectangles, and every ray segment is checked for refraction, forward travel and face clearance. For the pair, the full circle is covered by four overlapping intervals of angular halfwidth 0.8 radians around the cardinal orientations, with 32 subintervals each. Constants, matrices and program output use rationals with outward dyadic interval operations. Sine and cosine are enclosed at each subinterval midpoint by the repository's dyadic Taylor evaluator and enlarged by the angular halfwidth using unit Lipschitz bounds. No measured scanner parameters, trajectories or discretized-time simulation are used to infer a global claim. The checks also compare point values with the independent timed ray evaluator and check analytic derivatives against finite differences.

~~~powershell
python -B research/full18/tracking_limits_2026_11_20/optical_tracking.py
python -B research/full18/tracking_limits_2026_11_20/optical_checks.py
~~~
