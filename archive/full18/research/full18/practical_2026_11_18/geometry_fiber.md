# Eliminate the four geometry settings during search and certification

One change makes a 200-spot workpiece substantially cheaper to fit. Fix the three speeds, three wedge slopes, three initial phases, three indices and two launch slopes. These fourteen settings determine every sampled ray direction. For the remaining geometry vector \(q=(b_x,b_y,g,d)\), every output coordinate has the form \(A_iq+c_i\), and every sampled forward-flight guard has the form \(L_iq+h_i>0\). In particular, the same four geometry variables appear in all 400 readings and all 1,200 flight conditions. This affine dependence holds for the coupled finite-angle model throughout the transmitted branch. The October compiler supplies outward enclosures for these rows. [Original geometry elimination](../theory/reduced_algebraic_inverse_addendum.md) · [Coefficient compiler](../certificate_engine/engine.py)

## Finding one scanner

The blind fitter profiles \(q\) over the full physical geometry box during each nonlinear least-squares trial. It evaluates the offset and four columns together by complex-step differentiation of the coupled point tracer. The geometry dependence is affine so the columns are independent of the trial geometry. Bounds are enforced by least squares with active box faces. The Gauss–Newton step for the fourteen optical coordinates projects the optical Jacobian off the span of the free geometry columns. A least-squares projection also handles a deficient column space. The search uses both signed spectral and matrix-pencil proposals, all six physical orders, and the existing all-coordinate minimax polish. Every returned scanner passes the original outward-rounded point checker over the full record. [Implementation](geometry_fiber.py) · [Coupled point tracer and minimax polish](../feasibility_2026_11_18/blind_fit.py)

| Workpiece | Requested coordinate allowance | Verified maximum error, rounded up | Time to verified scanner |
| --- | ---: | ---: | ---: |
| Six-decimal | \(5.0\times10^{-7}\) | \(4.849376\times10^{-7}\) | 2.07 s |
| Small-radius | \(4.0\times10^{-7}\) | \(3.441019\times10^{-7}\) | 2.58 s |
| Noisy synchronous | \(3.072\times10^{-6}\) | \(3.043200\times10^{-6}\) | 2.02 s |

Inputs to these searches were the observations, the original clock and the selected tolerance. Times are warm Python function calls on the research machine and include the physical witness check. The old saved witnesses for the last two records had bounds \(5.980201\times10^{-6}\) and \(6.172278\times10^{-6}\). The new settings give smaller verified upper bounds on the attainable error. The optimum over all scanners could be lower. [Exact scanner settings and results](geometry_fiber_results.json) · [Earlier witnesses](../feasibility_2026_11_18/README.md)

## Certifying the best fit in a geometry fiber

Let \(C\) be a box in the fourteen optical coordinates, and \(Q\) the full four-dimensional geometry prior. For each signed measurement violation and each negated flight guard, the interval compiler and the archived row builder provide rational coefficients \(a_i,b_i\) and radii \(s_i\ge0\) such that, everywhere in \(C\times Q\) admitting the relevant ray,

\[
a_iq+b_i \;\le\; v_i(q) \;\le\; a_iq+b_i+2s_i .
\]

For a data row, \(v_i\) is the signed error before subtracting \(\epsilon\). For a flight row it is the negative of the guard. The radius includes the worst possible coefficient error over the entire geometry box. Relax a flight guard to \(v_i\le0\) only when building a necessary condition. Given lower rows, minimize \(t\) subject to \(a_iq+b_i\le t\) on data rows and \(a_iq+b_i\le0\) on flight rows. This five-variable LP gives a necessary lower bound on the best attainable maximum error. The upper-row LP uses \(b_i+2s_i\) and supplies a candidate geometry on a singleton optical cell. If an optimal geometry reaches a zero flight length, a second LP maximizes common strict clearance with all measurement bands held fixed at the requested allowance. Strict optical transmission and the actual ray at the selected geometry are checked separately.

The implementation asks numerical simplex for active row indices. It reconstructs a vertex and dual multipliers by rational five-by-five systems, checks the geometry bounds, and evaluates every available primal inequality using rational arithmetic. Lower certificates use the archived sparse dual verifier. Its stationarity correction takes exact support over \(Q\); the weights need no floating-point stationarity tolerance. A weak equality excludes a scanner only when a strict guard has positive weight. Positive optical boxes can yield a conditional **FIBER_EXCLUDED** covering all their optical points and the full geometry prior. Global **YES** requires a single full scanner passing point replay. A rejected basis or an unresolved optical root leaves that cell open. [Sparse dual verifier](../certificate_engine/joint_lp.py) · [Implementation and public API](geometry_fiber.py)

The minimax LP has no dependence on the queried allowance. **GeometryFiber** caches the optical rows and reconstructed primal and dual bases. For a normalized dual with data weight \(\delta\), its exclusion at tolerance \(\epsilon\) is decided by the sign of the exact scalar \(a_0-\delta\epsilon\), including its strict endpoint rule. The same certificate can therefore answer another tolerance query without retracing all rays. In the public API, use **GeometryFiber(pairs, optical_box, bits=144).decide(epsilon)** or the one-shot **analyze_fiber**. **verify_fiber_exclusion** independently regenerates all rows from the supplied workpiece and optical box and checks the stated obstruction.

## Boundary tests

For the fourteen optical settings found blindly from the six-decimal record, the geometry-fiber threshold is about \(4.849375460907007\times10^{-7}\). The five-row lower bound and a physical geometry's upper bound differed by less than \(1.38\times10^{-39}\). The test queried an allowance \(10^{-25}\) above the upper bound and another \(10^{-25}\) below the lower bound. These distinct rational allowances round to the same binary64 number. The higher one gave a full scanner with a 192-bit physical replay. The lower one yielded a five-row exclusion of every geometry at those optics. On the cached fiber these decisions took 2.60 s and 0.00039 s, respectively. Verification from scratch rebuilds the interval rows. The test also rejects replay at the wrong tolerance and a corrupted dual weight.

At \(\epsilon=4.7\times10^{-7}\), another five-row certificate excluded **all** geometry choices over a positive-width cell formed by perturbing each of those fourteen optical coordinates by up to \(10^{-13}\). A separate rank-two flat-stack control hit the exact non-dyadic target \((3/2,-7/3)\) at every timestamp with tolerance zero.

These conditional lower bounds cover their stated optical cells. They become full-prior negative evidence only with coverage of the remaining optical domain. The blind YES results already apply over the full scanner prior. The new geometry code currently uses the 200-sample \(k/20\) coefficient compiler.

The four additional synthetic stress records saturate the 400 measurement bands to within \(10^{-10}\) and have independently certified feasible generating scanners. The geometry proposer alone returned a verified scanner for the separated-speed case at a maximum error below \(9.999901\times10^{-6}\) in 2.21 s. It exhausted its candidates for the close-speed, equal-speed, and sub-revolution fixtures in 13.58, 12.20 and 12.44 s. Their feasibility is known. The failures show that eliminating geometry still leaves difficult optical basins for the blind initializer. Run the same controls with the optional stress flag. [Fixture generator](boundary_fit_battery.py)

~~~powershell
python -B research/full18/practical_2026_11_18/geometry_fiber_checks.py --stress
~~~

[Boundary checks and blind-fit reproduction](geometry_fiber_checks.py) · [Exact measured results](geometry_fiber_results.json)

## Sub-revolution scans near the measurement walls

On a smooth short arc, close frequencies change the observed trace in nearly the same direction. A small residual in the measured coordinates can therefore coexist with a poor frequency initializer. When the observations fall near both sides of a common measurement band, a second source of structure becomes available. For candidate wall signs \(s\) and a smooth polynomial space with orthogonal projection \(P\), fitting \(y-As\) to that space gives the scalar estimate

\[
A=\frac{\langle(I-P)s,(I-P)y\rangle}{\|(I-P)s\|^2}.
\]

The search alternates this estimate with wall-sign assignments while increasing the polynomial degree. It uses the inferred center only when the fitted amplitude agrees with the requested tolerance and the center passes a smoothness test. The resulting center supplies temporal coefficients for fitting the optical model. All 400 original readings enter the final certification. [Wall-amplitude projection](geometry_fiber_slow.py)

For candidate slow frequencies and phases, three real signed paraxial amplitudes and a common complex offset are obtained by linear least squares. A deterministic Sobol search screens these low-cost proposals. The best distinct configurations enter the coupled model, where the four actual geometry settings are profiled at every trial using weighted Chebyshev moments. A bounded predictor–corrector then advances the weak settings and corrects the strong temporal moments after each step. The sampling reduction in this search affects only candidate selection. [Geometry and frequency search](geometry_fiber_slow.py) · [Temporal corrector](boundary_fit_slow.py)

This follow-up recovered a scanner from development case 3, which the original geometry and grid searches both missed. From the 200 observations alone, the profiled stage took 7.57 s before interval replay. The replay proved a maximum coordinate error below \(9.99990010\times10^{-6}\) at the requested \(10^{-5}\). The first qualifying chart is stored with its exact rational verification. Case 3 was used during development of this follow-up. [Case 3 scanner and certificate](geometry_fiber_slow_result.json)

~~~powershell
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --case 3 --followup
~~~
