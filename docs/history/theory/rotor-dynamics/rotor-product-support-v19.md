> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROTOR_PRODUCT_SUPPORT_V19_2026_09_27.md)

# A six-rotor necessary test with common amplitude-distance products

This v19 specialization removes twelve candidate coordinates from the selected
support expressions without supplying their values. It concerns a necessary
row-cone relaxation on qualified fifteen-degree rows. All eighteen original
candidate intervals, original constraints, clock and physical prism order
remain bound. It is not a six-dimensional representation of the full inverse.
No optical or physical-rotor value or observation is evaluated by the controls.

## Prior work and the new specialization

The September18 T5 rotor-ordering test already screened six rotor coordinates
without choosing shape, and documented mixed-sign synchronized blind families
and coarse-cell weakness. The v11/v16 cones and flows already use quantitative
signed contrasts and shared RMS budgets; v17 explicitly retains products d*A.
The v18 baseline proof supplies a different quantitative reference constraint
through fifteen degrees, and v19 sharpens its staircase gain floors. We do
not claim the first rotor-only test, first nuisance cancellation, or first
common-product argument. The specialization here combines the authenticated
common-baseline cone with exact per-axis zero-mass duals, eight closed wedge
sectors and complete common-product vertices, then verifies the six-variable
dependency claim directly on the compiled original-source expressions.

Let lambda_ka be fixed exact signed weights on distinct original rows, with
sum_k lambda_kx=sum_k lambda_ky=0. The same weights are used everywhere. The
baseline cancels before enclosure. In a closed sign sector write A_j=eps_j*a_j,
a_j>=0, r_j=d*a_j. Positive homogeneity gives

    H=sum_j r_j*c_j(h,p),
    c_j=sum_ka max(L_j*lambda_ka*eps_j*u_kaj,
                   U_j*lambda_ka*eps_j*u_kaj).

For directly output-qualified rows use the new lower vector
(59/200,6/25,8337/88000) and upper(11/2,11/2,6). Without the direct output
qualification the third lower must be21/1000; that variant is not the
implemented original-source API. Gains may vary independently by row in this
outer cone. No optical realizability of arbitrary gain values is inferred.

The coefficients depend only on three speeds and three phases, in the original
rational rotor charts. Source positions, beam directions, gap and glasses are
absent because their common baseline has exactly zero weight and their remaining
effects are already enclosed in the proved gain intervals. Amplitudes and
distance occur only through the three common products. This does not recover
or discard the other twelve unknowns in the full inverse problem.

## Exact common-product domain and its vertices

For positive D=[d_-,d_+] and nonnegative amplitude intervals[l_j,u_j], the image
in coordinates(d,r_1,r_2,r_3) is exactly the closed polytope

    d_-<=d<=d_+,  l_j*d<=r_j<=u_j*d.

The reverse implication uses a_j=r_j/d, which is safe because d_->0. It is
the convex hull of the sixteen points(d_side,d_side*a_1side,...,d_side*a_3side).
Multilinear barycentric interpolation in the four primitive interval
coordinates proves the hull statement directly. Singleton intervals merely
duplicate vertices. The common distance must not be replaced by three
independent product intervals when claiming this exact hull.

For fixed rotor q=(h,p), H is linear in r. Thus its whole product-domain maximum
is the maximum of sixteen complete corner expressions. Taking sup over any
rotor set Q commutes with that finite maximum. At each corner the same unknown
q remains shared across all three coefficients and every row. A rigorous
whole-Q upper bound on every corner yields a support upper U_H. The present
kernel uses outward whole-DAG arithmetic; it does not claim to solve the
nonlinear supremum exactly. It retains all sixteen corners even when some
amplitudes vanish or are fixed.

The native wedge chart uses tangents t_j. Intersect its interval with the
chosen closed sign, orient it into nonnegative magnitude [t_-,t_+], and use
a_side=t_side/sqrt(1+t_side²). This map is increasing. Its endpoints are
constructed as exact symbolic radical expressions, never approximated by
an unverified decimal sine. An empty sign intersection produces no usable
program. Zero belongs to both signs. A crossing original box needs all its
nonempty sectors; exclusion of one sector says nothing about its complement.

## Source binding and future numerical gate

The source compiler authenticates the v18 flat-reference carrier and preserves
its whole original/substituted operation-domain prefix. It constructs unit
rotors directly from the actual h,p coordinates and original clock. Complete
coefficient and corner ancestry is then checked to be a subset of exactly
the six rotor names. All eighteen inputs remain in the carrier/DAG. No target
value is supplied during compilation, including zero.

The future numerical API freshly replays the program against caller-owned
weights, sector, cell and row selection. It checks exact wedge membership
inside fifteen degrees and the same-row original-N RMS output-margin gate.
For every compatible candidate in that sector,

    lambda*y-H <= sqrt(N*eta_x²*sum lambda_kx²)
                    +sqrt(N*eta_y²*sum lambda_ky²).

Only a strict gap above those two separately charged budgets excludes the
covered sector. Source/domain failure, missing corners and resource exhaustion
remain unresolved. An extra original constraint coupling rotor and nuisance
coordinates only restricts the product relaxation and is not a witness of
physical existence. Numerical source certification is implemented but has
not been executed. Source-only controls patch actual evaluators to fail.

For the unrelated generic coefficients(-4q,q,q), q in[1,2], fixed amplitudes1
and common d in[1,3], the sixteen-corner interval upper is0. Independently
boxing the three products gives upper8. The true supremum is-2, so the new
bound is still conservative. This comparison demonstrates retained common
distance, not measured optical confinement. Useful rotor localization,
full18 reconstruction, integration and global runtime remain open.
