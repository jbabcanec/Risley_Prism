# One active wedge always lies on a strictly convex oval

[Uniform rational inequalities](convexity.py) · [Image certificate](hull.py) · [Checks](test_hull.py)

**Theorem.** In the December coupled-vector model, a trajectory with exactly one active wedge lies on the boundary of a strictly convex planar body. This includes every optical slot, tilted and displaced sources, arbitrary flat plates, a stationary motor and any partial traversal. The body refers to the analytic extension over a turn. The instrument need only transmit during the observed window.

For a finite target \(P\) and \(p\in P\), let \(d_p\) be the Euclidean distance to the boundary of its convex hull, zero in the lower-dimensional case. A two-sided fit to a one-active scan at allowance \(e>0\) requires

\[
                           d_p < 2e \quad\text{for every }p.
\]

This necessary condition uses only the drawing. Translation, rotation and reflection preserve it. A uniform change of units scales both sides equally. A failure rules out every one-wedge design in the prior. Satisfaction gives no existence guarantee. This proof is specific to the December optical ranges.

## Remove the two vanishing factors

An index-one slot is equivalent to flat air on all valid rays. A flat plate keeps the transverse momentum fixed and gives a parallel flight in its glass. Denote the incoming transverse momentum at the active slot by \(q\), its wedge tangent by \(r>0\), and glass index by \(n>1\). Write \(a=(\cos\phi,\sin\phi)\), \(a_\perp=a'\), \(c=q\cdot a\). Let \(p_0\) be the point reached by the incident ray propagated through this glass to the untilted exit plane. Let \(A\) be total nominal air distance downstream including the final screen flight. Every flat plate downstream contributes 3 mm of thickness separately.

\[
 h=\sqrt{n^2-|q|^2},\quad I=h-rc,\quad
 S=\sqrt{I^2-(1+r^2)(n^2-1)},\quad K=\frac{n+1}{I+S}.
\]

The exit-plane displacement is \(rL\), with \(L=(p_0\cdot a)/(1-rc/h)\). The actual spot on that face is \(p_0+rLq/h\). The kick has magnitude \(b=r(n-1)K\) in the transverse plane. Thus the outgoing transverse momentum is \(q+ba\). For each downstream medium of index \(m\), write

\[
 H_m=\sqrt{m^2-|q|^2},\qquad Z_m=\sqrt{m^2-|q+ba|^2}.
\]

Let \(w_1=1-rL/A\) be the air weight. For each separate downstream plate include weight \(3/A\) at its index, counting repetitions. Let \(o\) be the spot with the active wedge flattened at the same index. Subtract the flat trajectory and divide by \(Ar(n-1)>0\). Rationalizing each reciprocal-axial difference gives the exact identity

\[
 \frac{F-o}{Ar(n-1)}=g a+j q,\qquad
 g=K\sum_m\frac{w_m}{Z_m},
\]
\[
 j=K(2c+b)\sum_m\frac{w_m}{Z_m H_m(Z_m+H_m)}
       -\frac{L(n+1)}{A h H_1(h+H_1)}.
\]

The last term uses \(1/h-1/H_1=-(n^2-1)/(h H_1(h+H_1))\). The formula remains well-conditioned as either active factor approaches zero.

## Uniform sign of the curvature

The prior gives \(|q|\le .05\), \(r\le .325\), \(A\ge20\), \(n\le1.55\), \(H_m,h\ge .998\). The source starts within \(\sqrt{50}\) mm. The total axial distance through the nominal active exit is at most \(6+2(3+15)+3=45\) mm, so \(|p_0|\le9.4\).

To bound the kick from above insert \(1.051(n-1)\) in the quadratic \((1+r^2)k^2-2Ik+n^2-1\). Its value is strictly negative for \(n>1\) by the two endpoint checks in convexity.py. The required square root \(\sqrt{n^2-.05^2}\) is concave in \(n\), and the comparison function is affine. This also proves positivity of the discriminant. The positive outgoing air axial momentum is \(h-(n-1)K\). Its norm identity gives \(Z_m\ge .971\) and \(S=Z_1-ra\cdot(q+ba)>.89\). For the lower bound, \(I\le n+.325(.05)\) and \(S^2\le1+2n(.325)(.05)+(.325\cdot .05)^2\) give \(K>.97\).

The derivatives are taken in radians. The identities \(K'=Krc'/S\) and \(S'=-Irc'/S\) bound both derivatives of K. To bound the axial derivatives differentiate \(Z_m^2=H_m^2-b(2c+b)\). The script propagates upper bounds on magnitudes and both derivatives with rational product, inverse and square-root inequalities. It uses the total downstream plate weight at most \(6/A\). Positive contributions to \(g\) give \(g\ge .97(1-.325\sup|L|/20)\). The exact arithmetic yields

\[
 g>.819,\quad |g'|<.217,\quad |g''|<.236,\quad
 |j'|<.739,\quad |j''|<.787 .
\]

Let \(v\) and \(u\) be the first and second derivatives of the normalized curve. Write \(s=q\cdot a_\perp\). Their components in the positive frame \(a,a_\perp\) are

\[
 v=(g'+j'c,\ g+j's),\qquad
 u=(g''-g+j''c,\ 2g'+j''s).
\]

The rational checks, using unrounded constants, give \(v_2>.78,\ -u_1>.54\) and \(\det(v,u)>.40\). In the determinant expansion retain the nonnegative term \(2(g')^2\) by dropping it only after expanding. Since \(v_2>0\), the tangent turns exactly once as the frame turns once. Since the determinant is positive, its angle increases strictly. Every linear projection has a unique maximum and minimum on that full analytic oval. This proves strict convexity and a unique support point in every direction.

## The inclusive image obstruction

Pick a closest modeled point \(x\) for \(p\), and an outward unit support normal \(v\) at \(x\) on the oval. In this direction every target point has projection at most \(v\cdot x+e\). Consequently the hull support exceeds \(v\cdot p\) by at most \(2e\).

If \(d_p\ge 2e>0\), the hull contains the closed ball of that radius centered at \(p\). Equality is then mandatory. The supporting line touches that ball at \(p+2ev\). A genuine polygon vertex cannot be this point because the ball would have to fit inside two nonparallel tangent half-planes at the same point. Therefore the supporting face contains two distinct vertices of the target. For either vertex, a fitting point on the oval has to maximize the same projection, so it must be \(x\). Both vertices must equal \(x+ev\), a contradiction. With zero error a finite non-singleton target cannot be a continuous trajectory.

The checker builds the exact rational hull by monotone chains. Each edge supplies a signed area divided by its length. Comparing squared areas to \(4e^2\) times squared edge lengths, with the orientation checked before squaring, retains exact contact. For \(N\) pixels and \(h\) hull vertices, discovery costs \(O(N\log N+Nh)\) arithmetic in the worst case. Replay needs the hull and one point, costing \(O(N\log N+h)\).
