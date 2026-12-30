# From one-wedge derivative bounds to a global support theorem

[Optical reduction and original estimates](../../window_inverse_2026_12_22/hull.md) · [Arithmetic checks](../../window_inverse_2026_12_22/convexity.py) · [Scalar gains](OvalBounds.lean) · [Global support](OvalSupport.lean) · [Lean log](OvalSupport.log)

The singular-value exclusion requires every spot on a one-active trace to have a line through it supporting the entire trace. A local curvature bound alone does not supply this global property. The argument also needs the number of turns of the tangent. The two Lean modules give that step and supply the exact support predicate used by the [spectral proof](SingularBounds.lean).

## Verified starting point

In radians write \(a(\phi)=(\cos\phi,\sin\phi)\) and \(a_\perp=a'\). The structure OvalGains assumes the trace is a subset of

\[
 F(\phi)=o+\lambda(g(\phi)a(\phi)+j(\phi)q)
 \quad\text{for }0\le\phi\le2\pi ,
\]

where \(\lambda>0\), \(\|q\|\le0.05\) and \(o\) is arbitrary. It takes twice differentiable scalar gains with explicit first and second derivatives. The gains and first derivatives are periodic. Its five scalar hypotheses are

\[
 g\ge .819,\qquad |g'|\le .217,\qquad |g''|\le .236,\qquad
 |j'|\le .739,\qquad |j''|\le .787 .
\]

Each condition is uniform over the real phase line. The scale in the optical reduction is \(A r(n-1)\). It may be arbitrarily small and positive. The trace may use only part of the oval, repeat visits or reverse direction.

## Verified implications

In the rotating frame the velocity components divided by scale are \(a_1=g'+j'(q\cdot a)\) and \(b_1=g+j'(q\cdot a_\perp)\). The normalized acceleration components are \(c_1=g''-g+j''(q\cdot a)\) and \(d_1=2g'+j''(q\cdot a_\perp)\). Lean verifies the differentiation and checks \(b_1>0\) and \(a_1d_1-b_1c_1>0\). The rounded constants already give both signs. For example \(|a_1|\le .255,\ |d_1|\le .474,\ b_1\ge .78,\ -c_1\ge .54\) suffice. The original sharper numerical determinant estimate is unnecessary for this argument.

The converter OvalGains.data constructs an OvalData record. Write \(A,B,C,D\) for the **scaled** velocity and acceleration components in this frame. Then \(A'=C+B,\ B'=D-A\). The global normal angle

\[
 \alpha(\phi)=\phi-\arctan(A/B)
\]

obeys \(\alpha'=(AD-BC)/(A^2+B^2)>0\) and \(\alpha(\phi+2\pi)=\alpha(\phi)+2\pi\). In particular the tangent makes one turn.

For a fixed time \(t\), project the trace onto \((\cos\alpha(t),\sin\alpha(t))\). Its derivative at \(s\) is

\[
 -\frac{B(s)}{\cos(\arctan(A(s)/B(s)))}\sin(\alpha(s)-\alpha(t)).
\]

From \(t\) to \(t+2\pi\) this projection first decreases and then increases to its original value. To compare a point \(s\) to the starting point, use monotonicity on the first interval if the angle difference is at most \(\pi\), and on the second interval otherwise. Periodicity handles a point \(s<t\). Thus the starting point supports the whole trace. The public theorem oval_gains_supported returns, for every chosen spot, a unit normal whose dot product is maximal at that spot.

## Remaining optical dependency

The conversion from arbitrary physical hardware to the scalar representation, periodic regularity of its gain functions and the five numerical uniform bounds is supplied separately by the optical derivation and arithmetic checks. Those prior steps are not formalized in these Lean modules. No proof of strict uniqueness of the supporting point is needed by the strict-margin singular-value test. The code proves the non-strict supporting inequality at every point.

From this folder run the two checked modules together with a built Lean 4.33.0 Mathlib tree.

~~~powershell
python -B verify_oval.py --mathlib-root PATH_TO_BUILT_PROJECT
~~~

The current project build can also be detected locally without the flag.
