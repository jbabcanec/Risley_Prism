# Additional one-prism exclusions

The two estimates below apply to the [December prior](../../proof_search_2026_12_03/TARGET.md). They allow arbitrary translation, all slots, any admissible launch, stationary motors and partial trajectories. They use the full analytic one-prism oval, regardless of whether travel is valid at every unobserved angle. The derivation uses [the existing one-active optical reduction](../../window_inverse_2026_12_22/hull.md). Numerical inequalities are replayed in [annulus.py](annulus.py) and [solver.py](solver.py). These are ordinary mathematical proofs with exact arithmetic checks, without Lean verification here.

## A fixed-width annulus

**Every one-active trace lies within 0.5 mm of some circle of radius below 46 mm.** In particular a cloud fitting at \(e\) must lie in an annulus of half-width \(e+0.5\) about one common center.

Write \(a\) for the rotating unit face direction, \(q\) for the incident transverse momentum and \(p\) for position at the nominal exit with the wedge flattened. Then \(|q|\le.05\), \(|p|\le9.4\), \(c=a\cdot q\), \(r\le.325\) is face tangent and \(n\le1.55\) is glass index. Set
\[
 u=r(n-1),\quad h=\sqrt{n^2-|q|^2},\quad I=h-rc,\quad
 S=\sqrt{I^2-(1+r^2)(n^2-1)},\quad K=(n+1)/(I+S),\quad b=uK.
\]
For downstream nominal lengths \(d_m\) at indices \(m\), including air and all flat plates, let \(D=\sum d_m\in[20,236]\) mm. A repeated index can contribute multiple terms. Set
\[
 G_m(c)=(m^2-|q|^2-2bc-b^2)^{-1/2},\quad
 F_m(c)=K(c)G_m(c),\quad L=(p\cdot a)/(1-rc/h).
\]
Relative to \(p\) the displacement is \(B a+Jq\), where
\[
 B=u\big(\sum d_m F_m(c)-rL F_1(c)\big),\qquad
 J=\sum d_m G_m(c)+rL(1/h-G_1(c)).
\]
Indeed the tilted plane adds \(rL\) to the glass travel and subtracts exactly that much from downstream air. The transverse outgoing momentum is \(q+b a\).

Differentiate in **\(c\)**. The previous bounds give \(.97<K<1.051,\ S>.89,\ I<1.57,\ h>.998,\ G_m\le1/.971\). The derivative formulas are
\[
\begin{aligned}
 K'&=rK/S,& K''&=r^2K(1+I/S)/S^2,\\
 M&=b+(c+b)b',&G_m'&=M G_m^3,\\
 G_m''&=(2b'+(b')^2+(c+b)b'')G_m^3+3M^2G_m^5.
\end{aligned}
\]
Denote the absolute upper bounds on \(G_m',F_m,F_m',F_m''\) from these formulas by \(g',f,f',f''\) respectively. The checker obtains \(f<1.084\), \(f'<.65\), \(f''<1.1\). Define
\[
 R=u\sum d_m F_m(0),\quad
 v=u\big(q\sum d_m F_m'(0)-r p F_1(0)\big),\quad
 J_0=\sum d_m G_m(0).
\]
Here \(.625uD<R<46\). The lower bound uses \(G_m(0)\ge1/1.55\). With \(Q=.05\), Taylor expansion and the exact denominator of \(L\) give
\[
\begin{aligned}
 |B-R-v\cdot a| &\le u\left(D f''Q^2/2+
       9.4rQ\frac{f'+fr/.998}{1-rQ/.998}\right),\\
 |(J-J_0)q| &\le Q\left(Dg'Q+\frac{9.4r}{.971(1-rQ/.998)}\right).
\end{aligned}
\]
The second inequality uses the positivity of both \(1/h\) and \(G_1\). For the center \(p+J_0q+v\), the idealized offset \((R+v\cdot a)a-v\) has squared norm \(R^2+|v|^2-(v\cdot a)^2\). Its radial excess is at most
\[
 |v|^2/(2R)\le \frac{u(f'QD+9.4rf)^2}{2(.625)D}.
\]
This last bound is convex in \(D>0\), so the largest value occurs at 20 or 236. The sum of all three bounds is below .5 mm by rational evaluation.

**Center search.** Around one observed point, all possible centers lie in a square of half-width \(46+e+.5\). On any subsquare of half-width \(h_s\), distances to a fixed point change by at most \(1.5 h_s\) from those at its center. Thus the maximum must not exceed \(46+e+.5+1.5h_s\) there, and the range of distances must not exceed \(2(e+.5)+3h_s\). Integer square roots give outward bounds. If all subsquares are rejected there is no one-wedge solution. The solver may use up to 128 points for this exclusion. Dropping constraints for the exclusion only enlarges the set of candidate centers. A surviving box, depth cap or node cap yields no conclusion. Every positive fit still uses the entire cloud.

## Long straight chords

The earlier normalized representation is \(F=o+\lambda(g a+j q)\) with \(0<\lambda<43\). Here derivatives are taken with respect to the face angle in radians. The existing gain bounds give
\[
 .819<g<1.576,\quad |g'|<.217,\quad |g''|<.236,\quad
 |j'|<.739,\quad |j''|<.787 .
\]
In the rotating frame the normalized velocity components satisfy \(|v_1|<.255,\ |v_2-g|<.037\). The normalized acceleration has \(-u_1>g-.276,\ |u_2|<.474\). For \(g\in[x,x+.005]\) the radius of curvature therefore satisfies
\[
 \rho=\frac{\lambda |v|^3}{\det(v,u)}
 \le\frac{43\big(.255^2+(x+.005+.037)^2\big)^{3/2}}
 {(x-.037)(x-.276)-.255\cdot.474}<105\ \mathrm{mm}.
\]
The checker covers the entire interval in steps of .005 and checks positive denominators before squaring.

The full oval lies in the disk of radius \(R=105\) tangent at **any** point \(F(\alpha)\) with outward unit normal \(a(\alpha)\) and center \(F(\alpha)-R a(\alpha)\). To see this, parametrize by the outward normal angle, which makes one strictly increasing turn by the [support theorem](../../count_frontier_2026_12_23/rank/Oval.md). Compare to another normal \(\beta\) using the lift within \(\pi\) of \(\alpha\). The projection of \(F(\beta)-F(\alpha)\) onto \(a(\beta)\) equals
\[
 \int_\alpha^\beta \rho(u)\sin(\beta-u)\,du
 \le R(1-\cos(\beta-\alpha)).
\]
For decreasing integration both the sine and the integration direction change sign. This bounds the support in every direction by the disk's support, giving the inclusion.

For targets \(A,B\) at distance \(2h\), midpoint \(M\), and another target \(P\) with \(|P-M|\le d\), take the touching point on the oval covering \(P\). Its tangent disk center is at least \(R-e-d\) from \(M\), while both \(A,B\) lie within \(R+e\) of that center. The parallelogram identity gives
\[
 h^2+\max(0,R-e-d)^2\le (R+e)^2.
\]
For the square in the benchmark \(h=30\), \(d=0\) and \(e=.61\), so this fails. The actual solver checks convex hull edges and nearby observed points.

## Collinear exact contacts

For a collinear sorted target, two consecutive points at separation \(2e>0\) separate the radius-\(e\) disk union into two portions touching at just their midpoint. A continuous trajectory covering targets on both sides while staying in the union must contain this midpoint. Three such gaps force three distinct collinear points on a strictly convex oval, which is impossible. This test excludes a single wedge for the 12-point chain. It does not settle existence with two or three wedges.
