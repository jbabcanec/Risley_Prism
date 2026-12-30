# Exact reachability on a rational clock

Fix the ordered three-prism, full-vector Snell model and its closed eighteen-coordinate prior. A record consists of finitely many exact rational triples \((t_i,x_i,y_i)\) with \(t_i\) in seconds from the scanner's specified phase origin, and a rational \(\epsilon\geq0\). The question is whether one scanner has a physical trace at every listed time and satisfies both coordinate error bounds there. An exact algebraic formula describes this query at *any* such finite schedule. A finite decimal is a rational input. Strict path conditions apply at the listed times.

## The native speed chart stays fixed

Let \(D\) be the least common multiple of 20 and the reduced denominators of all timestamps. Write \(M=D/20\), \(k_i=Dt_i\in\mathbb Z\), and let
\[
  v=\tan(\pi N/20), \qquad z=(1+i v)/(1-i v).
\]
Here \(N\in[-7/2,7/2]\) is one rotor's speed in cycles per second. Thus \(z=\exp(2\pi iN/20)\) and \(|\arg z|\le 7\pi/20 < \pi/2\). This speed chart has the same four fixed-degree endpoint polynomials for every schedule when counted together with wedge, phase and beam caps. In particular, the physical scanner recovered from a chart point has \(N=(20/\pi)\arctan v\) for every \(D\).

For \(M=1\) take \(w=z\). Otherwise introduce a unit complex number \(w\), impose \(w^M=z\), and require
\[
  \operatorname{Re}(w^{2^j})>0
     \quad (0\le j\le\lfloor\log_2 M\rfloor).
\]
These strict tests select precisely \(w=\exp(2\pi iN/D)\). To see this, let \(\theta=\arg w\in(-\pi,\pi]\). The first test gives \(|\theta|<\pi/2\). If \(|2^{j-1}\theta|<\pi/2\), doubling keeps \(2^j\theta\) in \((-\pi,\pi)\), where positive cosine implies \(|2^j\theta|<\pi/2\). With \(L=\lfloor\log_2 M\rfloor\) this gives \(|M\theta|<\pi\). The power equation now forces \(M\theta=\arg z\). Conversely, for the desired root, each tested angle satisfies \(2^j|\theta|\le M|\theta|\le7\pi/20\). Both physical speed endpoints pass every strict test.

The complex clock equations have rational coefficients. The Cayley rotation \((c,s)=(1+i t)/(1-i t)\), regarded as a real pair, is uniquely characterized by \(c+ts=1,\ s-tc=t\). Multiplication and squaring of real pairs are quadratic. Both \(w^M\) and all \(w^{k_i}\) share the powers \(w,w^2,w^4,\ldots\). Negative ticks use conjugation and zero uses one. With \(p=\tan(\pi\phi/360)\) and \(r=\tan(\pi a/180)\) for the initial phase \(\phi\) and signed wedge angle \(a\) in degrees, the instantaneous slope at time \(t_i\) is
\[
  u_i = r\,\frac{1+i p}{1-i p}\,w^{k_i}.
\]
The initial phase stays referenced to zero even for schedules starting far away. Dropping observations and rebuilding \(D\) preserves the prior and the physical trace of each retained observation at each fixed scanner.

## A quadratic optical graph with the physical branch

Let \(s\) be the pair of beam slopes and \(b\) the source's transverse position. Introduce incident unit direction \((q,Z_0)\) by \(q=sZ_0\), \(|q|^2+Z_0^2=1\), \(Z_0>0\). The first flat entrance point is \(p_0=b+6s\). For each prism with entrance point \(p\), incoming external transverse momentum \(q\), exit slope \(u\), and index \(n\), introduce the internal positive axial momentum \(H\), outgoing unit direction \((Q,Z)\), exit point \(e\), and positive glass and air flight parameters \(\alpha,\beta\). With \(\ell=g,g,d\) for the successive prisms, the equations are
\[
\begin{aligned}
 H^2+|q|^2 &= n^2, &
 |Q|^2+Z^2 &=1, &
 Q-q+u(Z-H)&=0,\\
 e &=p+\alpha q, &
 \alpha H &=3+u\cdot e, &
 \beta Z &=\ell-u\cdot e,\\
 p'&=e+\beta Q.
\end{aligned}
\]
The strict conditions are \(H,Z,\alpha,\beta>0\), \(H-u\cdot q>0\), and \(Z-u\cdot Q>0\). Advance with entrance point \(p'\) and transverse direction \(Q\). All equations are quadratic or linear after introducing the instantaneous slope and each exit point.

The flat entrance and \(H>0\) determine the glass direction. At the exit, the Snell tangency equations intersect an affine normal line with the unit sphere. The outgoing normal sign chooses the transmitted simple root, excluding the tangent double root. The positive incoming normal determines \(\alpha=(3+u\cdot p)/(H-u\cdot q)\); then \(Z>0\) determines \(\beta\). Requiring both flights positive enforces forward crossing order. These facts give equivalence to physical vector tracing in each direction, by induction over the ordered prisms. Distinct times have separate rays sharing one physical scanner. Equal times share the same screen variables and every observation there imposes its own inclusive band.

The glass interval is exactly \([13/10,9/5]\), as in the coupled-vector prior. The angular chart limits are closed. The other native inverse charts are \(a=(180/\pi)\arctan r\), \(\phi=(360/\pi)\arctan p\), and \(\beta_{\rm beam}=(180/\pi)\arctan s\) coordinatewise. An algebraic witness in chart coordinates therefore specifies an exact physical scanner.

## Testing algebraic angular limits using rational gates

Each angular limit \(c>0\) has an even polynomial \(P(x)=\operatorname{Re}(1+i x)^q=S(x^2)\) and a rational isolating interval \((L,U)\subset(0,\infty)\). The root index and isolation are checked by Sturm arithmetic. The roots are simple because \(\operatorname{Re}(1+i x)^q=(1+x^2)^{q/2}\cos(q\arctan x)\). Write \(\sigma=\operatorname{sign}P(L)\). For all chart coordinates \(x_1,\ldots,x_s\) sharing this cap, compute
\[
 T=\max\{L^2,x_1^2,\ldots,x_s^2\}.
\]
Their full closed prior condition \(|x_j|\le c\) is equivalent to the pair of weak inequalities \(T\le U^2\), \(\sigma S(T)\ge0\). Indeed \(S\) has just one root \(c^2\) in \([L^2,U^2]\), changes sign there, and has the reference sign at \(L^2\). The lower clipping handles coordinates at *any* smaller conjugate. For example \(\tan(7\pi/40)\) is the fourth positive root of its speed polynomial; testing its sign on the entire interval from zero would discard valid speeds. At the true cap the product is zero and the endpoint is included.

Each scalar maximum \(m=\max(a,b)\) uses \(m\ge a\), \(m\ge b\), and \((m-a)(m-b)=0\). Horner evaluation of \(S(T)\) uses quadratic gates. A rational chart yields entirely rational angular-prior witnesses, even though the prior endpoints are irrational. This lets an independent checker verify rational ray solutions using only rational arithmetic.

## Size and replay

Write \(K\) for the number of rows, \(U\) for the distinct ticks, and \(B=\operatorname{bitlength}(\max(1,M,\max_i|k_i|))\). For fixed three prisms the shared graph has \(O(B+K+\sum_{k\in U}\operatorname{popcount}(|k|))\) variables and atoms, each of degree at most two and bounded monomial count. The binary lengths of the original rational coordinates and error bound control the sizes of their coefficients. Timestamp binary lengths control \(D\) and the gate count. A compact description of a large power can still be expensive to solve. The size bound concerns graph construction and representation.

Run the exact replay from the repository root with

~~~text
python -S -B research/full18/total_decision_2026_11_18/clock_check.py
~~~

The check constructs a rational moving tilted first prism with off-axis illumination and two refracting flat slabs. It derives the screen directly from the separate glass and air displacements, then verifies a rational assignment to every graph atom. Separate Sturm and primitive-element checks compare the cap predicates at rational points and all eight signed algebraic endpoints. Other checks cover negative and repeated times, zero tolerance, a wrong fourth root with positive real part, an altered repeated observation, and an 84-bit denominator. [Graph compiler](optical_graph.py) · [Reproducible checks](clock_check.py) · [Original vector equations and priors](../theory/global_inverse_completeness.md)
