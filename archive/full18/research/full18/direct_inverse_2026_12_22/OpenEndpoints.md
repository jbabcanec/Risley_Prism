# What survives without analytic endpoints?

23 December 2026 · [Verified segment theorem](LineAnalytic.md) · [Research review](Review.md)

**Additional written argument.** The [checked theorem](LineAnalytic.lean) gives a covering chord for a compact convex set when the map is continuous and analytic on every open segment. Ordinary scalar factorization can also be recovered, even on a noncompact convex set. The proof below uses compactness of a space of order relations. The final example shows why one cannot demand that the outer curve be locally injective under these weaker hypotheses. This note is outside the Lean replay.

## The statement

Let \(K\) be a nonempty convex subset of a real normed space. Let \(F:K\to\mathbb R^2\) be continuous with empty-interior image and analytic on the open parameter interval of every segment in \(K\). Then there exist continuous maps
\[
       g:K\to\mathbb R,\qquad Q:g(K)\to\mathbb R^2,\qquad F=Q\circ g .
\]
For compact \(K\), every path joining a minimum to a maximum of \(g\) covers the whole drawing. The proof uses the closed-segment result only on finite polytopes contracted into their own relative interiors.

## 1. An order that respects all the chords

Consider the compact product \(\{0,1\}^{K\times K}\). Seek a total preorder \(\preceq\) on \(K\) such that
\[
             x\preceq z\preceq y\quad\Longrightarrow\quad F(z)\in F([x,y]).
\]
All requirements are closed. Reflexivity, totality and transitivity are conditions on finitely many comparison bits at a time. For each triple where the image incidence fails, forbid the specified pair of comparisons.

To satisfy finitely many conditions, take the convex hull \(P\) of all points they mention. For nonempty \(P\), choose a relative interior point \(o\) and set \(S_a(x)=(1-a)x+ao\) for small \(a>0\). Each segment in \(S_a(P)\) can be prolonged slightly at both ends within \(P\), so the checked closed-segment factorization applies to \(S_a(P)\). Any forbidden incidence persists for small \(a\). Otherwise there would be \(a_n\downarrow0\) and parameters \(t_n\in[0,1]\) with
\[
 F(S_{a_n}(z))=F(S_{a_n}((1-t_n)x+t_ny)).
\]
A convergent subsequence of the parameters and continuity contradict the original failure. Since only finitely many failures are imposed, one small \(a\) works for all. Order the finitely many points by their scalar values after contraction. The intermediate value theorem on the contracted chords respects every imposed exclusion. Assign all unspecified comparison bits arbitrarily. Compactness now supplies a simultaneous preorder.

## 2. A metric on the ordered quotient

For the unordered endpoints \(x,y\), let \(I(x,y)\) denote their closed order interval, including all ties. Set
\[
       d(x,y)=\operatorname{diam} F(I(x,y)).
\]
It is finite because the incidence property gives
\[
     \|F(x)-F(y)\| \le d(x,y)\le\operatorname{diam} F([x,y]).
\]
In particular \(d(x,x)=0\). An interval between extreme points is the union of the two intervals cut at a middle point, with a common image value. This proves the triangle inequality for a middle point. If the third point is outside the interval, inclusion proves the inequality. Thus \(d\) is a pseudometric, monotone under interval inclusion.

The zero-distance classes are order convex. Collapsing them gives a totally ordered metric space \(M\). Write \(p:K\to M\) for the projection. The upper bound on \(d\) and continuity at each \(x\) make \(p\) continuous, since all points of \([x,y]\) stay near \(x\) as \(y\to x\). The lower bound gives a 1-Lipschitz map \(\bar F:M\to\mathbb R^2\) with \(F=\bar F\circ p\).

The metric space \(M\) is connected. Strict order rays are metric open by monotonicity of \(d\). Between any two classes \(a,b\), take a chord in \(K\) joining representatives. Its projected image contains the order interval between them by connectedness. That interval is a closed subset of the projected compact chord, hence compact.

## 3. A real coordinate

For completeness, \(M\) is separable even if the source space is not. Fix \(o\in M\). For each positive integer \(n\), move right from \(o\) in successive steps of distance \(1/n\) while possible. If a point to the right lies at distance at least \(1/n\) from the current point, the distance function on connected \(M\), set to zero on the left of the current point, takes the value \(1/n\). This function is continuous by the open-ray property and the metric bound at the current point. The next point is therefore available. If the process continues indefinitely, the sequence cannot have a right upper bound, since a compact order interval cannot contain infinitely many points pairwise separated by \(1/n\). Do the same to the left. Monotonicity gives a countable \(1/n\)-net, including any final tail of length less than one step. The union over \(n\) is dense.

Enumerate a dense sequence \(a_j\) with repetitions if needed. Define
\[
 u_j(x)=
 \begin{cases}
  \min(1,d(x,a_j)) & x\ge a_j,\\
  -\min(1,d(x,a_j)) & x<a_j .
 \end{cases}
 \qquad H(x)=\sum_{j\ge1}2^{-j}u_j(x).
\]
Each summand before weighting is nondecreasing and 2-Lipschitz by the triangle inequality and monotonicity on intervals. The series converges uniformly. If \(x<y\), some \(a_j\) is sufficiently close to \(x\) that \(u_j(y)>u_j(x)\), so \(H\) is strictly increasing. Its inverse on its image is continuous. Indeed on every compact order interval it is a homeomorphism onto its image, and such intervals cover a relative neighborhood of each image point by choosing points on either side when they exist. The singleton case is immediate. Take \(g=H\circ p\) and \(Q=\bar F\circ H^{-1}\).

## 4. A sharp endpoint obstruction

On \([0,1]\), set \(F(0)=0\) and
\[
 F(t)=t(\sin(1/t),\sin(2/t)),\qquad t>0.
\]
The image is thin by a countable exhaustion by compact smooth arcs and the origin. The zeros \(t_n=1/(n\pi)\) approach zero. On \((t_{n+1},t_n)\) the ratio of second to first component equals \(2\cos(1/t)\), strictly monotone there. Thus \(F\) is one-to-one on each such interval.

If a continuous scalar factorization had an outer curve locally one-to-one at \(g(0)\), continuity would force \(g(t_n)=g(0)\) for all sufficiently large \(n\). Yet \(g\) would have to be continuous and injective, hence strictly monotone, between two consecutive zeros. Equal endpoint values are impossible. Ordinary factorization survives, for example with \(g(t)=t\), while the stronger branch conclusion fails.
