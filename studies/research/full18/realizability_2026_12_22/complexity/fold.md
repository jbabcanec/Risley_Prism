# A sharp lower bound on the number of essential readings

## Result for a common scanner

Fix any positive rational coordinate tolerance \(\epsilon\), for example
\(0.01\) mm. Use the December prior, all eighteen unknowns, and assigned
timestamps. There exist constants \(c>0\), \(T<\infty\) and a fixed positive
integer \(C\) such that for every sufficiently large \(N\) there is a record
of \(N+O(1)\) readings with the following properties.

* All times are distinct multiples of \(1/(CN^2)\) in \([0,T]\).
  The observed coordinate pairs are rational with \(O(\log N)\) bits each.
* No scanner fits the full record even at coordinate tolerance
  \(\epsilon+c/N^2\).
* There are \(N\) designated readings. Removing **any one** of them leaves
  a record with a strictly physical scanner fitting every remaining
  coordinate at tolerance \(\epsilon-c/N^2\).

Consequently even a subset preserving just the existential NO answer can
require arbitrarily many readings. For the two-tolerance version, any
subset that must rule out fits at \(\epsilon\) whenever the full record
has none at \(\epsilon+\eta\) can require \(\Omega(\eta^{-1/2})\) rows
at fixed span. Choose \(N=\lfloor\sqrt{c/\eta}\rfloor\) for small
\(\eta\). This lower bound applies also to the ordered unknown-step clock
with the original integer indices and normalization retained. One may add
a fixed final tick at \(T\) with a broad compatible reading if the endpoint
must be pinned. The theorem concerns row deletion. It gives no general
time lower bound on algorithms that inspect the full input or compute
other sufficient statistics.

The proof uses a local inverse, compactness and one rotating output with
a moving maximum. It requires neither generic global identifiability nor
any theorem about transcendence. The constants are existential. The proof
does not put the example inside a prespecified short deadline.

## 1. Use measured coordinates as a local chart

For December the optical formula extends analytically through violations
of the two travel inequalities. We call the resulting position \(F\).
At physical exposures it equals the required position. The angular bounds
in the [rational check](../check_transfer.py) keep incidence, the
transmitted radical and the axial components positive at **all** phases
independently of the ray positions. There are no poles from negative
travel lengths. Thus this extension exists in a neighborhood of the
compact prior, taking starting phases modulo a turn. With the phases
held independent, its position is an analytic function on the phase
torus and the static parameters. In particular the time derivative of
each coordinate has a finite uniform bound \(L\) throughout the prior.

Let \(A\) be the eighteen scalar coordinates at the nine times
\(0,1/20,\ldots,8/20\). The [rank certificate](rank.py) establishes
that its Jacobian determinant is nonzero somewhere. Analyticity on the
connected prior interior implies that points of full rank are dense.
Here the use of the analytic extension avoids any need to prove that
everywhere-physical hardware is connected.

We first specify an open region in which to choose a full-rank scanner.
Let \(P(\xi,\phi)\) denote the horizontal spot for static parameters
\(\xi\) and three independent phases \(\phi\) in turns. Take normal
centered launch, all wedge tangents equal to a small positive \(r\),
indices \(n_j>1\) in the interior, and interior distances
\((G_1,G_2,G_3)=(g,g,d)\). Then

\[
 P(\xi,\phi)=r\sum_{j=1}^3 a_j\cos(2\pi\phi_j)+O(r^2),\qquad
 a_j=(n_j-1)\left[G_j+\sum_{k>j}(3/n_k+G_k)\right]>0 .
\]

Indeed the first-order transverse kick is
\(r(n_j-1)(\cos(2\pi\phi_j),\sin(2\pi\phi_j))\). Each subsequent
glass segment contributes three times the incident transverse momentum
divided by its index. Each air segment contributes its length times
outgoing momentum. At zero wedge the centered spot and transverse momentum
vanish, so the varying axial lengths do not alter the first order.
The remainder is uniform with two angular derivatives by analyticity
and compactness.

The limiting function \(P/r\) has a nondegenerate maximum at zero.
The implicit function theorem yields a critical phase with negative
definite angular Hessian for sufficiently small positive \(r\). This
persists on an open hardware neighborhood. All rays in that neighborhood
are strictly physical for every phase, by compactness and strictness
at the flat centered apparatus. The neighborhood can make the spots
uniformly small, if desired.

Choose a full-rank point there. Its local image under \(A\) is open.
Choose a value in that image avoiding the image of critical points and
the prior boundary. These two images are null by Sard's theorem and
the lower dimension of the boundary. Include any phase chart cuts by
viewing phases directly on the torus. The fiber is compact and discrete,
hence finite. After restricting to a smaller open ball \(U\) of values,
all preimages are accounted for by finitely many analytic inverse
branches \(\theta_j(w)\), \(w\in U\). This follows from local inversion
on disjoint neighborhoods of the fiber and compactness of their
complement. Keep branch \(0\) in the special open region above.

## 2. Suppress alternative trajectories without assuming uniqueness

For each branch let \(E_j\subset U\) be the relatively closed set where
its two-coordinate trajectory equals branch 0 throughout \([0,1]\).
Choose a value \(w_0\) outside all the relative boundaries of these
finitely many closed sets. This is an open dense restriction. Also
choose the three rates \(v\) of branch 0 rationally independent. This
removes only countably many hyperplanes in the local hardware chart.

For each branch with \(w_0\notin E_j\), one rational time in \([0,1]\)
distinguishes the two trajectories in some coordinate by a positive
amount. Add a fixed small interval about the branch 0 reading at that
time in each coordinate. Shrinking \(U\) around \(w_0\) makes all these
tests reject the offending branches with strict slack and accept
branch 0 with strict slack. For each remaining branch, trajectories
agree with branch 0 for all \(w\) in the smaller neighborhood on
\([0,1]\), hence for every real time by analyticity. All of this
allows competitors with invalid travel on the extension. Excluding
them together with valid competitors only strengthens the negative
conclusion.

These auxiliary intervals and other intervals below can be imposed
with one uniform tolerance. To impose the rectangular condition
\(\ell\le F(t)\le u\) with each side length at most \(2\epsilon\),
use two provisional readings with centers \(\ell+(\epsilon,\epsilon)\)
and \(u-(\epsilon,\epsilon)\). At tolerance \(\epsilon+s\) their
intersection is exactly the rectangle expanded by \(s\) at each face.
Negative \(s\) shrinks it. We remove equal times in the last step.

## 3. Prove that a maximum moves along a free coordinate

At \(w_0\), let \(\phi_*\) be the critical phase from section 1 and
\(H\) its negative definite angular Hessian. The three-by-eighteen
derivative of the rates \(v(w)\) has rank three, since the rates are
three hardware coordinates and the inverse chart has invertible
derivative. Therefore one scalar coordinate of \(w\), relabeled \(z\),
has rate derivative \(d=\partial_z v\) satisfying
\(v^{\mathsf T} H d\ne0\). Translate \(w_0\) to the origin and write
\(w=(u,z)\) with \(u\) the other seventeen coordinates. Put

\[
 f(z,t)=P\left(\xi(0,z),\alpha(0,z)+t\,v(0,z)\right)
\]

where \(\alpha\) is the starting phase. In the next display derivatives
of \(f\) are evaluated at \(z=0\), and derivatives of \(P\) at the
current phases and the base static setting. The chain rule gives

\[
 \frac{f_z}{t}=P_\phi d+O(t^{-1}),\quad
 \frac{f_{zt}}t=v^{\mathsf T}P_{\phi\phi}d+O(t^{-1}),\quad
 \frac{f_{zz}}{t^2}=d^{\mathsf T}P_{\phi\phi}d+O(t^{-1}).
\]

All errors are uniform in phase. The continuous flow with rates \(v\)
has dense positive tails on the torus. For completeness, averaging a
nonconstant Fourier monomial of integer frequency \(k\) gives a
quantity tending to zero because \(k\cdot v\ne0\). Uniform approximation
of continuous functions by trigonometric polynomials gives the spatial
mean for every continuous function. A nonnegative bump in any open
set therefore forces arbitrarily late visits.

Choose times \(t_n\to\infty\) with phases tending to \(\phi_*\).
On a small fixed interval of offsets \(s\) around zero, the displayed
quantities at \(t_n+s\) converge uniformly to their leading expressions
at \(\phi_*+sv\). The first limiting expression vanishes at zero
and has nonzero derivative there by the choice of \(d\). The second
stays away from zero and the third is negative on a sufficiently short
interval. Thus at a **single finite** \(t_*>2\) there is a zero of
\(f_z(0,t_*)\) with \(f_{zt}\ne0\) and \(f_{zz}<0\).
Fix this time from now on. It does not depend on the record length.

The implicit function theorem produces \(t(z)\) near zero with
\(f_z(z,t(z))=0\), \(t(0)=t_*\) and
\(t'(z)=-f_{zz}/f_{zt}\ne0\).
Choose \(a>0\) sufficiently small that the segment \([-a,a]\)
of this coordinate is contained strictly inside the chart at \(u=0\),
that \(a<\epsilon\), and that for some \(\kappa>0\)

\[
  -2\kappa\le f_{zz}(z,t(z'))\le-\kappa
       \quad (|z|,|z'|\le a).
\]

Then all \(t(z)\) lie above 1 and below a fixed integer \(T\) with
positive margins. Their separation is at least a positive constant
times the separation of their arguments. Reduce \(a\) further so
that variation of either output across this segment at the same time
is less than \(\epsilon/2\) uniformly on \([0,T]\).
Let \(B\ge1\) bound the Lipschitz constant of the horizontal output
in the observation coordinates in the max norm on a closed rectangular
neighborhood of this segment for \(0\le t\le T\).

## 4. Force many separate indispensable inequalities

For each large \(N\) put

\[
 \Delta=2a/N,\qquad z_i=-a+(i-1/2)\Delta,\qquad t_i=t(z_i),
 \qquad h=\kappa\Delta^2/8,\qquad b=h/(8(1+B)).
\]

Write \(P_i=f(z_i,t_i)\). Taylor's theorem on the segment gives

\[
  \tfrac12\kappa(z-z_i)^2\le P_i-f(z,t_i)
       \le \kappa(z-z_i)^2 .
\]

Use the paired interval construction from section 2 at the nine anchor
times to impose \(\|u\|_\infty\le 2b\) and \(|z|\le a\).
Keep the auxiliary tests. At each \(t_i\) add **one** designated
reading whose horizontal center is \(P_i-3h-\epsilon\) and whose
vertical center equals the vertical spot of branch 0 at \((0,z_i)\).

At tolerance \(\epsilon+b\), every candidate has
\(\|u\|_\infty\le3b\) and \(|z|\le a+b\). For large \(N\) all
these values belong to the chosen chart and the auxiliary tests leave
only trajectories identical to branch 0. Clamp \(z\) to the segment.
There is a center within \(\Delta/2\) of the clamped value. At that
row the actual horizontal output is at least \(P_i-2h-3Bb\), exceeding
\(P_i-3h+b\) because \(h>(3B+1)b\). This proves impossibility, even
for the mathematical extension.

Delete designated row \(i\). The scanner at \((0,z_i)\) is strictly
physical at every phase. At tolerance \(\epsilon-b\) it passes the
anchors since \(b<\Delta/2\) for large \(N\), and passes the auxiliary
tests by fixed slack. At every other designated row \(j\), the loss
from the maximum \(P_j\) is at least \(4h\), enough to satisfy the
upper face. The opposite horizontal face and both vertical faces
hold by the variation bound and \(b,h\to0\). Thus the same statement
holds upon deleting any one of the designated rows.

## 5. Rational data and distinct times

We have \(b=b_0/N^2\) with \(b_0>0\) independent of \(N\). Round the
times and data to the grid of denominator \(CN^2\) for one sufficiently
large fixed integer \(C\). The finite anchor list uses only a bounded
number of adjacent grid ticks per original timestamp. At zero use
consecutive ticks starting at zero. Designated times are separated by at least a
constant times \(1/N\) and stay away from the anchor block. Thus all
times can be made distinct, inside \([0,T]\), changing each by at most
a fixed multiple of \(1/(CN^2)\). If desired, include a compatible
endpoint reading at the integer \(T\) as in the statement.

The residual change is bounded by \(L\) times the time change plus
the data rounding error, uniformly even for scanners that become
nonphysical at an unrounded time. This last point is why the negative
argument used the extended map throughout. Choose \(C\) large enough
that the change is less than \(b/2\). The positive witnesses remain
physical at every phase. A common smaller rational \(c\in(0,b_0/2)\)
now gives the stated separation. All coordinates and times stay in
bounded ranges. Numerators and denominators need only \(O(\log N)\)
bits. With the last tick pinned, stretching the clock to fill the
deadline by scaling down all rates gives the ordered grid corollary.

The [arithmetic companion](fold.py) checks the rank input and the rational
separation inequalities. Its mesh routine computes the required rounding
precision given valid chart constants. The analytic argument establishes
the open chart and the moving maximum without testing a collection of scans.
