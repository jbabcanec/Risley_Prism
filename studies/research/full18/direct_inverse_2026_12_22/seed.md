# A geometric coordinate system for a partial scan

Consider a nonconstant finite segment in the December coupled vector Snell model. Suppose the entire curve is visible, both ends have distinct, unique preimages, the derivative never vanishes, all travel inequalities are strict, and any multiple points consist of finitely many transverse crossings. These hypotheses let one follow a stroke geometrically. At a crossing the continuation has the same tangent line. Starting at either end fixes an orientation. Reversal is a discrete ambiguity.

**Local result.** For generic settings on each open active-slot stratum, positions at a few generic fractions of the *geometric length* of this trace determine all the effective parameters locally. A triple needs ten positions. The inverse is also locally Lipschitz in Hausdorff distance between full traces in the same model chart. There is no supplied clock, and no assumption that motor phases advance proportionally to distance drawn.

A station means a location measured along a complete stroke from its visible end. Ten arbitrary unordered dots do **not** constitute ten such measurements. The theorem uses exact geometry. It supplies neither a global search strategy nor a lower bound on the usable measurement precision.

## Effective parameters and a normal minor

Let \(S\) be the set of active slots among the three physical locations, \(k=|S|\). Use a positive slope, an initial direction and a signed angular advance for each active wedge. Keep three indices, two axial lengths, four launch variables and two camera offsets. Unknown duration is absorbed into the advances. A flat plate upstream of the first active wedge affects only the entry position, which is free. With one active wedge the downstream air flights have identical direction, so one effective air length suffices, with any upstream gap effect absorbed at entry. The effective dimension is

\[
 D=3k+11-(\min S-1)-\mathbf1_{\{k=1\}}.
\]

These local coordinates can be varied by holding redundant parameters fixed and changing the launch offset and screen distance in the interior of their bounds. Any realization in the original constrained box must still respect the original inequalities. Fix an active-slot chart. Write \(F(s,p)\) for the exact spot with camera translation and \(p\) for these \(D\) parameters. Here \(0\le s\le1\) indexes the trial line of phases \(\theta+s\omega\), where \(\omega\) is the total angular advance in radians. For a variation \(v\), set \(h=D_pF\,v\). Shifting the initial phases by \(\omega\) gives \(F_s\), while varying the advances by \(\omega\) gives \(sF_s\). They are independent and both annihilated by the normal numerator
\[
                         \det(F_s,h).
\]

Its columns have rank exactly \(r=D-2\) as analytic functions of \(s\) generically. The [single-trajectory minor](../geometric_inverse_2026_12_22/shape_multijet.py) in [the earlier proof](../geometric_inverse_2026_12_22/shape.md) uses the columns for the effective static variables, all active slopes and all but the last active phase and advance. It certifies the first \(r\) Taylor rows over one common trajectory at a rational strict anchor for each placement. Here \(r\) is the **full** size of that minor, including the relative phase columns. [The checks](seed_tests.py) also verify a nonzero horizontal derivative and nonzero curvature there with rational arithmetic.

These witness properties persist for short strict regular segments. Scaling all advances by the same positive factor simply rescales the independent variable and the corresponding derivative columns by nonzero factors. The two determinants for the normal minor and curvature numerator are analytic in the original parameters, including across zero travel by the [uniform angular continuation](../window_inverse_2026_12_22/closure.md). Their nonvanishing at a witness gives genericity by analytic continuation through the connected optical interior, phases and unrestricted signed advances. This argument allows an open subset of admissible settings. It makes no assertion about a family constrained in advance to lower-dimensional symmetries, frequency locks or stationary components.

| Active slots | \(D\) | \(r\) | Stations with total length | Stations alone |
|---|---:|---:|---:|---:|
| 1 | 13 | 11 | 6 | 7 |
| 2 | 12 | 10 | 6 | 6 |
| 3 | 11 | 9 | 5 | 6 |
| 1,2 | 17 | 15 | 8 | 9 |
| 1,3 | 17 | 15 | 8 | 9 |
| 2,3 | 16 | 14 | 8 | 8 |
| 1,2,3 | 20 | 18 | 10 | 10 |

## Differentiation at a geometric station

Set \(L(s)=\int_0^s |F_u|\,du\), \(L=L(1)\), \(q=L(s)/L\), \(T=F_s/|F_s|\), \(N\) its positive quarter turn and \(P(q,p)=F(s(q,p),p)\). On a regular segment both the length integral and its inverse are analytic. Differentiation with \(q\) held fixed gives
\[
 \delta L(s)=\int_0^s T\cdot h_u\,du,\qquad
 H(q)=D_pP\,v=h(s)+T(s)\left(q\,\delta L-\delta L(s)\right).
\]

This cancels tangential changes of parameter that vanish at both ends. Indeed for \(h=aF_s\) one has \(\delta L(s)=[a|F_s|]_0^s\). Conversely \(H=0\) implies \(h\) tangential and zero at the ends. The normal columns \(f=N\cdot H=N\cdot h\) retain the Wronskian rank \(r\) since division by the speed and the regular analytic coordinate change are invertible triangular operations on jets. Their kernel is therefore exactly the two-dimensional span of the shift and dilation above. The endpoint conditions eliminate both. In particular the full length profile has an injective differential on the effective chart.

Let \(g=T\cdot H\) and write \(\alpha\) for a local tangent angle. Since \(P_q=LT\), one obtains
\[
                    g_q=\alpha_q f+\delta L .
\]
The tangential component therefore carries additional *geometric* information.

## Why the station counts suffice

Choose a small interval in the interior where \(\alpha_q\ne0\) and the normal Wronskian is nonzero. On a sufficiently small such interval every nonzero function in the \(r\)-dimensional normal span has at most \(r-1\) zeros counting multiplicity. Otherwise take unit coefficient vectors giving \(r\) zeros on successively shrinking intervals about a regular center. Repeated Rolle's theorem and a convergent subsequence imply that the limit has derivatives zero through order \(r-1\) there. This contradicts the Wronskian.

Suppose total length and \(m\) distinct stations are measured. A kernel variation has \(\delta L=0\) and \(f=g=0\) at each station. Between two consecutive stations the identity for \(g_q\) gives \(\int\alpha_q f\,dq=0\), requiring another interior zero because \(\alpha_q\) has fixed nonzero sign. Thus \(2m-1\ge r\) forces \(f\equiv0\) by the zero bound and analyticity. Then \(g\) is constant and vanishes at a station. Consequently \(H=0\) globally, whence \(v=0\).

For the positions alone, first consider \(m-1\) distinct stations with the additional observation \(P_q\) at the first one. A kernel variation has \(H=H_q=0\) there. Thus \(\delta L=0\) and the first normal zero counts twice. There are now at least \((m-1)+1+(m-2)=2m-2\) normal zeros. Under \(2m-2\ge r\) the same proof gives full rank. Replace the derivative row by a difference quotient with a new nearby station. Full rank persists by continuity and the row operation is invertible for distinct stations. Analyticity of the minors on the connected open simplex of ordered fractions gives full rank for generic fractions in either measurement scheme. The inverse function theorem applied to a square minor proves local reconstruction. The counts also meet the dimension lower bounds \(2m+1\ge D\) and \(2m\ge D\) respectively for a continuous locally injective map on an open \(D\)-dimensional chart.

## Local stability of the unordered trace

Write \(C_p=F([0,1],p)\). Near a generic reference point of the above chart there are constants \(0<c<C<\infty\) with
\[
          c\|p'-p\|\ \le d_H(C_{p'},C_p)\ \le C\|p'-p\|.
\]
This concerns full sets and does not require extracting arclength fractions stably from a noisy photograph.

Choose \(r\) interior parameters with independent normal rows \(N^T D_pF\), avoiding crossings. They exist by the zero argument. Append the two endpoint tangential rows \(T^T D_pF\). These separate the shift and dilation because the endpoint speeds are nonzero. The resulting square matrix has least singular value bounded away from zero in a small neighborhood.

Let \(v=p'-p\) and \(d=d_H(C_{p'},C_p)\). The upper bound follows from the common-parameter comparison. For each of the chosen parameters \(s\), a nearest point of the other curve has parameter \(s'=s+O(\|v\|)\) uniformly. Indeed the reference point has a unique preimage, so compactness excludes parameters outside a fixed small interval. Within that interval projection on the reference tangent is strictly increasing with derivative bounded below. The common-parameter comparison and triangle inequality give the stated displacement bound.

Taylor expansion at each interior anchor and projection onto its normal then yield
\[
        |N^T D_pF\,v|\le d+O(\|v\|^2).
\]
At the initial endpoint the projection on \(T\) contains the additional term \(|F_s|s'\ge0\). This bounds \(T^T D_pF\,v\) from above. Interchanging the two curves bounds it from below, since the row changes by \(O(\|v\|)\). The terminal endpoint works with reversed signs. The singular value bound now gives the lower estimate after shrinking the neighborhood. Two fits in this neighborhood each within \(e\) of the same set differ by at most \(2e/c\). The constants can be very poor and the proof supplies no numerical threshold for an individual scan.

## Implementation and scope

[seed.py](seed.py) proposes candidates from unordered planar coordinates. It removes duplicates, tries several local smoothing and tangent-continuation choices, and measures normalized **spatial** lengths on each resulting polyline. The first candidates use a sum of rotating vectors with freely varying signed total turns. Endpoint positions and estimated endpoint tangents give linear constraints. For triples a distant third landmark is tried at several independent trial phase fractions. Complex similarity registration compares points at equal fractions of the respective geometric lengths. The trial phase at a station changes when its shape changes.

The function `_geometry` implements the derivative above by polygonal quadrature with averaged unit tangents. The local least-squares step freezes the quadrature weights. An extra rotating vector can be proposed by projecting its two amplitude columns off the other shape derivatives and ranking the predicted reduction. These steps give approximate starts. The final search switches to the coupled Snell model in [free.py](../geometric_inverse_2026_12_22/free.py), tries the active orders and scores sets against the raw input. A supplied ridge affects initialization. Tolerance validation and a candidate score do not certify a fit. The separate [recovery routine](recover.py) handles witness verification.

The grid, geometric continuations and nonlinear searches are bounded heuristics. Even a locally identifiable scanner can be missed due to poor initialization, unresolved crossings, truncated ends, undersampling or weak sensitivity. No observed points are given synthetic exposure times. The inverse gives advances over the window, leaving absolute motor speed unidentified without duration.

Run the rank, curvature, differential and input invariance checks from the project root.

~~~powershell
python -B -m unittest research.full18.direct_inverse_2026_12_22.seed_tests -v
~~~
