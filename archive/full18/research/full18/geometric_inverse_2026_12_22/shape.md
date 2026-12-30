# Clock-free recovery from several individual pieces of a curve

Research draft, December 22, 2026. [Exact rank calculation](shape_multijet.py) · [Single-germ arithmetic](jets_rank.py) · [Closed-orbit numerical search](shape.py) · [Reproducible tests](test_shape.py)

The exact result concerns **regular pieces of an ideal curve** in the coupled December optics. At each point one can give a position, an unoriented tangent, and optionally curvature or additional local graph derivatives. No traversal order, phase value, measured velocity or exposure time is needed. A separate numerical implementation works directly on finite point sets. Its proposal step and the exact theorem have different hypotheses.

## 1. Main results

Let \(N\) be the number of observed pieces, \(m\) the highest local graph derivative known at each, and \(k\) the number of active wedges. Each record contains two position coordinates and \(m\) graph derivatives, so \(m=0\) means position alone. On a nonvertical regular piece, \(m=1\) means a tangent line and \(m=2\) adds a signed graph second derivative. Geometric curvature with a consistently chosen graph normal gives the same information. A change of screen axes handles vertical tangents.

**Generic finite reconstruction.** Allow a separate phase tuple at every record and retain the same hardware, translation and projective vector of signed rates. This is a relaxation of coming from one constant-speed trajectory. In the following table, generic exact data in the indicated stratum suffice to give finitely many *effective* settings within that stratum by real algebraic projection.

| Active slots | Shared effective dimension \(r\) | Lowest derivative order giving information beyond local phases | Sufficient number at that order | One higher derivative order |
|---|---:|---:|---:|---:|
| 1 | 11 | Position | 11 | 6 tangents |
| 2 | 10 | Position | 10 | 5 tangents |
| 3 | 9 | Position | 9 | 5 tangents |
| 1,2 or 1,3 | 14 | Tangent | 14 | 7 curvatures |
| 2,3 | 13 | Tangent | 13 | 7 curvatures |
| 1,2,3 | 16 | Curvature | 16 | 8 third derivatives |

A count alone may have several slot placements. The table refers to the indicated stratum. In particular 16 curvature records from a generic three-wedge scan leave finitely many candidates over the whole prior. Unknowns removed in the smaller strata, such as the separate upstream plate indices, can remain continuously ambiguous. There is always a common rate scaling freedom.

**Generic lower counts can be excluded earlier.** Any one sufficient column below applies to exact ideal data from the given source stratum. Lower-count exclusions range over all physical slots and all rates.

| Source count | Position alone | Through tangent | Through curvature | Through third derivative |
|---|---:|---:|---:|---:|
| 2 excludes 1 | 12 | 6 | 4 | 3 |
| 3 excludes 1 and 2 | No dimension conclusion | 15 | 8 | 5 |

These are sufficient counts for generic exact exclusion, with no claim that every observation works or that these counts are necessary for a physical trajectory. The hypothesis concerns the local geometry of the drawing, including visibility of regular pieces. Measurement noise, sampling density, challenge of estimating derivatives and conditioning are separate issues. The exceptional sets can include rationally locked speeds, vanishing beam tilt, symmetries and other lower-dimensional structure. In particular none of these generic counts is a certificate for a specific photograph.

## 2. Dimension theorem in the independent-phase relaxation

Use an open optical stratum with active slots \(S\subseteq\{1,2,3\}\) in physical order, with \(k=|S|\). Use flat plates in the other slots, since an index-one wedge can be flattened. A face has a slope magnitude and a unit orientation. Normalize the nonzero rate vector by any nonzero component. This includes sign reversal and leaves \(k-1\) degrees of freedom. Each observed phase tuple is independent in this algebraic relaxation.

Before reductions the shared dimension is \(2k+10\). There are \(k\) positive slopes, three indices, two lengths, four launch parameters, two camera shifts and \(k-1\) ratios. Each plate before the first active wedge changes only the entry position at that wedge for fixed launch direction. Its effect can be absorbed into a common two-dimensional entry position. For one active wedge the air flights downstream all have the same direction. The common gap only changes the effective downstream air length, or the launch offset when the varying gaps are upstream. Keep one effective downstream length. Thus

\[
 r=2k+10-(\min S-1)-\mathbf 1_{\{k=1\}} .
\]

These are local coordinates. Original box bounds may constrain their joint range. For real projection retain a fiber-existence test in the original variables. The counted entries really can vary independently locally by varying source offsets and screen distance, keeping the redundant parameters fixed at interior values. Per record there are another \(k\) phase degrees of freedom.

For fixed \(S,N,m\) the dimension of the image of this independent-phase chart is exactly

\[
  D(S,N,m)=\min\{(m+2)N,\ r+kN\}.
\]

The upper bound is the variable and observation count. The lower bound requires nonzero minors of the exact coupled Snell model. The records are algebraic functions in unit-circle coordinates with real positive radicals and nonzero chart denominators. Differentiation in the rate direction uses rotations of the circle coordinates. Every output and every feasibility inequality can thus be encoded with polynomial equalities and sign tests, as in [the jet compiler](jets.py). No real angle logarithm occurs.

### Convert the single-germ minors to many low-order records

Fix an analytic reference trajectory \(F(s)=(X(s),Y(s))\) with \(X'\ne0\) in a small interval. For an infinitesimal variation write the scalar normal numerator

\[
                   H(s)=X'(s)\,\delta Y(s)-Y'(s)\,\delta X(s).
\]

The change of the graph height at a **fixed abscissa** is \(H/X'\). The changes of orders zero through \(m\) of this graph at an anchor are obtained by applying \((X')^{-1}d/ds\) repeatedly. They differ from \(H,H',\dots,H^{(m)}\) by an invertible lower-triangular transformation. In the actual recorded vector, the abscissa is also free. Subtract the effect of its infinitesimal displacement from each other row using the next derivative of the reference graph. The common phase direction along the trajectory then gives one independent nonzero abscissa column per anchor and zero normal rows.

Put \(p=k-1\). At each anchor the remaining \(p\) local phase columns \(B_1(s),\ldots,B_p(s)\) in the normal numerator come from changing the first \(p\) active face angles independently. The last rate is nonzero in the witness. These columns together with the along-trajectory direction span the \(k\) phase variations. Write \(A_1,\ldots,A_r\) for the common physical variation columns. They include slope, effective geometry and the first \(p\) rates with the last rate fixed. A rate derivative computed at a different phase anchor differs by **a constant linear combination of the local phase columns at that anchor** for all derivative orders. Indeed changing \(\omega_j\) in \(\theta_j+\omega_j s\) gives \(s=s_i+(s-s_i)\). The \(s_i\) term is the phase variation. Consequently using the same analytic columns \(A\) at every anchor is legitimate modulo the independent phase columns.

[shape_multijet.py](shape_multijet.py) constructs a rational physical witness for each slot placement using [jets_rank.py](jets_rank.py). From the two face-vector columns \(a,b\) it forms a log-slope variation with coefficients \((a,b)\) and an angle variation with coefficients \((-b,a)\). The following determinants use Taylor coefficients at the witness, normalized by row factorials. They are nonzero modulo 1,000,003 with invertible denominators, so the corresponding real minors are nonzero. The empty phase determinant is one.

| Slots | First \(p\) rows of \(B\) | First \(p+r\) rows of \([B,A]\) |
|---|---:|---:|
| 1 | 1 | 813304 |
| 2 | 1 | 806671 |
| 3 | 1 | 41494 |
| 1,2 | 595246 | 344953 |
| 1,3 | 24866 | 855619 |
| 2,3 | 507833 | 570087 |
| 1,2,3 | 192558 | 196663 |

In a sufficiently small interval the Wronskian of \(B\) stays invertible. For \(m<p\) the first \(m+1\) normal rows already have full row rank in \(B\). Suppose \(m\ge p\). Let \(L\) be the monic differential operator of order \(p\) with \(LB=0\). Its coefficients are analytic by solving the Wronskian system. Set \(L=1\) for \(p=0\). Replacing the derivative rows of order \(p,p+1,\ldots\) by \(L,(d/ds)L,\ldots\) is triangular with diagonal one. The first \(p\) local rows eliminate the local phase variables. The remaining \(q=m-p+1=m-k+2\) rows on the shared parameters are the derivatives through order \(q-1\) of \(G=LA\).

At the witness the Wronskian of \(G\) through order \(r-1\) is nonzero. This follows by applying exactly the preceding triangular operation to \([B,A]\) and factoring the determinant into the phase minor and the shared minor. Hence \(N\) nearby distinct anchors supply \(\min(r,Nq)\) independent common constraints generically. To see the last claim directly, change the shared basis to make the Taylor matrix of \(G\) at orders \(0,\ldots,r-1\) the identity. Take \(s_i=\rho u_i\) for distinct fixed \(u_i\) and small \(\rho>0\). Select \(l=\min(r,Nq)\) rows, taking consecutive orders starting at zero at each included point. Use the first \(l\) columns. Multiply a derivative row of order \(j\) by \(\rho^j\) and column of degree \(d\) by \(\rho^{-d}\). The limiting matrix evaluates derivatives of the monomials \(1,\ldots,s^{l-1}\) at the \(u_i\). Its kernel is zero since a polynomial of degree less than \(l\) cannot have roots of total multiplicity \(l\). The determinant is therefore nonzero for small positive \(\rho\). Including the abscissas and phase columns proves the dimension formula. These nearby anchors belong to one actual strictly valid trajectory by continuity of the physical guards.

### Why independent phases give conclusions for genuine scanners

Real algebraic projection gives a semialgebraic data image. If \(Nq\ge r\), then \(D=r+kN\) equals the effective parameter dimension. The data admitting a positive-dimensional fiber form a semialgebraic subset of dimension strictly below \(D\) by the dimension theorem for semialgebraic fibers. Any zero-dimensional semialgebraic fiber is finite. Restrict to regular records and finitely many projective charts. Additional singular parameter strata have smaller dimension. Limits of regular data giving a smooth graph germ traversed at a critical parameter are in the closure of the corresponding regular graph image. For a nonconstant analytic path, regular abscissas approach the point on the branch and recover its geometric derivatives by continuity. In the finite reconstruction statement even the boundary of the semialgebraic graph in parameter-output space has dimension smaller than the regular graph. Singular traversals of regular observed branches therefore do not spoil the generic conclusions.

It matters that lower-dimensional exceptional sets in the relaxation also remain exceptional on **genuine** trajectories, whose phase tuples have additive relations in the angle variables. Here is the density argument. Any semialgebraic data subset of dimension strictly below \(D\) lies in a real algebraic set of dimension strictly below \(D\) by equality of semialgebraic and Zariski-closure dimension. Choose a polynomial vanishing on that set that does not vanish identically on the full chart image. Substitute the real Snell graph formulas and clear graph denominators. In a rate chart, the result is real analytic in static data, circle phases and ratios, even across zero travel, by the uniform angular margins of the December model. Work in original physical variables before discarding the redundant directions. The open parameter boxes, arbitrary phases and unconstrained normalized ratios give a connected analytic continuation domain. For rates outside one chart use another nonzero component. The determinant witness is in their overlap.

If this polynomial vanished identically after substituting true phases \(\theta+\omega s_i\) on a nonempty open set of hardware and sample parameters with valid travel, analytic continuation in the independent \(s_i\) gives the same identity at **all** real \(s_i\). For a dense set of rate ratios the components of \(\omega\) are rationally independent. The line is then dense on the phase torus, since its continuous-time average on every nonconstant Fourier character vanishes. Varying the \(s_i\) independently makes the tuples dense in its \(N\)-fold product. The cleared polynomial therefore vanishes with arbitrary independent phases by continuity. Vary the rates and remaining parameters and use analytic continuation to contradict the original nonzero polynomial on the full chart. Thus on genuine trajectories the exceptional data are contained in a nontrivial real analytic zero set. This proves genericity for free signed rates, optical settings and \(N\) distinct observation locations. It does not assert genericity for a fixed commensurate family or predetermined sample positions. Permuting the records changes no dimension or consistency decision.

### Excluding smaller counts

For one active wedge the largest possible dimension over slot placements is \(\min((m+2)N,11+N)\). A generic two-active record exceeds this bound when \((m+1)N>11\), since even the smallest shared dimension in the two-active strata is 13. For at most two active wedges the analogous upper bound is \(\min((m+2)N,14+2N)\). Generic three-active data exceed it when \(mN>14\). The conclusions apply to exact germ reproduction, since independent phases are a necessary relaxation even when speeds, translation and physical ordering are unknown. An input may of course be exceptional. Real algebraic feasibility of the relaxation itself tests a specific exact algebraic record. Measuring derivatives from a raster needs separate error control.

### Executable record equations

[shape_records.py](shape_records.py) compiles one common scanner over a list of independent-phase records into quantifier-free nonlinear real arithmetic. Use the project root.

~~~powershell
python -B -m research.full18.geometric_inverse_2026_12_22.shape_records records.json --count 3 --model
python -B -m research.full18.geometric_inverse_2026_12_22.shape_records records.json --count 3 --budget-ms 5000
python -B -m unittest research.full18.geometric_inverse_2026_12_22.test_shape_records -v
~~~

The first command prints SMT-LIB. The second optionally calls the isolated Z3 backend. A valid file takes this form.

~~~json
[
  {"x": 5, "y": 0, "axis": 1, "jet": [0, "-1/10"]},
  {"x": 0, "y": 5, "axis": 0, "jet": [0, ["-101/1000", "-99/1000"]]},
  {"x": [-5, "-499/100"], "y": 0}
]
~~~

Axis 0 is the graph of y against x. Axis 1 exchanges them. The list contains the Taylor coefficients starting with the first derivative, so the second entry is half the second derivative. Mixed orders, positions alone, rationals and independent closed intervals are supported. Intervals express constraints on genuine anchored quantities. Proximity of a raster to a curve does not justify treating estimated tangent and curvature intervals as certified bounds.

The first record uses the original face components. Every additional record has its own face vectors with exactly the same squared lengths, the same signed rates and the same geometry and registration. The rate infinity norm is set to one if any graph derivative is used. For a position-only row the equations allow any phase, including stationary contacts. Graph rows require nonzero projected velocity at the chosen anchors. The algebraic search therefore answers a necessary compatibility question at regular anchors. UNSAT for a given count from a sound backend excludes that regular count. SAT still requires a common trajectory, travel and coverage. A singular traversal would require a separate closure argument or analysis. The solver report itself lacks independent proof replay.

The [tests](test_shape_records.py) check rational two-anchor co-rotations at all three counts, using the exact series evaluator. On an independent one-active fixture with fixed hardware and unknown second orientation, the backend accepted the exact derivative and a containing interval. It rejected either a position or Taylor coefficient displaced by \(10^{-20}\). With all hardware free the comparable two-record query timed out in two seconds. These are equation checks, not a claim of fast general nonlinear elimination.

## 3. A finite-window interpretation for a regular open image

Suppose the entire ideal target is an analytic immersion of a compact interval, with distinct singly covered ends, only finitely many transverse double intersections in the interior and no overlapping arcs. Restrict the sought scanner to regular traversal throughout. The image determines a path up to reversal. At a crossing the tangent line uniquely specifies the smooth continuation. Splitting each crossing into its two tangent branches produces an interval. A regular covering trajectory lifts continuously to that interval and is locally strictly monotone there. Its orientation cannot switch without loss of regularity. To cover both ends it must traverse the interval exactly once.

Select an interior noncrossing anchor and finitely many other regular pieces as above. For each surviving scanner with relative rates and the phase tuple at the anchor, use the analytic extension of the exact optical map on the line \(\theta+\omega s\). Its derivative is nonzero at the anchor. The two functions
\[
              L_\pm(t)=\int_0^t\left\|\frac{d}{ds}F(\theta\pm\omega s)\right\|\,ds
\]
are strictly increasing for \(t\ge0\). The derivative cannot vanish on an interval by analyticity. Both functions diverge, since the phase line returns arbitrarily close to its starting point in each direction. For instance, pigeonhole integer translates on finer torus grids give arbitrarily close returns, or an exact period. Continuity gives a fixed positive lower speed on a short interval around each sufficiently close return, and disjoint such intervals can be chosen. These facts concern the extension, even when a guard would fail earlier.

Hence the geometric lengths from the anchor to the two observed ends determine unique finite line displacements in either orientation. A direct bound can be obtained by doubling until a certified lower bound on accumulated length exceeds the requested length. If an intervening guard fails, the proposed interval fails. This construction uses measured geometric length after recovering candidate rates. No clock is assigned to the observed pixels. Equality of an analytic germ plus regularity of both paths on the matched length interval suffices for continuation by the real analytic identity theorem in local arclength charts.

This is a mathematical reconstruction for exact ideal curves satisfying these hypotheses. The roots define the displacements uniquely. Effective access to the exact lengths, exact germ comparison and decisions on every physical guard over the resulting interval require appropriate representations or oracles. Finite jet matching alone does not prove global equality. An arbitrary collection of pixels is not an oracle for those operations. Repeated arcs, singular endpoints, unrestricted closed trajectories and positive-error recovery require their own coverage checks.

## 4. Direct geometry for numerical closed-orbit proposals

[shape.py](shape.py) is a separate practical search. It takes an unordered set, with no selected abscissas, traversal or observed phase labels. It searches a bounded dictionary of complete cycles in integer directions, returns one numerical trial per available active count, and adjusts the coupled vector Snell settings. It does not implement symbolic projection of all multijet constraints. The exact rank theorem above allows real rates. This particular proposal code uses a discrete direction prior.

### A small chart of exposed harmonic supports

For an initial guess use the paraxial sum
\[
                       z(u)=c_0+\sum_{j=1}^k c_j u^{n_j},\qquad |u|=1
\]
with distinct nonzero signed integers \(n_j\). The complex variable \(u\) parametrizes the candidate orbit only. No matching of observed points to progression along a stroke is needed. Estimate \(c_0\) with translated support averages, bounding-box center or centroid. In the ideal derivation let the center be known. Translate it to zero, relabel the forward orbit so an outermost spot occurs at \(u=1\), and divide all coefficients by that outermost complex spot. Write \(c_j=a_j+ib_j\). Exact outer support imposes
\[
                   \sum_j a_j=1,\qquad \sum_j b_j=0,\qquad \sum_j n_j b_j=0.
\]
The last equality comes from differentiating the squared radius at a maximum. With a single tone the locus is a circle. With two tones the maximum always aligns the two vectors and the minimum opposes them, giving magnitudes \((R_{\max}\pm R_{\min})/2\) in either order. With three tones there is one scalar \(\beta\) such that \(b=\beta h\), where \(h\) is the primitive integer multiple of \((n_2-n_3,n_3-n_1,n_1-n_2)\).

For three tones a global bound on that scalar follows from the same support geometry. Let \(\phi_j\) be principal arguments of the nonzero coefficients and \(A_j=|c_j|\). The phase vectors obtainable by shifting the forward orbit and rotating the result are exactly those with \(h\cdot\phi\) fixed modulo \(2\pi\). Indeed these two shifts span a connected two-dimensional subtorus equal to the kernel of the primitive character \(h\). If \(S=\sum_j|h_j|\,|\phi_j|>\pi\), let \(\theta\in[-\pi,\pi]\) represent \(h\cdot\phi\). Set \(\psi_j=\operatorname{sign}(h_j)|\phi_j|\theta/S\). The new phases obey the same relation while decreasing each nonzero absolute angle, strictly increasing the real part of the aligned sum above 1. This contradicts maximality. Thus \(S\le\pi\). Since \(\sum A_j^2\le1\) by averaging \(|z|^2\), Hölder's inequality gives
\[
        \pi\ge \sum_j |h_j|\,|\sin\phi_j|
              =|\beta|\sum_j h_j^2/A_j
              \ge |\beta|\left(\sum_j |h_j|^{4/3}\right)^{3/2}.
\]
The zero-amplitude case has \(\beta=0\) directly. The implementation samples a positive-real simplex with an extra layer near the boundary and truncates each scalar slice by the argument test. Negative real parts and off-grid weights can be missed. These are precise facts about the paraxial proposal, without a claim that the exact Snell image has three constant-amplitude terms.

### Physical refinement and verification

Rank candidates on the foreground distance field and add reverse matches to discourage tracing only part of the target. The [prior closed-cycle code](../blind_shape_2026_12_22/propose.py) supplies signed primitive families, a local outer-envelope estimate, a raster table and initial optical scaling. For each retained candidate try physical permutations. The refinement evaluates [the coupled Snell derivative](../realizability_2026_12_22/engine/fit.py) in physical order. It adjusts slopes, home phases, indices, distance, gap, beam tilt and displacement plus one registration shift. The discrete chosen integer direction stays fixed. Inactive slots in this proposal are filled with air and active slots start at the first physical position. General recovery can require other choices. The initial active index is 1.5, gap 9 mm, and screen distance scaled from the proposal amplitude and clipped to 90–200 mm.

For both fit directions, project residuals onto the local candidate normal. This removes infinitesimal motion parallel to the curve at a regular closest point. In reverse matching the two adjoining line segments at the closest sampled vertex provide the numerical candidates. A final reweighting emphasizes the largest residuals. The penalty, edge selection, discretization, treatment near stationary points, and finite number of updates are heuristic. The best output per count minimizes a dense sampled maximum among the finalists. Its score alone carries no guarantee.

The returned 18-vector stores signed **total turns** in its first three entries and is evaluated on the unit window. Use duration \(T\ge\max_j|n_j|/3.5\) seconds and divide those entries by \(T\) for a physical scanner. A supplied tolerance is checked at the evidence step. The proposal ranking itself optimizes geometric discrepancy in mm regardless of that allowance. Only the [continuous-path verifier](../window_inverse_2026_12_22/verify.py) can award an accepted upper bound in this experiment.

## 5. Frozen full-cycle holdout

[Generator and replay](shape_battery.py) · [All predictions and proofs](shape_scores.json) · [Checks and minimum-count replays](test_shape.py)

After freezing the search, seed 92270139 supplied 18 independent random designs, six per count. Each selected physical slot independently receives a signed nonzero integer advance with distinct absolute magnitudes from 1 to 6 across active slots, conditional on the common gcd being one. Slopes range from .035 to .105, all three indices including flat glass from 1.42 to 1.55, screen distances from 75 to 130 mm and gaps from 7 to 14 mm. Free launch tangents vary within ±.012 per axis, source position within ±1 mm and unknown registration within ±6 mm. Each full scan is sampled at 32,768 positions in the generator only, quantized to 40 µm, deduplicated and shuffled. There are 310 to 6,902 distinct input points. The search receives only the coordinates, common 0.12 mm allowance, and a common harmonic cap of six. All three counts are tried for every drawing.

| Actual count | Verified designs at source count | Smallest count found matches | Minimum proved | Largest certificate at that count |
|---|---:|---:|---:|---:|
| 1 | 6/6 | 6/6 | 6/6 | ≤ 43.16 µm |
| 2 | 6/6 | 6/6 | 6/6 | ≤ 49.86 µm |
| 3 | 6/6 | 6/6 | 0/6 | ≤ 54.52 µm |

The signed turn sets of the smallest verified designs also agreed with all 18 sources up to reordering and global reversal. The physical order of each proposed scanner is retained in its own proof. No identification of the original hardware follows. The six triples have count bounds [2,3]. All 18 generator proofs and all 35 accepted count-level designs replayed. These are 18 distinct targets, not 35 different subjects. Median proposal time over all counts per target was 3.55 s on this run, excluding proof and generation. These synthetic full-cycle settings were deliberately compatible with the bounded integer direction dictionary. No conclusion about open real-speed trajectories, measured publication images, or a larger winding range follows from the score.

An earlier 16-subject development check with a different seed and known count, run before freezing this independent battery, recovered the signed rates of 8/8 pairs and 5/8 triples under the default search width. A wider search was investigated on a subset. The frozen 18-subject score therefore establishes a successful reproducible run and does not imply universal success even within the stated search family.

Run from the Wedge root.

~~~powershell
python -B -m research.full18.geometric_inverse_2026_12_22.shape_multijet
python -B -m research.full18.geometric_inverse_2026_12_22.shape_battery
python -B -m unittest research.full18.geometric_inverse_2026_12_22.test_shape -v
~~~

The battery verifies saved proofs by default. To repeat discovery with a new output path, use **--create --scores new_scores.json**. NumPy and SciPy are needed for numerical discovery. The exact multijet minor computation uses the standard library and the project.
