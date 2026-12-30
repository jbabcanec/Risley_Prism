# Excluding lower counts directly from finite noisy geometry

[Compiler](local.py) · [Global inverse near exposed ends](global.md) · [Fast excursion test](obstruction.md)

This research result converts generic ideal jet separation to a positive margin against **every** lower-count scan and a family of finite polynomial tests on unordered pixels. There is no limit on the advances of a competing scanner. No tangent or curvature is estimated from the input pixels in this test.

## Local segments from unordered marks

Let \(P\) be the finite input and \(e\) the two-way Euclidean tolerance. Use the December coupled Snell model and one translation. Fix depth \(d\) and \(N=2^d\). Test one or two active wedges using these conditions.

1. Choose shared optics, registration and a shared reference vector \(h_i\) on each slope circle of radius \(r_i\). Flatten inactive index-one slots. Choose a common unit rotation \(z_i\) per motor, meaning the same step for all its contacts. A stopped slot has step one. Require \(\Re z_i^{2^j}\ge1/2\) for \(j=0,\ldots,d\). Then \(z_i=\exp(\mathrm i\,v_i/N)\) with \(|v_i|\le\pi/3\). Indeed the first constraint gives the central arc, and each doubling of an angle on that arc stays within \([-2\pi/3,2\pi/3]\), where no wrap can fool the next constraint. Set \(\rho=\max_i |1-z_i^N|\). Inactive steps must be one.
2. For **each** \(p\in P\), choose independent face vectors \(a_i(p)\) of lengths \(r_i\) satisfying \(\|a_i-h_i\|\le 2\rho r_i\), and one sign \(\sigma_p\) applying to all slots.
3. Evaluate the strictly traversed rays with face vectors \(z_i^{j\sigma_p}a_i(p)\), \(j=0,\ldots,N\). The initial ray is within \(e\) of \(p\), and every tested ray is within \(e\) of some point of \(P\). The sign and the anchor are selected **before** the universal node quantifier. Setting all active rates to zero is allowed and forces all anchors to agree.

**Necessity.** Take an actual scan with largest absolute active advance \(M\) radians. Use a model segment of normalized length \(s=\min(1/2,\pi/(3M))\), with \(s=1/2\) for zero motion. Choose the global step to advance each motor for fraction \(s/N\) of that scan. For each mark select an actual near hit. At least one side of this hit has length \(s\) in the window. Use that direction. For the common reference take the initial faces. If \(s<1/2\), \(\rho=1\) and every anchor passes the chord restriction. Otherwise \(M\le2\pi/3\) and the largest chord over the full scan is at most twice the largest half-window chord. Every original fit passes every depth, including arbitrary commuting and incommensurate rates, early endpoints, retraced strokes and collisions.

The tests are nested. From any depth \(d+1\), square the steps and keep every second node. All terminal chords and the anchor restrictions stay identical. Failure at **any** depth excludes the full count range tested. A successful relaxation need not give one consistent trajectory, because contacts have independent phases. A solver timeout is inconclusive.

[local.py](local.py) shares powers by repeated squaring. It quantifies the observed mark instead of duplicating the ray graph for every point. At the next quantifier level a binary index selects the dyadic node. The size is linear in the number of marks plus the depth in arithmetic gates, with input bit costs and symbol names additional. This is a statement about formula size, not solve time.

## Positive gap theorem

Let \(C\) be a nonconstant analytic compact Snell scan having **no open regular subarc** shared with a continued one- or two-active Snell trajectory. Then there exist \(d_0\) and \(\delta>0\) such that the above through-two test fails at depth \(d_0\) on every finite \(P\) with \(H(P,C)<\delta\) and \(0\le e<\delta\). In particular the condition is robust under sufficiently fine digitization, moderate enough perturbations and any sufficiently small motion of the original parameters. There is no numerical claim about how small these allowances must be.

Suppose otherwise. Take depths tending to infinity and successful tests with both errors tending to zero. Static optics, reference directions and the terminal angle vectors have convergent subsequences. Translations remain bounded by the initial hit constraint and uniform bounds on the optics. Only finitely many active placements occur, so fix one. The limiting optics can include zero kicks or zero flight. The exact Snell output extends analytically across the travel boundary by the [angular bounds](../window_inverse_2026_12_22/extent.md).

For each \(c\in C\), choose observations tending to it. Extract a further subsequence of their anchor phases and signs. The other limits were already fixed. The node mesh tends to zero. Continuity gives a whole one-sided phase segment through \(c\) in the image, with shared direction \(v\) up to reversal. Formally take \(j/N\to t\) for each \(0\le t\le1\) along the same subsequence. The limiting optical image lies in \(C\). The limiting direction cannot be zero since the chord bounds would force every anchor to the same reference and \(C\) to one point.

Any of these segments with nonconstant image would share a regular subarc with \(C\). One justification is to take a regular graph patch of the segment, remove the finitely many critical values of the original compact analytic parameter interval, and cover the remaining original preimages locally by finitely many regular graphs. A subinterval lies on one graph, since a finite union of closed nowhere-dense sets cannot cover the patch. This contradicts the hypothesis. Thus all limiting local segments are constant.

If at most one active kick survives, the entire target lies in a single point or on one analytic one-wedge oval, again impossible. If two active kicks survive, the active direction is nonzero because the inactive slots had step one. In their two-angle torus there must be infinitely many parallel lines with distinct constant outputs. Constancy extends along each full line by analyticity. Choose a sequence of their anchors accumulating in a local angle chart. Project to one transverse coordinate. The projections are distinct, since equal transverse coordinates would put two anchors on the same line. The derivative in the common direction vanishes on each line. Analyticity in the transverse coordinate forces it to vanish on an open box, then on the entire torus. This contradicts the [full-prior nonzero two-column determinant](../geometric_inverse_2026_12_22/algebraic.md). The contradiction proves the result. For a generic two-active target versus one, the one-circle argument suffices.

### Why the hypothesis is generic

The through-two graph jet images at a fixed abscissa have semialgebraic dimension at most 15 in the space of 16 rows through order 15, including translation. Allow analytic continuation without travel guards. Their union still has a proper algebraic closure. The [three-active rank calculation](../geometric_inverse_2026_12_22/jets.md) supplies full row rank in those 16 coordinates. Thus a generic triple at a regular nonvertical anchor has a jet outside that algebraic closure. Choose a polynomial vanishing on the lower-count jet images but not at that anchor. Translation in X means the same relation applies at every abscissa. Substitute spatial derivatives of the triple, clearing powers of the X derivative. The result is analytic along the whole continued trajectory and nonzero at that anchor. A shared regular subarc would make it vanish on a nonempty interval and thus everywhere. Vertical pieces cannot intervene since an analytic X coordinate with nonzero derivative somewhere cannot be constant on an interval.

This proof excludes noisy lower-count matches in a neighborhood of each such ideal image without requiring that high derivatives be stable observables of noisy pixels. A finite exclusion plus an independently verified three-active witness at the same tolerance proves minimum three. The fast [excursion test](obstruction.md) provides actual small-cost certificates on a narrower geometric family. The slower polynomial relaxation does not enter those numerical certificates.

## Use

~~~powershell
python -B -m research.full18.direct_inverse_2026_12_22.local drawing.png --mm-per-pixel .025 --depth 4 --budget-ms 5000
~~~

Omit the budget to print the SMT-LIB query. A fixed-scanner test exercises a true and false position on the local Z3 backend. The unrestricted short-budget smoke test timed out. The backend reports are never promoted to independently checked receipts. No practical general bound follows from the theorem.
