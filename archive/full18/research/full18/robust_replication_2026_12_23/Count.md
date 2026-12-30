# How many active wedges are necessary?

The number certified by a drawing is **the minimum inside a specified model and tolerance**. An active wedge has positive tangent and index above one, even if stationary. The convention here starts at one. A single spot has a one-active stationary realization in the free-window model. A system with more active wedges can produce a trace whose minimum is smaller.

Use a nonempty finite set \(P\) of calibrated points, ideal coupled Snell optics in the [December ranges](../proof_search_2026_12_03/TARGET.md), one global camera translation and symmetric Euclidean Hausdorff distance. Both the points and the entire intervening path count. Write \(m(t)\) for the minimum at tolerance \(t\), or infinity if none of the allowed designs works.

## Why even a perfect recording cannot count the installed wedges

Here is an exact collision under **constant** speeds with no vanishingly small prism. A centered axial beam, three 3 mm slots of index 1.5, gaps of 4 mm and a screen distance of 100 mm suffice. For each \(k=1,2,3\) activate the last \(k\) slots with the same tangent \(r\) and leave the rest flat. Start all faces aligned along the positive horizontal axis and turn them at one turn per second. Rotational covariance gives a timed circle with radius equal to the initial horizontal spot. We can choose a different \(r\in(0.02,0.1)\) for each count to make that radius **exactly 4 mm**.

Use the [ray equations](Guarantee.md) in the aligned frame. All transverse momenta and positions are nonnegative scalars. For \(r\le0.1\), while \(q\le0.18\), the glass axial momentum exceeds 1.48 and the incidence exceeds 1.47 since \(\sqrt{2.25-0.18^2}-0.018>1.47\). The discriminant exceeds 0.89. Thus the kick factor lies in \([0.5,0.52]\), and outgoing axial momentum lies in \((0.96,1]\). After three kicks \(q\le3(0.1)(0.52)=0.156\), closing the induction. If the entry position is at most 3 mm then \(3\le L<3.37\). Each of the first two slots advances the transverse position by less than \(3.37(0.18)/1.48+4(0.18)/0.96<1.17\) mm, so the position bound also closes. Travel is strict.

At \(r=0.02\), all transverse momenta are at most 0.0312 and the final radius is at most \(0.0312(3\cdot3.37/1.48+108/0.96)<4\) mm. At \(r=0.1\), the last prism alone contributes at least 0.05 to the final transverse momentum. The last air interval exceeds 99.63 mm, giving radius greater than 4 mm. Continuity proves the claim for each count. All three systems produce exactly \((4\cos(2\pi t),4\sin(2\pi t))\) mm at every time. The drawing has a minimum of one. No algorithm given only these observations can distinguish the three original builds.

## What constitutes a proof

| Claim | Evidence at the same tolerance |
|---|---|
| One suffices | Verified one-active scan |
| Two are necessary and sufficient | Verified two-active scan and exclusion of every one-active scan |
| Three are necessary and sufficient | Verified three-active scan and exclusion through two |
| Impossible through three | Exclusion through three |
| Two or three | Exclusion of one and a verified three-active scan |

Rejecting a proposed two-wedge trajectory only rejects that trajectory. A third wedge becomes provably necessary only after a global exclusion. Two quick tests help.

* The [one-wedge oval theorem](../window_inverse_2026_12_22/hull.md) places any one-active trajectory on a strictly convex boundary. A target point at least \(2t\) inside the convex hull of the target excludes one for \(t>0\). Indeed, a supporting line through a nearby scan point leaves the entire drawing within \(t\) of the supporting half-plane. The depth at the target point cannot exceed \(2t\), and strict convexity rules out equality for a full-dimensional hull. This argument is independent of the clock.
* The [extent inequalities](../window_inverse_2026_12_22/extent.md) imply that a calibrated enclosing radius greater than \(104.756+t\) mm excludes every scanner with at most two active wedges in these ranges. It is sufficient, often far from necessary. A smaller trace can still need three. This test cannot be used after choosing a larger scale just to force exclusion.

## Arbitrary constant signed rates and partial windows

The implemented [count solver](constant/count.py) and [optimal-error solver](constant/bracket.py) use the earlier [phase-arc bound and transfer proof](../window_inverse_2026_12_22/theory.md). The rates may have any real ratios and the finite duration is unknown. For each ceiling, a query with \(t\ge0\) and \(g>0\) returns a physical witness at \(t+g\) or a proof of impossibility at \(t\). Either answer may be valid in the overlap. As usual, the termination theorem assumes unbounded computation and the stated prior.

Start at the lowest remaining count. The first successful ceiling gives a witness of actual count \(c\). All lower rejected ceilings are impossible at \(t\), hence

\[
                   m(t+g)\ \le c\ \le m(t).
\]

If the minimum is stable across that interval the answer is exact. The code reserves MINIMUM for an actual same-tolerance witness and matching exclusions. In exact mode an inside query at \((t-d,d)\) can prove feasibility at \(t\). An outside query at \((t,d)\) can exclude it. Halve \(d\) at unresolved thresholds. If the infimal error for each relevant count differs from \(t\), each step eventually resolves. Exact threshold contact remains open in general for unrestricted multi-motor directions. A bounded search can return UNKNOWN with verified partial bounds. The [API and replay instructions](constant/README.md) explain the statuses.

A second use of the oracle approximates the globally best achievable error with a witness. For a bracket of width \(w\), use the trisection points as the two thresholds. Either result shrinks the width to at most \(2w/3\). This gives a finite additive-accuracy algorithm even when a particular test lands at an infimum.

## Programmable speeds with prescribed mean ratios

Here is a separate positive-gap decision theorem. Its discrete part is implemented in [circulation.py](circulation.py). The general algebraic optics search below is a mathematical algorithm. There is no production implementation of its full enumeration.

Allow a finite list of signed integer mean directions \(h\), one list per permitted hardware count and slot assignment. A trajectory in turns is absolutely continuous on \([0,N]\) for **any** positive integer \(N\). It advances by \(Nh_i\) and satisfies

\[
       |\theta'_i-h_i|\le |h_i|/5 \quad\text{almost everywhere}.
\]

A zero component is stationary. Rescaling elapsed seconds enforces the physical speed ceiling. The same gap theorem holds if smooth periodic motion is required. The balanced controller uses \(h=(1,1,1)\). These hypotheses do not impose a bound on the number of repeated turns. They do require a prescribed direction or finite menu. A new list is a different decision problem.

### Finite test despite unlimited turns

Choose \(\rho=\min(1/100,g/40000)\), \(H=\max(1,\max_i |h_i|)\) and an integer \(M\ge9H/\rho\). Work on the finite grid of phases modulo \(5M\). Each edge has duration \(1/M\) and a signed integer increment \(d_i\) with \(|d_i-5h_i|\le |h_i|\). Its endpoint is the initial vertex plus \(d\), reduced modulo \(5M\). Keep the labels even when the endpoints coincide.

Enumerate nonempty connected supports of these edges, ignoring directions only for connectivity. For each support solve a rational linear feasibility problem for positive multiplicities \(x_a\). Require flow balance at every vertex and

\[
        \sum_a x_a(d_{a,i}-5h_i)=0\quad\text{for every }i .
\]

Scale to \(x_a\ge1\) by homogeneity. Any solution admits a rational solution. Clear denominators and scale again so \(E=\sum_a x_a\) is divisible by \(M\). A directed Euler tour now uses exactly the indicated multiplicities. Its duration is \(N=E/M\) and its advances are \(Nh_i\). Equality of winding counts alone would miss the mean-speed constraint. The [tests](test_circulation.py) include such a counterexample.

On this same support use a **single** existential real-algebraic test for the common hardware and one translation. At every incident vertex require strict physical rays and require the vertex spot cloud to have two-way error at most \(t+g/2\). Grid directions are fixed algebraic roots of unity, definable by isolating intervals. The prior bounds at integer-degree angles are algebraic too. The Snell graph uses positive square roots and guarded divisions. Each coverage condition is a finite conjunction of finite disjunctions of squared distance tests. Real-closed-field elimination therefore terminates, though the graph alone can be enormous.

### Proof in both directions

The [physical transfer lemma](../window_inverse_2026_12_22/theory.md) and [rational checks](../realizability_2026_12_22/check_transfer.py) apply uniformly. For an angular unit-vector change of at most \(\rho\) per coordinate, one common contraction of the three tangents by factors \(1-5\rho,1-32\rho,1-50\rho\) converts weak travel to strict travel and moves the spot by at most \(20000\rho\) mm. Activity is preserved. The two implications below can use different hardware witnesses.

**Completeness at \(t\).** Sample every \(1/M\) unit and floor each lifted phase in units of \(1/(5M)\). Since the allowed increment endpoints are integers, flooring preserves their inclusive bounds. Integral total advances imply exact flow and mean balances. Any time within a step differs from the rounded initial vertex by at most \((1.2H+0.2)/M\) turns, and every vertex has a corresponding time. Thus both directions of phase coverage have unit-vector error \(<9H/M\le\rho\). Apply transfer once. A scan at \(t\) supplies a qualifying support and common hardware. Failure of all tests proves impossibility at \(t\).

**Soundness at \(t+g\).** Traverse a qualifying Euler circuit by linear lifted interpolation. Its velocities satisfy the stated limits. To require smooth commands, convolve the lifts, extended by the correct winding, with a smooth even probability kernel supported in \([-1/(6M),1/(6M)]\). This preserves increments and derivative bounds and moves any phase by at most \(0.2H/M\) turns. The resulting trace and the selected vertices cover each other within \(1.4H/M\) turns per coordinate. As \(2\pi\cdot1.4<9\), the transfer lemma costs at most \(g/2\) more and supplies strict optical validity throughout. The resulting scan meets \(t+g\). The same ascending-count logic applies, with gap and exact-contact qualifications as above.

This extends the count argument to another family. It does not give a uniform practical runtime, settle arbitrary unknown programmable mean ratios, or determine the historical apparatus. The [collision construction](Obstructions.md) explains why even the motor ratios can be ambiguous.
