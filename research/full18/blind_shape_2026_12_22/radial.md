# A wedge-count obstruction even for mirror-symmetric patterns

[Code](radial.py) · [Tests](test_radial.py) · [Radius monotonicity](../geometric_2026_12_22/closed_curves.md) · [Mirror test](lower.md)

The assumptions of [the mirror test](lower.md) apply. We use a finite unordered target \(P\), known optical origin, centered normal launch, the December coupled hardware ranges, a complete shared motor cycle and symmetric Euclidean Hausdorff error at most \(e\). This additional obstruction can reject patterns that have an exact reflection axis.

## Two implications of the same integer

Suppose the actual scan has two active wedges with different signed rates. Remove repeated cycles by taking primitive integer windings \(p,q\), so \(\gcd(|p|,|q|)=1\), and set \(g=|p-q|\ge1\).

1. The screen radius is strictly increasing as a function of the cosine of the relative phase. This is the [exact radial monotonicity theorem](../geometric_2026_12_22/closed_curves.md) for the coupled model. The cosine has \(g\) periods around the parameter circle. The inverse image of a closed radial band has at most \(2g\) connected arcs, and a one-sided threshold has at most \(g\). These bounds include singleton arcs, the empty set and the whole circle. A continuous image of each arc is connected.
2. Advancing normalized time by \(1/g\) rotates both slopes by the same angle modulo \(2\pi\). The spot rotates by \(2\pi p/g\) by transverse equivariance. Since \(\gcd(p,g)=1\), the full image is invariant under all rotations by \(2\pi m/g\).

Both statements remain valid for a stationary wedge paired with a moving wedge, giving \(g=1\). Equal signed rates, fewer than two active wedges or all stationary motors give constant radius. The inverse image of any radial band is then connected or empty.

## A lower bound on g using connected components

Choose a nonempty core of observed points with radii in a band \(I=[a,b]\). For one-sided tests use \(I=[0,b]\) or \(I=[a,\infty)\). Form the enlarged cloud of all points whose radii are within \(2e\) of \(I\). Join two enlarged points whenever they are at most \(2e\) apart. This graph records exactly the intersections of their closed radius-\(e\) disks.

Each core point is within \(e\) of some actual spot in the band expanded by \(e\). Conversely every scan position in that expanded band is within \(e\) of an enlarged point. These two implications use both directions of Hausdorff closeness and the reverse triangle inequality. A connected scan arc in the expanded band lies in one connected component of the finite disk union. Every graph component meeting the core contains a contact with such an arc, because the core point's own disk contains its matched position. Thus the number \(c\) of components meeting the core satisfies

\[
 c\le g\quad\text{for a one-sided threshold},\qquad
 c\le 2g\quad\text{for a bounded interior band}.
\]

A constant-radius trace allows at most one component meeting the core. A certificate uses only bands forcing \(g\ge G\ge2\), excluding all constant-radius cases at the same time. Tied radii can be included in the expanded set while using only a subset of core points. This can only weaken the bound.

The code scales to integer coordinates with \(R=2e\) in scaled units. For a point of squared radius \(a\), the largest possible squared radius within \(R\) is bounded above by \(a+R^2+\lfloor 2R\sqrt a\rfloor\) for integer squared radii. The corresponding lower bound is zero when \(a\le R^2\), and \(a+R^2-\lfloor 2R\sqrt a\rfloor\) otherwise. Radius sorting and integer square roots therefore suffice. Two union–find sweeps maintain the marked component count as the core and enlarged thresholds move through the sorted radii. The optional interior search tries 48 bands. The verifier reconstructs only the final band, using a graph traversal independent of the sweeps.

## Excluding all remaining rotational orders

If the scan has order \(g\), each observed \(u\in P\) has a partner within \(R\) of every rotation of \(u\) by \(2\pi m/g\). This follows from the Hausdorff triangle inequality applied to the rotated cloud. Only partners with radial difference at most \(R\) are possible.

Take an exact rational rotation \(V\) and an integer \(B\ge G\). Suppose for some observed \(u\) every radially eligible partner \(v\) satisfies

\[
 \|Vu-v\|>R+\frac{22}{7B}\|u\|.
\]

For every \(g\ge B\), a power of the order-\(g\) rotation lies within \(\pi/g\) radians of \(V\). The corresponding displacement from \(Vu\) is at most \(\pi\|u\|/g\), contradicting the displayed inequality. A single empty sector therefore excludes infinitely many orders. The implementation proposes angular gaps using floating-point angles, converts the proposed rotation to a rational unit vector by stereographic projection, and checks the inequality by strict integer comparisons and sign-preserving squaring. Floating-point estimates never certify a gap.

For each remaining integer \(G\le g<B\) the certificate gives a point index and a single power \(m\). The verifier uses [directed trigonometric intervals](../realizability_2026_12_22/engine/bounds.py) to enclose its rotation by \(2\pi m/g\). Exact lower bounds on distance from that enclosure to all eligible partners must strictly exceed \(R\). The verifier checks that the order list has no omissions.

Search is partial. The graph budget is 700,000 edges. The direction search uses at most 64 selected radii and a large-order cutoff at most \(\max(32,G)\). If any step is inconclusive, the result is unknown. A successful certificate excludes every count through two, irrespective of the absolute motor speeds, number of repeated cycles or frequency cap used by a separate fitting algorithm.

## Example

The following symmetric V shape has two disconnected outer branches. Each branch is a connected chain of error disks. The upper threshold forces \(g\ge2\), while a missing angular sector excludes all \(g\ge3\) and the half-turn test excludes \(g=2\).

~~~python
from research.full18.blind_shape_2026_12_22 import lower, radial

points = [(i, sign * 4*i) for i in range(17) for sign in (-1, 1)]
assert lower.exclude(points, "2.1", 2) is None
proof = radial.exclude(points, "2.1")
assert proof and radial.verify(points, "2.1", proof)
~~~

This example demonstrates a lower bound. A separate optical witness is needed to show that any particular count can trace the target.
