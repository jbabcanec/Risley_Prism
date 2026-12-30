# Exact contact on assigned December clocks

[Implementation](algebraic.py) · [Checks](test_algebraic.py) · [Solver guide](README.md)

The input is a finite list of rational planar readings, a rational inclusive error per coordinate and assigned rational times. Ordered grids use the engine's full normalized clock. This preserves existence because a positive step can be stretched to the deadline while slowing the motors. Without a deadline all increments modulo one turn can be realized with a step of \(1/7\) seconds. More than one grid sample at deadline zero is impossible. Timed rows may repeat a time or use negative offsets. All eighteen settings vary under the December prior.

## A fast exact family

A three-wedge scanner realizes every centered circular trace of radius up to **164.5656 mm** with common constant angular velocity within the speed range. This also includes a stationary point. This observation uses a single common speed and equal radius throughout the trace. The separate [162 mm construction](wide_proof.md) handles changing radii and free exposure times with positive error.

Set all three tangents equal to \(r\), the glass indices to \(31/20\), both gaps to 15 mm and the screen distance to 200 mm. Use normal launch from the axis and align all three wedges along the positive horizontal direction. Denote the resulting horizontal reading by \(X(r)\). The vertical coordinate vanishes. The interval calculation in **disk_radius_lower()** performs two traces at 96 bits. The first proves strict physical traversal for all three tangents varying independently in \([0,3249/10000]\), with all three oriented horizontally. The second encloses the common upper endpoint and gives

\[
X(0)=0,\qquad X(3249/10000)>164.5656\ {\rm mm}.
\]

The first equality follows directly from flat normal incidence. The strict signs ensure continuity. For any desired radius \(R\) up to the certified endpoint lower bound, choose the **least** \(r\) on this closed segment satisfying \(X(r)=R\). The intermediate value theorem and compactness guarantee that this prescription specifies a real scanner. There is no monotonicity assumption. When \(R^2\) is rational the least root is real algebraic, since all the operations in the aligned trace admit polynomial equations and sign tests with rational coefficients.

The receipt contains the first predicted point \(P\), a signed time step \(h\), its origin \(t_0\), and a unit complex rotation \(w\). Use \(R=|P|\), all three speeds \(\arg(w)/(2\pi h)\) in turns per second, and initial angles \(\arg(P)-t_0\arg(w)/h\) in radians modulo a turn. Use zero angle for the origin point. Rotational covariance of the exact equations gives \(w^kP\) at \(t_0+kh\). This is an implicit hardware prescription. It avoids rounding the tangent at a zero-error contact.

The verifier recomputes the construction. For changing positions the first pair with distinct times gives a candidate rational rotation by complex division if the two norms are equal and nonzero. The speed check compares its cosine with an upper enclosure of \(\cos(7\pi |h|)\) when \(|h|<1/7\). Special rational values at exact angular endpoints are treated separately. Larger steps allow the complete unit circle. Each predicted coordinate is then checked with rational arithmetic against the original bands. The fast test may decline sparse steps or oversized intermediate powers. If a common point exists inside all target rectangles at positive tolerance, the nearest such point to the origin gives the stationary candidate. Failure to construct an orbit never implies impossibility.

## General polynomial decision

The [November clock graph](../../total_decision_2026_11_18/clock_graph.md) supplies only polynomial operations, the native speed representation and the clock links. Its physical prior is replaced by the December settings here. Let \(D\) be the least common multiple of 20 and all timestamp denominators. For each motor store \(v=\tan(\pi N/20)\), and let \(z=(1+iv)/(1-iv)\). A unit rotor \(w\) satisfies \(w^{D/20}=z\). Require \(\Re(w^{2^j})>0\) for all binary doublings through the highest bit of \(D/20\). Starting from the principal angle, each doubling remains in \((-\pi/2,\pi/2)\) because its cosine is positive and the previous angle had magnitude less than \(\pi/2\). Thus \((D/20)\arg w\) lies in \((-\pi,\pi)\) and equals \(\arg z\). Conversely every allowed motor rate satisfies these tests. The routine uses binary powers and conjugates for negative ticks.

The remaining two rotor coordinates are its initial transverse slope \(U=(u_x,u_y)\), including its magnitude. Its value at a sample is \(w^{Dt}U\), so zero wedges and every starting phase are included. Writing \(s=|U|^2\), the inequalities \(9s\le1\) and \(1-10s+5s^2\ge0\) select the closed 18-degree wedge cap. The polynomial is the real part of \((1+i\sqrt{s})^5\). For the speed and launch coordinates, the shared cap routine clips the largest squared coordinate into the isolator for its allowed limit, then tests the sign of the cosine numerator. The respective positive roots of \(\Re(1+ix)^q\) are the fourth for \(q=20\), in \((0.61,0.62)\), and first for \(q=45\), in \((0.03,0.04)\). They are exactly \(\tan(7\pi/40)\) and \(\tan(\pi/90)\).

For each stage use transverse momentum \(q\), internal axial component \(H\), outgoing components \(Q,Z\), current position \(p\) and instantaneous slope \(u\). The direction equations are

\[
 H^2+|q|^2=n^2,\qquad |Q|^2+Z^2=1,\qquad Q-q+u(Z-H)=0.
\]

Require \(H,Z,H-u\cdot q,Z-u\cdot Q>0\). These signs choose the forward physical roots and exclude grazing. The entrance direction is the positively normalized launch vector. The first glass axial value is shared across all readings.

The geometry uses glass and air flights \(\alpha,\beta>0\). For \(G=g,g,d\) successively, the equations are

\[
 \alpha H=3+u\cdot(p+\alpha q),\quad
 \alpha H+\beta Z=3+G,\quad p'=p+\alpha q+\beta Q .
\]

The second equation adds the two plane equations. For fixed directions these are linear. Given the four global unknowns \(b_x,b_y,g,d\), the flights are uniquely determined in sequence since \(H-u\cdot q>0\) and \(Z>0\). The graph keeps the flights as local linear variables and accumulates positions directly as polynomial expressions. Equal times share a ray. The bounds on all settings and both final coordinates are closed. No geometry pivot, rank hypothesis or lower clearance cutoff enters this graph.

The resulting finite rational graph uses polynomials of degree at most three. A real solution has a real algebraic witness by real closed field transfer. A primitive element encodes its finitely many coordinates. Conversely, an empty graph admits a rational real Nullstellensatz certificate after expressing weak inequalities by squares and strict inequalities by positive inverse squares. The [positive verifier](../../total_decision_2026_11_18/algebraic_witness.py) checks polynomial remainders and isolated-root signs. The [negative verifier](../../total_decision_2026_11_18/nonexistence.py) checks an exact polynomial identity. The [completeness argument](../../total_decision_2026_11_18/nonexistence.md) for those general polynomial routines is independent of the old optical prior. The search alternates finite steps of both enumerations. With unbounded resources one of them terminates.

This last search has **no useful runtime guarantee**. It can be impractical even for a few readings. The fixed-dimensional algebraic complexity bound from the research note requires a different implementation using local elimination. Here a finite time budget can yield UNKNOWN. This is never accepted as a proof.

## Reproduce

Run from the repository root using only the Python standard library.

~~~powershell
python -B -S -m unittest discover -s research/full18/realizability_2026_12_22 -p test_algebraic.py -v
~~~

The moving-circle test checks 200 rational points with zero tolerance. A separate test supplies an independent rational Snell solution with one active wedge to exercise the full polynomial graph. Another example certifies a band contact and proves impossibility after shrinking the allowance by \(10^{-40}\) mm. These finite checks do not verify the general termination theorem.
