> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_CONE_ENVELOPES_2026_09_27.md)

# Certified optical root envelopes in the shared graph

September27,2026. This implements a previously established enclosure idea
from `OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md`; it is not a new convex-hull
theorem. The new contribution is a source-checked connection to the actual
reduced optical graph and exact verification that its finite LP relaxation
can be strengthened. No observation, ray state or optical inverse was evaluated.

Implementation: `risley_lattice/optical_cone_envelopes_2026_09_27.py`.
Control: `experiments/optical_cone_envelopes_control_2026_09_27.py`.

## Root identities retained by the graph

The canonical source contains, with the indicated positive branches,

\[
B^2+x^2=n^2,\quad B\ge0,\ n>0;
\qquad u^2+t^2=1;
\qquad Q^2=1+W^2,\ Q>0;
\qquad q_b^2=1+b^2,\ q_b>0.
\]

Here \(x\) is the incoming horizontal direction and \(B\) the scaled
vertical glass component. The same unknown \(n_i\) is used at every sample
and both axes. The adapter checks the coefficients and sign of each actual
source equality, together with the nonnegative cone-axis bound. A matching
variable name alone is insufficient. All original equations and all18
physical coordinate slots remain unchanged.

## Global rational cone supports

For any verified block \(w^2=x^2+y^2\), \(w\ge0\), and rational
\(c^2+s^2\le1\), the inequality

\[
w-cx-sy\ge0
\]

is necessary. The checker recomputes the exact polynomial identity

\[
w^2-(cx+sy)^2=(c^2+s^2)(w^2-x^2-y^2)
 +(1-c^2-s^2)w^2+(cy-sx)^2.
\]

Its nonnegative right-hand side and \(w\ge0\) imply the support inequality,
including at zero. Rational unit vectors avoid rounding a trigonometric
direction. Directions with squared norm greater than one are rejected.
The default finite directions differ between the positive-root graphs
\(\sqrt{1+v^2}\) and the air/glass circles. No finite list is claimed to
equal the entire second-order cone.

These supports are global for the supplied graph's root identity and branch.
They need no additional transmission margin, speed separation, wedge sign,
or known glass index. A port budget simply omits remaining cuts.

## Local affine lower planes for the glass root

On a rectangle with \(n_- > \max(|x_-|,|x_+|)\),
\(f(n,x)=\sqrt{n^2-x^2}\) is concave. Its Hessian is

\[
-\frac1{f^3}
\begin{pmatrix}x\\-n\end{pmatrix}
\begin{pmatrix}x&-n\end{pmatrix}.
\]

Compute a downward dyadic bound for each of the four corner values. Any
affine plane below all four lower bounds lies below \(f\) everywhere on
the rectangle: express a point as a convex combination of corners and apply
concavity. The code enumerates corner triples and retains exactly those
planes satisfying all four rational corner inequalities. Coincident corners
reduce to a one-dimensional chord or a constant; the original variables
remain in the coordinate map.

The resulting cuts are \(B\ge\alpha n+\beta x+\gamma\). They preserve
correlation with the unknown shared glass index; replacing the root by an
independent interval discards that information. The cut certificate records
its two-coordinate source rectangle. Reuse requires the target rectangle
to be contained in it. The checker reconstructs corner bounds and planes
from the actual source equation and bounds, ignoring reported plane values.
These local planes must be discarded or revalidated after a sibling hull
or any enlargement of their source rectangle.

## Exact evidence of stronger relaxation

An isolated root-block control uses \(n\in[13/10,9/5]\),
\(x\in[-1,1]\), \(B\in[4/5,181/100]\). This exact-decimal scalar
fixture is not the full graph's stored-binary prior; full graph compilation
uses its original endpoints. The symmetric lower plane has no \(x\) term:

\[
B\ge \alpha n+\gamma,
\quad \alpha\approx1.3320011368355382,
\quad\gamma\approx-0.9009390915943921.
\]

For the correlated auxiliary \(q=B-\alpha n\), the existing verified
McCormick LP yields a lower bound about \(-0.990488877379603\). Adding the
corner plane yields about \(-0.9009390915943921\). These decimals summarize
exact residual-corrected certificates saved in the report.

There is also an exact witness for strictness, independent of numerical LP
optimality. With algebraic coordinates \(n=31/20\), \(x=0\), \(B=23/20\),
the control constructs lifted product values obeying every old McCormick
bound, equality and inequality, while violating the new plane by more than
\(1/100\). The coordinates deliberately fail the original root equation.
This is a **relaxation pseudo-point**, not a physical ray or observed record.
Removing it proves that the new inequality adds information to the old LP.

The control passes1,892 checks, including1,755 exact scalar lower-plane
comparisons, source-polynomial corruption, positive-root guards, singleton
rectangles, widened-cell rejection, and reconstruction after forged plane
metadata. The actual reduced graph was structurally compiled at1,3 and200
samples; at200 samples all3,602 ports were located and a bounded prefix of8
ports checked/generated. No full200-sample envelope sweep or optical graph
contraction was run. Root/rectangle guarantees follow from the identities and
concavity proof, not from the finite scalar comparisons.

## Remaining work

The envelopes are necessary constraints for unobserved optical directions.
They neither turn those directions into observations nor prove that a
surviving outer cell contains a transmitted solution. They can accompany
output-geometry elimination and shared-material cuts, with every cut's
scope retained. Their effect on unknown hardware from an actual scan remains
unmeasured; full18 reconstruction and the requested at-least15-degree inverse
guarantee remain open.
