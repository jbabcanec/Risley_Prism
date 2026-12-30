> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PARTIAL_INNER_MINORANT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the partial-inner Taylor minorant

The implementation in `partial_inner_minorant_v13_2026_09_27.py` is a
generic theorem kernel. This audit uses only independently specified
nonoptical expressions. It neither instantiates an optical observation
nor evaluates an optical graph, parameter box, derivative or residual.

For every fixed outer parameter h, Taylor's theorem is applied on the
inner segment from x0 to x. The base evaluation encloses all h in H.
The interval direction is the whole displacement box X-x0, with zero
outer direction. The frozen series coefficient c2 is one half of the
directional Hessian; Taylor's integral remainder is a convex average of
these c2 values. There is no additional factor of one half. Subtracting
arbitrary rational slopes before multiplying the gradient errors by
the signed displacement box gives a valid affine lower bound throughout
the original product H times X. Taking a point on the outer midpoint
instead would not establish this conclusion.

The independent controls exercise asymmetric negative curvature with an
attained lower bound, an outer-inner bilinear term with deliberately
noncentral requested slope, a two-inner mixed Hessian at a nonzero anchor,
and generic reciprocal and square-root expressions. All comparison values
are exact rationals; the square-root comparisons use independently chosen
perfect squares. There are 786 comparisons, including 729 points in the
mixed polynomial product. These finite comparisons supplement the proof
and guard implementation mistakes; they do not replace interval inclusion.

Additional controls check unused original domain violations, three resource
limits, altered original and base boxes, direction corruption, wrong affine
constants, precision changes and Boolean/integer aliases in replay. The
certificate remains explicit that it provides no optical source provenance
or profile exclusion on its own. No substantive defect was found in the
generic theorem or implementation. The actual-source adapter receives a
separate source and mathematical review; numerical optical certification
and feedback remain unexecuted.
