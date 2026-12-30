> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COFACTOR_CELL_PIPELINE_2026_09_27.md)

# A bounded proposal-to-cell cofactor pipeline

September 27, 2026. `cofactor_cell_pipeline_2026_09_27.py` composes the new
exact support extractor and expression compiler. Executable controls are
generic nonoptical DAGs only. No optical state, observation or expression
program is evaluated.

The pipeline makes one bounded attempt to exclude a caller's nonlinear input
box while retaining all four affine coordinates in their supplied box:

1. Enclose the actual coefficient DAG at a caller-supplied rational proposal
   point, or the input-box midpoint.
2. Form rational midpoint coefficients from that point enclosure. Use the
   exact minimax LP and conformal support compression to suggest five rows.
3. Recompile those rows from the original shared DAG, original targets and
   allowances, affine box and profile threshold.
4. Enclose the resulting correlated scalar expressions over the ENTIRE
   original nonlinear box. Exclude only on a strictly positive signed
   surplus lower bound.

The rational surrogate may differ from the exact coefficient values at the
proposal point. Its positive margin is only a support-selection heuristic.
It supplies no cell exclusion, optical-source binding or physical membership.
The final proof uses the original source expression, so proposal rounding or
a poor choice of proposal point cannot create a false exclusion. Failed
arithmetic, an unfinished LP, a nonseparating surrogate or an inconclusive
whole-cell bound all retain the box.

The source and input domain, ordered rows, observations, deterministic
allowances, full affine box, threshold, proposal point and resource settings
are reconstructed by the verifier. No statistical or condition-number test
replaces the strict final interval inequality. Threshold is included in the
optical radii once; the native prior radii are unchanged.

## Padding can matter beyond the proposal point

A support-minimal separator at a point may have fewer than five rows. Any
rank-increasing rows can pad it to a five-row cofactor without changing its
pointwise violation except for nonzero scale. The support extractor can
prefer unused optical rows, falling back to identity-prior rows. This is a
proposal heuristic, not a dominance theorem for regional bounds.

In the earlier September 17 five-row abstract family, the natural proposal
point q=0 has a four-row circuit because the first optical cofactor vanishes
there. Padding with the native distance-prior row gives a regional allowance
term proportional to the distance-prior radius times |q|, which is weak on
[-1,1]. Padding with the remaining optical row instead gives the full original
cofactor identity C=1, whose error is at most 6/8. The bounded composed attempt
then certifies the entire interval with surplus at least 1/4. Its independent
coefficient-box LP has exact lower zero. This is an executable composition
and row-selection improvement on an existing algebraic example; it is not
a new example or measured optical performance.

## Limits

This is one attempt, not an exhaustive support search or a fair subdivision
controller. Surviving a selected test proves no feasible point. The generic
source can represent arbitrary expressions, and the API explicitly makes no
optical-source claim. For optical use, the selected support must still go
through the actual-source/formal-data adapter and its amplitude/agreement
obligations. Those numerical optical paths remain unexecuted.

No general seven/fifteen-degree inverse, compatible full18 reconstruction,
positive global separation or useful all-case runtime is established.
