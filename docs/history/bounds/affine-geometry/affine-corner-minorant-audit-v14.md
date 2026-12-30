> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_CORNER_MINORANT_INDEPENDENT_AUDIT_V14_2026_09_27.md)

# Independent audit of the16-corner residual reduction

The original DAG is retained as a prefix. Exact structural extraction appends
coefficients independent of the four affine inputs; every supported output
operation reconstructs its constant and four linear parts. Products with two
dependent factors and nonlinear operations on dependent affine inputs are
refused. Such a refusal can be conservative after cancellation, but cannot
create an invalid affine claim. Original inactive domain operations remain
guarded by the frozen v13 evaluator.

An initial reconstruction from separate affine coefficients lost an
outer-variable cancellation: (D-G)h became D*h-G*h during interval
evaluation. This was conservative but weakened the independent fixture's
intercept to2. The corrected compiler uses extraction only to establish
affinity, then substitutes the four corner constants into the original
output ancestor DAG. It reuses every affine-independent node and preserves
the original grouping. All16 independent V/G/Q formulas now agree, giving
11/4. The entire original prefix still guards canceled domain operations.

Each corner program fixes only the affine expression coefficients, keeping
the eleven other outer inputs and three wedge inputs in their original
boxes. The five-coordinate minorant follows by positive product-barycentric
interpolation of the16 corner inequalities with common wedge/source slopes.
All original unknowns remain covered. The minimum intercept alone would
not combine independently chosen corner slopes.

The independent generic fixture has three wedge variables, four affine
variables and a varying outer parameter. Its expression is

    7+(d-g)h+p(1+x+2y)^2+q(x-1)^2+g z^2.

All16 base intervals, gradients and half-second remainders are derived
independently as exact rational formulas. The common intercept is11/4.
It is twice the frozen v13 five-inner Taylor intercept11/8 on
the same full box with the same slopes. The controls also verify256 exact
product-corner values and a non-midpoint16-term barycentric identity.
They exercise original unused-root failure, nonaffine refusal and altered
domain, slope and intercept replays. These are generic examples only.

Source review of `seven_degree_affine_corners_v14_2026_09_27.py` checks fresh
v13 source compilation, all18 retained inputs, formal row targets, exact
original affine-box matching and reconstruction of raw signed residuals.
Noise is applied once to the selected-row incompatibility gate. Numerical
optical entrypoints are source-reviewed, not executed. Their ready status
would certify a minorant, not the anchor/sign/transport hypotheses needed
for v12 feedback. No substantive mathematical defect was found.
