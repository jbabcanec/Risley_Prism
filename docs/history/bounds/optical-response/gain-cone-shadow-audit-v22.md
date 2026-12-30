> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GAIN_CONE_SHADOW_INDEPENDENT_AUDIT_V22_2026_09_27.md)

# Independent audit of the gain-cone quotient limitation

The v22 author claim is sound with its stated scope. The invariant concerns
the exact necessary relaxation with universal response constants, not the
original optical output map, numerical interval widths or every future
hardware-dependent constraint. No author files were changed.

The original all-flat baseline is correctly expressed in beam tangent t:
the plate contribution is
`3*t/sqrt(n^2+(n^2-1)*t^2)`. The same gap, distance and all three glasses
enter both axes; two source coordinates compensate the two baseline
changes. For fixed rotors, wedge sines and distance, six nuisance coordinates
`(n1,n2,n3,g,t_x,t_y)` therefore parameterize an actual graph in parameter
space, with `p_a=b_a-H_a`. Its tangent matrix has an identity six-row block.
The baseline differential annihilates it and has rank two because of the
source identity block. This is an explicit six-dimensional local fiber,
not a heuristic subtraction of equation counts.

Native interior and strict original operation domains are essential. A
small open neighborhood preserves them by continuity. The statement makes
no six-dimensional-neighborhood claim at every prior boundary. Source
prefix domains do not make the independent relaxation output equal the
original computed output. The author explicitly retains this distinction.

Static review confirms that v19 support depends on nuisance coordinates
through the common baseline only, after factoring positive distance from
the gain support. Universal v20/v21 pair costs and endpoint-derived noise
chords add no nuisance dependence. The new v22 phase-free graph relaxation
also only uses distance, amplitudes, speed-return bounds and record/noise
quantities. Source-driven qualification must be the declared direct
record/distance test for this conclusion; arbitrary newly supplied
glass-dependent guards or coefficients are outside it. Accidental equality
of coarse interval results is not required or asserted.

The stronger seven-dimensional fiber is limited to the particular affine
shadow response. Its five fixed-rotor invariants are three signed products
and two baselines; the amplitude/source Jacobian minor is `d^3>0`.
Equality of all shadow records forces equality of those five invariants
only under the stated rank-five feature hypothesis. This does not establish
an optical ambiguity, even with a nonzero or independent frequency design.

I independently reconstructed the terminal formal coefficients using a
truncated polynomial ring and reciprocal recursion, rather than rerunning
the author's square-root series command. They give
`c1=d(n-1)`, `c2=-P(n-1)`, and
`c3=d(n-1)(n^2-n+1)/2`. The odd combination
`F(2z)-F(-2z)-2F(z)+2F(-z)` has leading coefficient
`6d(n-1)(n^2-n+1)*z^3`, strictly positive on the native glass/distance
range. Thus the original nonlinear response carries information discarded
by every constant-gain affine shadow. Obtaining that information from the
actual 200 unknown-state rows is not proved by this formal identity.

Independent controls additionally check a different nonlinear polynomial
baseline chart with six compensated directions and commuting tangent
fields, symbolic submersion minors, the exact seven-direction product
compensation, and typed source/report scope bindings. Only free symbols,
exact constants and static source reads are used. No optical expression,
state, physical rotor, observation, derivative box or inverse is executed.

The practical conclusion is precise: adding more universal-gain pairs or
optimizing more dual weights cannot by itself identify these six nuisance
coordinates. Shared hardware-dependent nonlinear residual constraints can
break the quotient, and are not ruled out by this audit.
