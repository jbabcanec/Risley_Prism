> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FLAT_TERMINAL_REFERENCE_SOURCE_V18_2026_09_27.md)

# An authenticated flat-terminal reference with all eighteen candidate inputs

This is the actual-source symbolic reference missing from the generic v17
terminal harmonic and reference-face certificates. It instantiates no
observation, physical state, rotor value, optical expression or derivative.
It does not prove an actual optical exclusion. All v1-v17 files stay frozen.

The new module is
`risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py`.
Its public compiler is `compile_flat_terminal_reference(graph, row_keys=...)`;
the reconstruction verifier is `verify_flat_terminal_reference`.
The numerical optical gate is deliberately outside this module.

## 1. Existing source and the precise reference identity

The frozen reduced graph expresses the output, separately for either axis,
using original physical prism order. Write x2 for the incoming air-direction
sine at the third prism, z2=sqrt(1-x2^2), and

    K2=M2*M1,
    H2=M2*Bg1+Bg2,
    J2=M2*T1+T2.

Here Bg_i=M_i*x_(i-1)/sqrt(n_i^2-x_(i-1)^2), T_i is the outgoing air
slope, and b is the original beam tangent in that axis. The position before
the last glass entry is

    P2=K2*(p+6*b)+3*H2+gap*J2.

Flatten only the third tilted face. The flat entry and flat exit then give
M3=1, Bg3=x2/sqrt(n3^2-x2^2), T3=x2/z2. Consequently

    F0=P2+3*x2/sqrt(n3^2-x2^2)+d_W*x2/z2.             (1)

The terminal glass remains continuous and unknown. Formula (1) depends on
the first two prisms, all three glasses, beam and geometry/source, but not
on the third rotor's speed, phase or wedge. No division by a wedge is used.
At a fixed nonlinear input its four common affine columns, in order, are

    (d_W, gap, source_x, source_y),
    coefficients (T2, J2, K2, 0) in X,
                 (T2, J2, 0, K2) in Y,
    constant 6*b*K2+3*H2+3*x2/sqrt(n3^2-x2^2).        (2)

These identities are old transfer algebra specialized to the v17 reference;
neither the affine reduction nor flattening is claimed as a new inverse.
The source-bound compilation and reference/candidate distinction are the
new interface supplied here.

## 2. Which physical points the reference represents

The original candidate retains all eighteen coordinates and every original
source restriction. Assume the candidate is native, strictly transmitted,
all three wedge angles are at most15degrees, and the selected coordinate
satisfies the v16 compatible-output gate

    |F| <= d_W/14-17501/25984.

Then all three original root squares have the half-margin. In particular
|x2|<1/sqrt(2). The frozen v17 terminal harmonic theorem proves that
flattening the last face stays on the same transmitted branch and
|F0|/d_W<13/8. Its complete comparison path also has the half-margin.
Thus (1) is a well-defined original flat-terminal reference at every such
candidate. The original output gate and native fifteen-degree membership
are not tested by this symbolic compiler; downstream data/box gates must
prove them with the same original frame and error contract.

The reference is **not another feasible point of the candidate cell**.
The source may restrict a3 to an interval excluding zero, or impose extra
constraints that flattening violates. The comparison still applies: zero
wedge lies in the global native prior, and all other reference coordinates
are unchanged. The actual candidate's interval and all extra constraints
remain obligations. The compiler neither intersects its a3 cell with zero
nor broadens or edits that cell. In particular a positive-wedge candidate
cell is not discarded because the internal reference uses a3=0.

## 3. Reuse of the universal extension, with its correct scope

The compiler first authenticates the actual graph with the frozen
`center_extension_compiler.compile_center_extension(..., data_radius=None)`.
That procedure reconstructs and checks the original equations, guards,
variable order, native binary-rational glass priors, tightened source bounds,
sample clock and output association. It permits constraint-preserving
extensions and records their source fingerprint. Diagnostic operation lists
are not trusted as replacements for the canonical equations.

The saved universal extension is defined on the fixed rational outer prior.
Its source theorem states agreement with transmitted physical points in
that prior. This is not a claim that positive later **exit roots** hold
uniformly. They may approach zero. Distinct **air-vertical components** have
the prior-wide lower bounds (51/100,9/100,27/10000), proved in
`OPTICAL_MARGIN_SHARPENING_2026_09_27`. Hence output values remain bounded
there even though later-root derivatives need not. These proved ranges
make the universal transfer clamps inactive on physical agreement points.
The optional data-radius extension has different agreement hypotheses and
is not used here.

For this application the narrower proof is sufficient: qualifying rows have
the half-margin, their flat reference is transmitted, and it remains in
the global native/theorem prior. The universal extension evaluated at the
internally flattened coordinates therefore agrees with (1). Outside this
subset the emitted expression is merely the explicitly defined universal
extension at a3=0. It is not relabeled as unclipped physical optics and its
small residual would not establish a physical solution.

This off-subset extension also avoids introducing an unguarded reciprocal
of sqrt(1-x2^2) on a broad untransmitted box. A future enclosure can evaluate
the complete defined extension while using its physical equality only on
the qualified compatible subset. No enclosure is executed here.

## 4. Exact symbolic transformation and dependency checks

The original fourteen nonlinear inputs are

    h1,h2,h3,a1,a2,a3,p1,p2,p3,n1,n2,n3,b_x,b_y,

with h_j=tan(pi*dt*N_j), a_j=tan(wedge_j), p_j=tan(phase_j/2), and beam
tangents b_x,b_y. Four affine inputs are appended in the order

    d_W,gap,source_x,source_y.

All eighteen candidate inputs remain. The actual source uses dt=1/20 and
one to200 exact-grid samples, with physical prism order unchanged. Exact
native angular membership is a separate obligation; outer rational tangent
bounds are not silently equated to exact degree intervals.

The compiler preserves the **entire original extension DAG prefix**, then
translates every node with only a3 replaced by the exact rational zero in
the reference copy. Safe rational constant folding includes addition,
multiplication by zero/one, squares, rational reciprocals with nonzero
constant denominators, exact rational square roots, and constant min/max.
It never cancels x*reciprocal(x), changes a radical's sign, or guesses a
nonconstant clip branch. An invalid constant reciprocal or root is retained
as an operation, so cancellation cannot erase its domain obligation.
Every original domain and every unresolved translated domain survives.
This is symbolic algebra, not an optical evaluation at a parameter vector.

The translated five coefficient outputs are assembled with the same four
affine input nodes at every row. Structural ancestry then proves:

- no selected reference or coefficient depends on h3,p3,a3;
- every selected reference still depends structurally on terminal glass n3;
- no coefficient depends on an affine coordinate;
- the opposite-axis source column is the exact constant zero;
- every reference has its caller-owned original (sample,axis) output index.

Dependence on some other coordinate may disappear at particular symbolic
rows, for example speed at sample zero. All inputs and candidate priors
remain; structural dependence is not an identifiability statement.

The complete200-row compilation has94,750 original extension nodes and
161,154 final nodes,400 paired scalar outputs and18 inputs. These are
symbolic declarations, not evaluated records or a runtime estimate for
subsequent interval bounds.

## 5. Replay and interface to the next gate

The returned declaration supplies `row_bindings`, each with `sample`,
`axis`, `row_key`, `actual_output_index`, `reference_output`, `beta_output`
and `matrix_outputs`. `physical_input_bounds` and `candidate_input_bounds`
are identical mappings of all eighteen source-tightened coordinate bounds.
The complete native outer bounds, original prior descriptors, original
sample count, exact sample step and full source fingerprint are also bound.
The native four-affine box and any source-tightened affine bounds are both
recorded; they are not conflated.

`verify_flat_terminal_reference` freshly recompiles from the actual source
and caller-owned row selection, then checks full equality and a canonical
digest. A returned fingerprint alone does not authorize source use. The
simple `candidate_input_box` helper checks exact containment only and must
be used after source replay; it does not itself authenticate a modified
compilation or prove native membership.

Formal observations and independent exact unit-rotor weights can be added
by the v18 harmonic adapter. It must keep both closed terminal-amplitude
sectors, verify the actual fifteen-degree chart and amplitude enclosure,
prove qualifying output gates for both axes at every selected sample, and
retain the original per-axis RMS sample count. It can then compile the
entire shared correlation and its16 affine corners from these reference
outputs. No observation, including zero, is introduced by this compiler.

All original source restrictions remain candidate obligations. The reference
does not prove their feasibility, original native membership, qualifying
outputs, a useful optical exclusion, full18 recovery or global runtime.
The module closes the actual flat-reference association needed by that
next whole-cell gate; it supplies no numerical confinement claim.
