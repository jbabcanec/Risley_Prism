> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_AFFINE_BINDING_2026_09_27.md)

# Bind the extension, target tolerances and direct-cell profile in one gate

September 27, 2026. Implementation is
`risley_lattice/center_affine_binding_2026_09_27.py`. The numerical optical
entry points are provided for subsequent authorized use; none is executed
in this phase. Abstract affine arithmetic checks and source review are used.

The preceding compiler and arithmetic module prove that a declared coefficient
box encloses the chosen extension at every fourteen-coordinate input in a
caller-supplied nonlinear box. The exact affine backend supplies a lower
bound for every coefficient choice and every shared native hardware vector,
and one full four-coordinate hardware witness for its robust upper. This
module joins those already established implications and prevents the data
extension's amplitude premise from being used at the wrong tolerance.

Let the actual bound rows have exact targets y_i, deterministic coordinate
allowances a_i>=0, and an excess-profile threshold t>=0. Compatibility means

    |F_i-y_i|<=a_i+t for every selected row.

Consequently the triangle inequality implies

    |F_i|<=|y_i|+a_i+t.

In data mode the wrapper therefore requires

    max_i(|y_i|+a_i+t)<=R<165063/3125.

This is an actual checked arithmetic condition on the bound rows. It ensures
that every compatible physical point satisfies the root margins needed by
that exact data extension. It does not infer that the supplied allowances
bound measurement or storage errors, nor that an RMS allowance is already
coordinatewise. The physical coordinate origin must remain the original one.

`extension_affine_problem` first verifies the actual optical-source extension
enclosure with caller-owned source, inputs, selected rows, data mode and optional
precision. It then constructs the actual interval-affine problem using those
coefficients, the full native Z, caller targets and row allowances. The cap
test uses the same threshold that the returned binding records. Altering a
target, allowance, row selection, precision, source or data mode requires replay.

`certify_extension_profile` additionally replays the supplied exact interval-LP
certificate and calls the accuracy bridge at that SAME threshold. Because the
coefficients already enclose the complete input box, spatial_error is exactly
zero. Neither a global modulus nor the coefficient radius is charged again.
The checked lower l gives a strict source exclusion only when l>t; equality
retains the cell. Data-mode agreement is needed only at compatible points,
which the checked amplitude premise puts in the agreement subset. Universal
mode uses the transmitted-point agreement theorem directly.

The exclusion is scoped to the exact-grid closed transmitted source, the
declared nonlinear input box, selected rows and effective allowances. Sparse
rows retain their sparse meaning. Full record claims require the complete
row selection. The graph's angular box is an outer box; native angular
membership is not silently inferred from transformed coordinates. Any source
restrictions on affine coordinates or extra coupled constraints are retained
as source restrictions, while the optimizing fiber remains the full native Z;
this is a sound outer relaxation for a lower exclusion.

The returned upper hardware vector fits the extension formula at its stated
upper tolerance throughout the declared input box. It does not prove physical
existence, original root margins, native membership or satisfaction of any
extra source constraints. In particular the clipped extension's chi diagnostic
cannot establish the original physical margin. A physical candidate still
requires the original agreement/branch and native-membership gates.

This is a callable combined verification path, not a completed global search.
Its scalar cap calculations are exercised on abstract affine problems. The
actual optical enclosure-to-LP path is reviewed at source level and has not
been evaluated at an optical point or box in this work. No optical recovery,
empirical width, runtime or new inverse angle claim follows.
