> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_RELAXATION_COMPOSITION_2026_09_27.md)

# Necessary optical constraints in one bounded quadratic graph

The compiler in `risley_lattice/optical_relaxation_2026_09_27.py` combines
the prior-wide margin overlay, optical cone envelopes, shared paired-axis
energy lift, and division-free output/geometry bridge. It operates on the
actual symbolic reduced transfer equations while retaining all eighteen
unknown physical coordinates and native priors. There is no observation
instantiation, physical-state evaluation, optical propagation, LP solve or
contractor visit in this construction or its controls.

## Quantified preservation claim

Let G be the recognized original reduced graph, including every supplied
additional constraint, and let B be a caller-certified complete source cell
inside its declared outer bounds. Every solution of G in B extends to a
solution of the returned graph: the original coordinates keep their values,
and each newly introduced energy or determinant variable takes its defining
polynomial value. Conversely, projection of a returned-graph solution onto
the original coordinates satisfies every original constraint and lies in B.
Thus the added necessary inequalities preserve the original real solution
set under projection. They may strengthen a quadratic LP relaxation without
changing the original nonlinear solution set.

This statement concerns the source graph's declared closed outer model.
It does not turn that outer model into a strictly transmitted physical
existence test, remove the exact-grid/native-sampling distinction, or prove
inverse uniqueness. A nonempty graph is not a reconstructed optical system.

## Construction and locality

1. Check every original source equation, guard, native prior and bound using
   the margin adapter; also check the complete output index map. Intersect
   auxiliary bounds with the prior-derived theorem and retain four forward
   direction inequalities per axis/sample/prism. No physical prior shrinks.
2. Add selected exact rational Lorentz supports and lower glass-root corner
   planes. Corner planes are proved only on their defining rectangles. The
   returned graph keeps those rectangles as permanent bounds.
3. Define selected paired-axis energies and retain both material/wedge
   envelopes and ordered cross-sample material inequalities. The same
   unknown index and wedge appear across both axes and all selected samples.
4. Retain same-axis source-cancelled output differences and selected
   cross-axis shared-distance/gap identities and sign-free geometry cones.
   No determinant is divided out, including on rank-deficient branches.

Each extension copies all preceding equations, inequalities and priors. Its
auxiliary bounds follow by exact polynomial interval enclosure. Therefore
the preservation theorem follows by induction through the four checked
layers; omitted selections weaken the relaxation but cannot exclude a
source solution. Namespace collisions and malformed source data return
unresolved. Exceeding energy/geometry construction caps returns unresolved
without a replacement graph. An empty intersection with a proved global
auxiliary bound certifies exclusion only for that supplied source cell.

The source and final graph fingerprints bind complete names, coordinates,
priors, equations, inequalities, output metadata, sampling and bounds.
`verify_optical_relaxation` reconstructs all stages from the actual source
and requested selections before comparing the final graph; statistics and
claimed proof flags are not authority. `relaxation_for_cell` accepts only a
complete-coordinate subcell of the original compilation cell. In particular,
child-local corner planes and geometry cones cannot leak into a larger hull.

## Scope of the executed control

The three-sample control includes every cone port, all three prisms' paired
energies, both orders of each sample pair, and geometry pivots coupling both
axes. All rows remain quadratic, every original row remains, and all eighteen
physical intervals are unchanged. Corrupted source equations, guards, output
metadata, final inequalities, priors and auxiliary bounds are refused. Nested
cell and resource-cap cases check the failure paths. Evaluation entry points
are patched to raise throughout the symbolic construction.

The 200-sample control retains all 17,243 original coordinates, adds 27
energy/geometry auxiliaries, includes all 4,800 margin inequalities, and
selects 32 of 3,602 available cone ports plus sparse energy/output couplings.
This is full-source symbolic compilation with bounded cut selection, not a
full cone sweep or an optical solver benchmark. The next open obligation is
effective and certified observed-data contraction/recovery. Compiling stronger
equations is a concrete integration step, not completion of that obligation.
