> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_CONE_INDEPENDENT_REVIEW_2026_09_27.md)

# Independent review of the optical cone envelopes

Date: 2026-09-27. Reviewed module:
`risley_lattice/optical_cone_envelopes_2026_09_27.py` and the proof in
`OPTICAL_CONE_ENVELOPES_2026_09_27.md`.

Verdict: the signs, concavity argument, singleton cases, and local reuse
conditions are sound. This is a necessary-constraint construction on the
supplied polynomial graph, preserving all eighteen original unknowns.

For `w²=x²+y²`, `w>=0`, and rational `c²+s²<=1`, the exact identity

```
w²−(cx+sy)²=(c²+s²)(w²−x²−y²)
            +(1−c²−s²)w²+(cy−sx)²
```

proves `w>=|cx+sy|`, hence the returned support `w−cx−sy>=0`.
This includes `w=0`. The adapter correctly checks the negative stored
identity sign for glass and air blocks and the positive sign for beam and
face-root blocks. Directions outside the unit disk are rejected. The proof
does not depend on a finite set of direction tests.

On the convex right cone `n>|x|`, the glass root
`f(n,x)=sqrt(n²−x²)` has Hessian

```
H=−[[x²,−nx], [−nx,n²]]/f³,
[v_n,v_x] H [v_n,v_x]^T=−(x v_n−n v_x)²/f³ <= 0.
```

The code's rectangle condition places its entire source rectangle in this
cone. Its integer-square-root construction gives downward dyadic corner
values. A plane below every downward corner is below the actual corner
values; affine interpolation and concavity put it below `f` throughout the
rectangle. Enumerating supporting corner triples is sufficient to produce
valid lower planes; validity does not require proving that every possible
support plane was enumerated. Degenerate rectangles reduce to a chord in
one coordinate or a constant at one point. The original variables remain.

Lower planes additionally require the actual positive `B` root branch.
The local attachment function reconstructs the actual source root equation,
branch, corner bounds, and planes. It ignores reported plane coefficients.
Containment is required for both `n` and incoming direction `x`; those are
the only coordinates defining the lower plane's scope. A full source-graph
fingerprint is unnecessary here because every mathematical dependency is
rechecked against the target graph. Unrelated changed constraints cannot
invalidate a consequence of the retained root equation and root branch.
The caller must retain that target graph and its original bounds.

The compact independent control
`experiments/optical_cone_independent_review_2026_09_27.py` verifies the
Lorentz identity and Hessian exactly, all four source port kinds, downward
corner arithmetic, both one-coordinate singleton cases, the point case,
enlarged-rectangle rejection, forged-plane reconstruction, source-equation
mutation, and negative-root rejection. Its report is
`experiments/results/constructive_turbo_2026_09_27/optical_cone_independent_review.json`;
it binds this review and the root module/note to their current hashes.
This complements the author's larger 1,892-check control rather than
repeating its scalar comparisons.

No optical records, states, forward calls, optical graph contractions, or
inverse trials were used. This review certifies the stated necessary
inequalities, not physical existence, global uniqueness, convergence, or
completion of a full18 inverse search.
