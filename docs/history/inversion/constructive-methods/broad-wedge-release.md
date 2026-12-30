> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_RELEASE_2026_09_22.md)

# Five-degree wedge release through exact response slopes

This note records the larger-wedge inner construction. The physical scope
is all three glass indices in the original 1.3..1.8 prior, distance 50..200,
gap 2..15, both independent beam angles within 25 degrees, sourceswithin±5,
and signed wedge sines within 7/80. That sine box contains every signed
wedge angle through five degrees. The seven free hardware coordinates and
six rotor coordinates are fixed candidate inputs to this construction.
Selecting those outer coordinates remains a separate unsolved task.

**Complete result: the five-degree inner contraction is certified over
the full declared hardware range.** The final cover has 637 hardware/beam
leaves, 269,360 effective-state subboxes, and no unresolved region. Its
worst contraction is below .994878 and its smallest physical margin is
above .470793. Root and independent audits verify the complete partition,
constants and source provenance. Earlier partial checkpoints remain
explicitly INCOMPLETE and are superseded by the complete report below.

## 1. The new inverse uses the exact nonlinear response

The previous 0.716-degree bound controlled a Taylor defect from flat optics.
Here the bounds apply directly to the exact response slopes. For each axis
and selected hardware, transform the actual observed coordinate by

`W(y)=atan(y/d-B0/d)`,

where B0 is the known zero-source, zero-wedge offset up to the last prism
exit. Analytically cancel the final tangent amplification before bounding
the derivatives. Also divide wedge derivative column i by its exact known
glass factor `n_i^2-1` before interval evaluation. Neither cancellation
discards physical terms or estimates unobserved Taylor coefficients.

The derivative kernel and algebra audit are described in
[BROAD_WEDGE_INVERSE_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_INVERSE_2026_09_22.md) and
[EXACT_MONOTONE_WEDGE_KERNEL_AUDIT_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_WEDGE_KERNEL_AUDIT_2026_09_22.md).

For a proof cell, let the normalized derivative windows have midpoints ki.
At the actual fixed hardware set `ci=(ni^2-1)*ki`, `vi=ci*Ai`. The physical
ci are not frozen at hardware-cell midpoints. The scaled wedge rectangle
is `|vi|<=ci*7/80`. All starts in this rectangle are allowed.

## 2. A finite, deterministic inner algorithm

Use the fitted four-column native design `[1,u1,u2,u3]`. For X the ui are
the three candidate cosine rotors; for Y they are the sine rotors. The 200
times are `j/20`. The existing broad sampling proof applies to absolute
frequencies within [.2995,3.5005] Hz with pairwise absolute gaps at least .499 Hz,
for every phase. Its normalized Gram floor is gamma=.72. The second moment
of every individual rotor column is at most 211/400. Final native output
still requires the original speed and phase prior checks.

Given the observed X fitted constant bC and linears bL, at each v solve

`P0 W(v,z)=bC`, `z=p/d in[-5/d,5/d]`,

by a certified scalar monotone inverse, clipped to the source endpoints.
The atan transform is nonlinear in source, so affine source division is
not valid. Then update

`v_next=projection_V(v+bL-PL W(v,z))`.

The source and wedge outputs stay in their physical boxes. After the
wedge updates, obtain each source from its own axis's monotone scalar
readout. The Y readout uses the same recovered physical wedges and its
independent beam angle; it does not assume that X and Y beams coincide.

Let relative wedge-slope radii be ri and source slope lie in [c0-s,c0+s].
The source/wedge covariance theorem gives

`q^2 <= 2*(211/400)*sum(ri^2)/[.72-(s/c0)^2]`.

Positive fitted source margin and q<1 imply a unique projected inner fixed
point and convergence from every feasible wedge start. This is a
contraction procedure with a monotone scalar solve; it does not require
a generating-system neighborhood or a search over wedge guesses.
The theorem and exact symbolic controls are in
[EXACT_MONOTONE_WEDGE_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_WEDGE_2026_09_22.md).

## 3. Coverage and finite tolerances

The cover uses exact binary partitions of the six-dimensional box
`(n1,n2,n3,d,g,beam_sine>=0)`. Every accepted cell encloses the entire
three-dimensional effective-state cube and whole source interval, using
an exact product partition of the state cube. Joint reflection of beam,
effective wedges and source covers negative beams with the same slope
windows. Since each axis admits its own beam cell, both independent
native beams are covered. Physical prism order is preserved.

The independent audit in `experiments/broad_wedge_cover_audit.py` checks
the exact full partition, volume, every saved rational contraction
formula, physical glass-dependent centers, source margins, sampling
proof, and source hashes. Kernel validity has a separate algebra audit;
the cover is not a cohort of sampled recovery examples.

The final physical certificate is
`experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_affine_cover4.json`.
It covers exactly 100 percent of the declared one-axis hardware/beam box.
Joint reflection and the independent-axis argument give both native
beam ranges. The exact accepted-state count is 269,360; it is not a count
of generated scan samples or inverse experiments. The worst certified
contraction is .9948779512944627 (rounded display), strictly below one.
The independent final audit and finite bounds are saved in
`constructive_turbo_2026_09_22/broad_wedge_cover_audit.json`, status PASS.

At a per-axis native RMS discrepancy of 1e-5, 8192 feasible wedge updates
with error at most 1e-12 each, and final normalized-source readout error
at most 1e-12, conservative uniform conditional bounds are:

- Wedge-angle vector error below .011790 degrees.
- Native source X error below .015707 length units.
- Native source Y error below .029137 length units, including an
  independent Y beam and conservative cross-cell bounds.

The finite iteration contribution in scaled wedge coordinates is below
1.953e-10; noise amplification dominates these uniform bounds. These
numbers are deliberately conservative and materially looser than the
previous small-wedge precision bounds. They are not an original-record
residual guarantee or a runtime measurement. The new result extends the
allowed angle range; it does not automatically preserve every old
tolerance.

Conditional finite bounds are implemented in
`risley_lattice/broad_wedge_tolerances.py`. For J feasible updates of error
at most mu, scaled wedge error is bounded by

`q^J*diameter + mu/(1-q) + K*eta_native/[d*(1-q)]`,

where `K^2=2/[.72-(s/c0)^2]`. The last term follows because the observed
coordinate transform is 1/d-Lipschitz. Native source readout multiplies
normalized source error by the actual d. Y/X wedge-center ratios retain
the same hardware and cancel the exact common glass factor. Independent
root, harmonic and practical-bound read-throughs passed; rational
nonoptical controls include clipping and finite nonlinear bisection.

A finite scalar bisection stops after J resolved comparisons or when an
interval value enclosure contains the target. An unresolved enclosure
of width e gives source error at most e/m, with m the positive fitted
source derivative margin. Source rounding must preserve feasibility.
Its error enters the wedge-update allowance through the fitted source
linears; the constant source slope cancels exactly from those linears.

## 4. What the result does and does not supply

The result is an inner recovery and localization theorem for every fixed
outer candidate in the declared class. Every noise-compatible inner
member of that same fiber is localized by the conditional bounds.
The projected feature candidate need not match arbitrary noisy fitted
features exactly or satisfy the original full-record residual cap.

The earlier full-record affine correction at 0.716 degrees cannot inherit
the larger-angle constants automatically. A five-degree full-record
remainder and numerical execution budget must be composed separately.
Likewise, the remaining outer hardware/rotor selection is not supplied
by this result. Full18 recovery is not declared complete.

No optical observation, physical inverse iteration, or optical fitting
trial is evaluated by these controls. Arithmetic allowances for actual
feasible inverse updates remain explicit execution gates. The paper's
main manuscript and recovery campaigns remain unchanged by this work.

The physical branch analysis separately proves transmission on the
entire 7/80 cube. At ten degrees the full unrestricted cube contains
total internal reflection, while physically admissible ten-degree
subfamilies remain possible. This is not a universal five-degree
physical or recovery ceiling; see
[EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md).
