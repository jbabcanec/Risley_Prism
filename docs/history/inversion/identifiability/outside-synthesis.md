> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_SYNTHESIS_2026_09_17.md)

# Outside attack on the full18 inverse: change the optical direction of computation

September 17, 2026 UTC / September 16 local. Read the handoff and current diary
before this note. This pass used three independent mathematical investigations,
primary literature, exact scalar/polynomial controls, synthetic decision tests
and a read-only saved-specification audit. It did not restart optical experiments.

**The strongest new algorithmic direction is bidirectional set inversion:
evaluate refraction backward, preserve position propagation forward, eliminate
the affine source coordinates exactly, and aim global bounds at the eighteen
requested coordinate accuracies.** There is a concrete mathematical reason for
this choice: the forward optical curvature can diverge on the allowed prior,
whereas the reverse optical root has a uniform positive margin and an explicit
convex enclosure. This does not yet supply a practical all-case inverse.

## 1. A real obstruction to the old global-bound route

The [global geometry note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md) constructs a
strictly admissible family in the original prior with a compensated weak first
prism and a later exit approaching total internal reflection. In the exact gain
coordinate u=(n-1)tan(a), the compensated mixed derivative with respect to u and
glass index still diverges. The construction preserves the first plate's flat
state exactly and proves that the divergent downstream term cannot cancel.

Therefore one finite forward mixed-derivative/Hessian bound over the entire
strict prior is unavailable. This rules out that particular proposed route to
a uniform global estimate. It does not refute regular-family bounds, invalidate
local certificates, or show that the inverse relation itself is computationally
intractable.

Removing exact zero wedges does not restore the bound. For any target M,
first choose a strictly transmitted member whose derivative at zero wedge
exceeds 2M. At that fixed member, continuity preserves a derivative exceeding
M in a sufficiently small neighborhood. Choose a nonzero first wedge inside
that neighborhood and below any prescribed positive wedge cap. The other
wedges in the construction are already nonzero.

## 2. The reverse optical relation has useful global geometry

For outgoing ray angle psi, face angle phi, and index n, put

    h = sin(psi+phi),   chi = cos(psi+phi),
    d = sqrt(n^2-h^2),  x = cos(phi)*h - sin(phi)*d.

Here x is incoming horizontal air momentum. The reverse root satisfies
d^2 >= 69/100 on the original index prior. Critical transmission chi=0 is an
explicit boundary guard; it is absent from reverse denominators. Incoming air
unit-circle/forward conditions and the strict physical guard chi>0 remain.

On the convex transmitted angular domain, in radians,

    |Delta x| <= |Delta psi| + (181/100)|Delta phi| + (13/24)|Delta n|.

Moreover d(n,h) is concave with a uniformly bounded rank-one Hessian. On any
rectangle in its domain, the exact convex hull of this single root graph has
a second-order-cone upper constraint and the lower hull of its four corner
values. This is a concrete convex-relaxation primitive. It is not the convex
hull of the entire optical model, which still contains products and shared
rotors. Outward-validated coefficients are needed for numerical certificates.

There is also an explicit uniform relaxation-error bound. On a root rectangle
of side widths w_n,w_h, the vertical gap between the graph and its lower convex
envelope is at most

    (42761/40960) * (w_n^2 + w_h^2).

Indeed Taylor's lower bound with Hessian norm L=42761/5120, averaged over any
corner weights with mean v, gives a gap at most L/2 times their squared-distance
variance. On a rectangle each coordinate variance is
(v_j-lo_j)(hi_j-v_j), at most one quarter of its squared side width. Choose
the corner weights giving the lower hull. This proves the displayed bound,
uniformly even when the physical exit root approaches zero. It controls this
one relaxation error; it is not a bound on full18 inverse error.

The [optical structure note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md) gives the
proof, bounds, exact conic construction and a quadratic bidirectional prism
block. Its position propagation divides by t*d, bounded positively by the
existing prior-derived forward margins, rather than by chi. The identity

    source-position gain * angular momentum derivative = 1

explains both the positive affine coefficient and the failure of backward
*position* division at critical transmission. This is why the proposed method
uses backward directions and forward positions together.

Outgoing angles are unmeasured. They remain latent variables constrained by
every shared physical parameter and every observation. Reverse tracing alone
does not identify the last prism or solve the position-only inverse.

## 3. Four affine unknowns reduce exactly to a planar fiber

For fixed fourteen nonlinear coordinates q, each axis/sample has the form

    F_ar = b_ar(q) + u_ar(q)*d_W + v_ar(q)*gap + h_ar(q)*p_a,
    h_ar(q) > 0,    a in {x,y}.

Intersect the observation intervals for each source offset p_a with its full
original prior. Comparing lower and upper endpoints eliminates p_x and p_y
into linear inequalities in the **shared** pair (d_W,gap). The resulting polygon
and the two reconstruction intervals represent exactly the whole four-variable
affine fiber. Empty, point and segment polygons are included. No rank or
frequency-separation assumption is required.

The [explicit formula](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md) also gives the
exact deterministic infinity-norm residual after optimizing the two sources.
Minimizing it over the geometry rectangle is a two-dimensional convex minimax
problem. Division-free inequalities remain available when h becomes small;
the closed outer case h=0 must retain its original observation row.

For global exclusion, a polygon certificate at one q is insufficient. Its
weighted inequality must be verified throughout a nonlinear region. The note
states that box-wide test explicitly. The fourteen nonlinear coordinates are
still unknown, and every affine coordinate is reconstructed and bounded.

## 4. The final accuracy decision needs extrema, not a universal center search

For nonempty compatible S, let L_j and U_j be its native coordinate infima and
suprema. An accurate compatible estimate lies in

    S intersect product_j [U_j-tau_j, L_j+tau_j].

For the actual strict accuracy convention, exclude the lower endpoint exactly
when U_j is attained, and exclude the upper endpoint exactly when L_j is
attained. This detail matters on the nonclosed physical domain. The
[center geometry proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_CENTER_GEOMETRY_2026_09_17.md) includes a
counterexample showing that an otherwise plausible finite counterexample loop
need not terminate at an open-boundary obstruction.

This permits eighteen exact one-coordinate projections followed by one
existential physical feasibility problem, instead of one simultaneous
exists-center/forall-competing-system query. Projection remains a hard global
computation; the claim is not that thirty-six SAT calls solve it. The existing
exact native-angle comparison machinery can supply the endpoint predicates.

## 5. An explicit all-time finite-noise obstruction

The [weak-phase theorem](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OBSERVABILITY_2026_09_17.md) proves the
following infinite-family statement, with all physical parameters unknown:

* All three wedge magnitudes are at most 2 degrees and both beam angles at
  most 5 degrees; all other original coordinate priors remain available.
* If one wedge is at most 0.008 degrees, change its phase inward by 0.003
  degrees. The altered system remains strictly admissible at every time.
* The two exact mathematical output traces differ componentwise by less than
  20449/2067187500, approximately 9.89219e-6, at **every real time**.
* At the ideal observation y=F(theta) with eta=1e-5, any estimator has worst-case
  native phase error at least 0.0015 degrees over the compatible systems.

Longer duration or denser sampling cannot resolve this particular deterministic
ambiguity. The 0.005-degree variant leaves more explicit discrepancy slack.
These are sufficient bounds, not optimal thresholds. Noise allowance must also
cover any separately proved discrepancy between the ideal trace and the actual
record; no such discrepancy is invented here.

A complete read-only pass through the 18,402 saved classifications found six
of the 15,759 admissible specifications in the 2-degree/5-degree regular
subfamily, and **zero** satisfying its 0.008-degree weak-wedge condition.
Thus this narrow theorem adds no archive classification. The audit is saved
separately and did not evaluate or regenerate a single optical observation.

### Extension beyond the narrow family, with a complete read-only applicability audit

The subsequent [nonuniform envelope theorem](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md)
accepts a different wedge envelope at each physical position and a beam-angle
envelope. A monotonicity argument gives sharp corner bounds for the outgoing
direction; exact rational root brackets and finite-difference recurrences then
give the constants M_j. Neither all wedges below 2 degrees nor output directions
below one half are required. The executable
[scalar bound calculator](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/outside_phase_envelopes.py) retains
all rational margin witnesses and returns an inconclusive status if its
sufficient envelope inequalities fail. It does not simulate a selected scan.

The formulas and 100 exact synthetic controls were frozen before inspecting
archive applicability. One read-only sweep applied the bound to all 15,759
admissible saved specifications, using their exact stored binary64 angle values
as envelope caps. It found:

* **11,605 specifications:** a positive physical margin is proved at every
  time for the entire corresponding angle-envelope family, including all
  allowed speeds and phases. This is stronger than sampled-phase admissibility.
* **444 specifications:** a phase change of 0.003 degrees fits the ideal
  mathematical trace within eta=1e-5 for every time, giving native worst-case
  error at least 0.0015 degrees. Of these, 443 overlap earlier saved finite-noise
  obstruction flags. These are not 444 newly resolved archive observations.
* **4,154 specifications:** the envelope proof is inconclusive. This is not
  physical exclusion or a positive identifiability statement.

The sweep used scalar inequality calculations, with no scan generation, optical
fitting or inverse decision. Source/proof hashes, every covered specification,
rational constants and output bounds are preserved in
[phase_envelope_archive_audit.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/outside_2026_09_17/phase_envelope_archive_audit.json).
No new comparison bound to original archived or regenerated floating-point
observations was proved, so the existing actual-observation classification
counts are unchanged. The theorem concerns ideal F(theta) under the declared
mathematical model. It does not explain zero-noise optimization failures.

An [independent read-only review](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/outside_2026_09_17/phase_envelope_readonly_review.json)
checked all 444 retained rows against their original source lines, exact
binary64 angle caps, full18 native prior, inward phase alternatives, exact
rational output bounds and both rational/binary64 tolerance conventions.
It found no discrepancy. It did not rerun the envelope recurrence or separately
reproduce all 11,605 aggregate envelope results; those remain supported by the
frozen calculation, its reproducible source and the analytical proof.

## 6. Candidate algorithm and its unresolved obligation

The proposed complete search has the following structure:

1. Keep the exact observation/prior/native-error contract. Represent shared
   rotors and all physical orders without a nonzero-speed or spectral-gap cut.
2. Use the bidirectional prism relation and its reverse-root convex envelopes
   to constrain ray states and physical parameters jointly. Critical boundary
   outer sets can aid exclusion; physical witnesses still require strict guards.
3. Preserve each full affine fiber with the geometry polygon and both source
   intervals. Generate verified dual exclusions over nonlinear regions.
4. Concentrate global bounds on coordinate extrema that prevent all18 accuracy.
   Existing local solvers may propose witnesses, while only certified global
   bounds exclude alternatives. Check physical existence separately.
5. Use the exact projection/endpoint machinery as the boundary fallback. If
   its computation is unfinished, return unresolved with the surviving set.

This is a mathematical architecture assembled from proved structural pieces.
Its implementation and practical global confinement remain open. In particular,
no argument here bounds the number of nonlinear regions that must be processed,
proves a small inverse algebraic degree, or resolves the 15,255 admissible
specifications without saved recovery. Existing recovery counts are unchanged.

## 7. What the outside literature did and did not supply

Structural identifiability, algebraic solving, interval set inversion, optimal
recovery, conic relaxation and layer stripping were examined as distinct tools.
There was no verified off-the-shelf theorem covering this exact all18 finite
position-only observation contract including all degenerate strata.

[Hong, Ovchinnikov, Pogudin and Yap](https://cs.nyu.edu/~exact/doc/ident-CPAM19.pdf)
give global-identifiability algorithms for differential models, with generic
parameter qualifications. Their fiber viewpoint is useful; their generic
conclusion does not certify every collision or the given finite sampled data.
[Demin, Ovchinnikov and Rouillier](https://arxiv.org/abs/2504.17268) compare
certified rational-univariate-representation solving with homotopy and find
examples favoring each. This supports keeping both as potential algebraic
backends; neither comparison establishes a feasible Risley path count.

[Bates, Hauenstein and Meshkat](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0226299)
show how numerical algebraic geometry studies identifiability degree and
identifiable functions. Completeness for our real, strict, noisy physical set
needs additional work. The Prony, Hamiltonian-optics, Fourier--Motzkin, Helly
and layer-stripping sources are linked at the derivations where their relevance
and limitations can be checked. Established methods are not claimed as new.

The research claim changed in this pass: we have a regular reverse optical
enclosure with an exact root-graph convex hull, a sharper exact affine fiber,
a counterexample to a uniform forward-derivative route, and an explicit
infinite-family noise obstruction. We still do not have the requested powerful
practical algorithm that handles every admissible scan.
