> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_ATTACK_SYNTHESIS_2026_09_17.md)

# Regular-region attack: exact elimination, a monotone optical inverse, and a cubic noise limit

September 17, 2026. Continues the user's mathematical attack with three
independent agents and the coordinating agent. T10 remains deferred until
T1-T9 are complete. No optical evaluation, inverse decision, archive-input
read, recovery campaign or manuscript-finalization work occurred.

The pass establishes a unique guarded quartic for the last optical slope,
complete cofactor elimination of the four affine unknowns, a direct physical
coordinate exclusion, and an all-time glass/wedge compensation obstruction
at non-tiny wedges. These are substantive
results. A useful complete decision over the fourteen nonlinear unknowns is
still open; no additional archived case has been recovered or classified.

## 1. One optical coordinate really can be inverted globally

[REGULAR_OPTICAL_BOUNDS](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md) proves that for
fixed incoming momentum, incoming position, index and workpiece distance G,
the last-axis observed position Y is strictly increasing in its projected
face slope m throughout the bounded-output band |Y|<=G. Quantitatively,

    dY/dm >= 144 G/2125 >= 288/85.

An observation in that band has at most one admissible slope. The inverse is
an explicitly derived polynomial of degree at most four, with sign and branch
guards that make it exactly equivalent to the optical position equation.
Squaring without those guards is not the inverse. A noisy output interval
has a compatible scalar-slope set of diameter at most 85/288 times its width,
before additional shared-rotor restrictions.

Separately, |Y|<=50 forces the final ray's vertical component above sqrt(21)/11,
approximately 0.4166, across the original prior. The previous prior-wide bound
was only 1/440. This is an observation-dependent bound on the exact sampled ray.

The upstream arguments are still unknown. The two axes and all timestamps
must share physical rotor parameters. Consequently this conditional inverse
does not reduce the full problem to twelve free coordinates by subtracting
two more unknowns after affine elimination. Composing eliminations changes
their dependencies and can destroy their affine structure.

## 2. All four affine unknowns have a complete finite feasibility test

[REGULAR_COUPLED_EXCLUSION](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md) retains
ell=(d_W,gap,bm_px,bm_py) and the fourteen nonlinear coordinates q. At a fixed
q, the whole scan is exactly beta(q)+A(q)ell. Append four identity rows carrying
the complete original priors for ell. The resulting matrix always has rank four.

For each five-row subset, form its signed four-by-four cofactor vector v.
Write b for its observation-minus-offset centers and e for its error radii,
including the prior rows. The complete affine fiber is nonempty exactly when

    |v(q) dot b(q)| <= sum_i e_i |v_i(q)|

for every such subset. Smaller dependencies and optical rank loss are included
by identity augmentation. No determinant is assumed nonzero throughout a region.
Native Cramer inequalities propagate the complete noise allowance when a
nonzero determinant chart is used.

The support-minimal dependency principle is classical; the note applies
Rockafellar's elementary-vector theorem to the optical fibers and priors.
The useful distinction is to form these signed expressions before enclosing
a nonlinear parameter region. Parameter-dependent cofactor weights can retain
cancellations that a fixed output-space separator loses.

An exact synthetic family proves that distinction sharply: its best residual
is 1/6, and a moving cofactor excludes its whole nonlinear interval at noise
1/8, without subdivision. The observation is nevertheless the midpoint of two
attainable outputs, defeating every fixed separating output hyperplane. This
is a synthetic algebraic separation result, not a demonstrated optical scan
localization. Enumerating every cofactor is not proposed as an efficient algorithm.

## 3. A measured position excludes an ordinary physical parameter region

[REGULAR_SIGNED_CONE](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_SIGNED_CONE_2026_09_17.md) gives a separate
inequality directly in the original beam, glass, wedge, phase and speed
coordinates. At an axis/time where the incoming horizontal component x0
and all three projected normals s_i have the same sign sigma, set

    V = sigma [x0 + sum_i (n_i-1) s_i],  M = sigma*y + eta.

Every compatible system in that sign region has 0<=V<1 and, for M>=-5,

    [2500+(M+5)^2] V^2 <= (M+5)^2.

If M<-5, the entire sign region is excluded. All geometry and source-position
priors are retained. The proof uses nonnegative direction increments and
source gains at most one; thus the possible negative source contribution
cannot exceed five. Mixed-sign complements remain in the search.

A concrete exclusion has ordinary, uniformly regular optics. Suppose t=0 is
retained. Keep all original speeds, phases, indices, distances and source
positions free; let each wedge tangent lie in [0.12,0.125], the incoming
x component in [0,0.01], and the incoming y component in [-0.01,0.01].
The entire region is physical at every time, with transmitted roots above
0.7 and vertical directions above 0.5. Nevertheless its first x observation
must exceed 0.025. A measured y_x(0)+eta<=0.025 excludes that whole region
without fitting or subdivision. This conditional theorem is an optical
region exclusion, not a claim that an actual observation was examined.

## 4. Glass and wedge compensation defeats the accuracy target at finite noise

[REGULAR_CUBIC_NOISE](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_CUBIC_NOISE_2026_09_17.md) constructs a second
allowed system for every member of this explicit family: centered vertical
source, first wedge magnitude <=0.9 degrees, downstream wedges <=2 degrees,
and arbitrary original speeds, phases, indices and geometry.

Change the first glass index by exactly 0.003 in a prior-preserving direction.
Adjust only the first wedge to keep (n-1) sin(alpha) constant. In the exact
first-prism formula, with s the projected normal sine and c,chi the two roots,

    du/dn = -s^3 (n+1)/(c+chi) * (1+n s^2/(c chi)).

The linear response cancels exactly. Integrating this cubic derivative and
propagating the unchanged downstream optics gives the all-time output bound

    sup_t ||F(theta,t)-F(theta',t)||_infinity
      <= 47948497487161/5762400000000000000
      < 0.000008322.

At the ideal observation F(theta), both systems are compatible with allowance
0.00001. Every estimator therefore has worst-case native error at least
0.0015, exceeding the requested strict 0.001 threshold. This holds at arbitrary
timestamps and for arbitrarily long records. Distinct, well-separated speeds
are allowed. All starting wedges can be at least half a degree; the altered
first wedge remains above 0.49 degrees. The source choice defines the witness
family and is not supplied as calibrated knowledge to an estimator.

This is not exact noiseless ambiguity, and it does not classify arbitrary
observations or establish archive coverage. Floating optical outputs need
their own certified discrepancy budget. Deterministic worst-case error cannot
be averaged away without a different noise model.

## 5. The complete-decision requirement is now more precise

[REGULAR_DECISION_THEORY](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_DECISION_THEORY_2026_09_17.md) credits the
existing exact algebraic decidability theorem, which already includes strict
tolerance equality. Mathematical decidability is not a newly missing theorem.
Useful global computation and completed optical implementation remain missing.

On the compact moderate-observation compatible set, eighteen coordinate minima
and maxima determine the complete rectangle of arbitrary accurate centers.
At most 36 attained extremal systems witness it. Finding those extrema is
itself a global inverse problem. A compatible output additionally requires
the center rectangle to intersect the full compatible fiber.

A new exact scalar counterexample rules out an unjustified shortcut: repeatedly
finding a center for finitely many witnesses and asking for any valid
counterexample need not terminate at strict tolerance equality. This occurs
even for the identity map on a compact interval. The correct algorithm needs
an extremum/equality mechanism or another proved termination rule. Compactness
and a locally regular forward map alone are insufficient.

A credited consequence of the earlier weak-phase estimate also shows that the
moderate, strictly physical, distinct-speed class has no uniform positive
parameter-separation modulus. The explicit family has all-time output magnitude
below five. Per-instance residual gaps cannot silently become population bounds.

## 6. What remains between these results and completion

The combined decision target is concrete: preserve the complete affine fiber,
use the observation-driven optical inequalities and guarded reverse relation
to exclude nonlinear regions, and globally bound all eighteen native coordinates.
An exact equality mechanism is still needed when the strict accuracy boundary
is reached. A small local fit or a conditional terminal solution cannot stand
in for that accounting.

T2 and the T5-T7 mathematics advanced. T5 still lacks useful complete nonlinear
confinement; T6 lacks completed exceptional decisions; T7 lacks useful all-case
computation. T4's observation bridge and T8-T9's integration/validation remain.
T10 stays deferred. The roadmap is [FINISH_LINE](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINISH_LINE.md).

The immediate substantive missing result is a complete optical region-exclusion
or localization mechanism with useful cost, not another generic decidability
theorem. The exact affine criterion and terminal monotonicity identify relations
that such a mechanism can exploit, but do not supply its global complexity proof.

## Evidence and limitations

The terminal note has 45 exact polynomial/rational controls; the cofactor note
has 113, including independent exact synthetic feasibility checks; the cubic
note has 39; the decision audit has 115; the signed-cone note has 32. These
are 344 primary controls, with
independent mathematical reviews and source-binding reviews recorded separately.
They check algebra and theorem constants, not optical inverse performance.

The decision-control script's first syntax failure and its source are preserved.
A Windows path-key error in a read-only optical history check is recorded;
its correction changed no proof arithmetic. A later review-report writer's
count-key error is also preserved; it occurred before any report was written
and changed no control or proof. The final provenance audit initially rejected
a valid directory hyperlink by requiring a file; its corrected existence test
accepts both, with the original source and failure saved. These research and
metadata exceptions are recorded separately from ordinary editing/tool errors.
Its rejected informal 2^-k witness schedule is documented; the corrected 4^-k
schedule has a proof and exact controls. Earlier versions preceding wording
clarifications are also preserved. None of these notes is a full Lean proof.

Prior status files are preserved before updating the living diary, handoff,
roadmap and existing target display, so preceding reports retain their exact
historical sources. The new audit under
`experiments/results/regular_attack_2026_09_17/` binds this pass's final artifacts.
