# Three rotating prisms, one screen

**December 30, 2026.** Both faces of every prism may now be tilted, which makes 24 unknowns. Lengths are measured in prism thicknesses and time in exposures.

| Start here | |
|---|---|
| [Solver](solver24_2026_12_30/README.md) | Finds all 24 numbers from the spots. Runs in a second |
| [Written proof](audit_2026_12_29/general_wedge_proof.md) | 23 consecutive exposures determine almost every setup |
| [Without times](unknown_times_2026_12_30/README.md) | 23 spots at unknown times and in unknown order determine almost every setup, up to an affine change of time |
| [Guide to all proofs](../../docs/proofs.md) | What is proved, by what means, and how to check it |
| [Third-order theory](direct24_2026_12_30/cubic_theory.md) | The theory behind the solver |
| [Study index](DECEMBER.md) | Every December study in order |

The rest of this page describes the earlier model, in which the first face of every prism is square to the axis.

## Coupled vector Snell inverse · 18 unknowns

**December 25, 2026.** The [variable-geometry solver](geometry_2026_12_25/README.md) starts at the first entrance and fits unknown thicknesses, offsets, gap and screen distance. It returns a numerical fit or an unresolved result. A free first thickness and the incident offset can yield the same record. The original proof and receipt workflow retains its reference geometry.

**December 24, 2026.** The [timed theorems](finite_2026_12_24/README.md), [feasibility engine](realizability_2026_12_22/engine/README.md) and [drawing results](end_to_end_2026_12_23/README.md) address different observations. Use the [current review instructions](../../CLAUDE.md) to reproduce the checks.

The [October 3 report, revision 13](REPORT.md), imported October 6, gives the complete mathematical inverse in principle. Efficient computation over the full prior remains open. The historical ranges and benchmarks below belong to their dated studies. For the uniform theorem use [Table 2](alignment_2026_12_24/TableTwo.lean) with $B(s)=7s/40$ Hz at $s$ samples per second.

## Start here

Use the [December study index](DECEMBER.md) to choose between timed
identification, an existence test and reproduction of an unordered drawing.
It gives the evidence paths and the build order for the review packages.
The October report remains the baseline for the full compatible-set inverse.

**December 24, 2026 — [Exact timing and finite exceptions](finite_2026_12_24/README.md).**
[Theorem 1](alignment_2026_12_24/TheoremOne.lean) gives generic global
identification of all 18 parameters from 17 uniform exposures at every
positive sampling frequency under Table 2. [Theorem 2](finite_2026_12_24/VerifiedTiming.lean)
gives the exact minimum of ten freely timed exposures. Every schedule
with at most nine exposures fails on an open set of scanners. For any
nine distinct times, fixed positive rate cap and bounded interval, only
finitely many tenth times can fail. Lean verifies both results, including
the dimension estimates and finite generic fibers for arbitrary first-nine
times. The earlier [countable bound](alignment_2026_12_24/TheoremTwo.lean)
holds on the entire real line for all positive caps simultaneously.

The [nine-exposure study](rigidity_2026_12_24/README.md) also proves
finiteness of the alternatives in a single rate window and exclusion
of shorter stacks for nine uniform exposures.

**December 23, 2026 — End-to-end Lean replay with compiler-assisted numerical decisions.** [Report](end_to_end_2026_12_23/README.md) · [Results](end_to_end_2026_12_23/Results.lean) · [Build log](end_to_end_2026_12_23/Complete.log) · [Synthetic tests](end_to_end_2026_12_23/synthetic/README.md). The measured minimum is two throughout 4.5% to 5% of original radius on all twelve drawings. The new formalization includes exact integer enclosures and continuous drive coverage for all 141,897 points. The numerical run trusts twelve Lean native decisions. Independent Python interval replay certifies 4.3884%. A separate 204-point synthetic two-wedge example and four impossible examples pass kernel-only verification. The extended synthetic solver resolved feasibility on all 47 challenge cases, with seven minimum counts still in the range 2–3.

**December 23, 2026 — Physical exclusion in Lean and a faster replay.** [Current report](next_2026_12_23/README.md) · [Lean log](next_2026_12_23/Verified.log) · [Exact closed programs](next_2026_12_23/Decision.md) · [Field bounds](next_2026_12_23/fast1.csv) · [Turn growth](next_2026_12_23/exact/README.md). All 12 programmed minima remain two at 5%. Four original points per mask suffice to exclude every one-active train. Lean checks the exclusion from raw slot equations and rational point coordinates. Python checks archive membership and the two-wedge drive enclosures on all 141,897 points. The worst certified continuous upper bound is 4.7917%. Median planning and verification took 4.76 seconds, down from 20.08. The new algorithm for unlimited closed turns uses prescribed mean directions. Arbitrary-rate partial windows and complete end-to-end verification remain open.

**December 23, 2026 — Minimum two on all twelve original masks.** [Result](count_frontier_2026_12_23/README.md) · [Bounds](count_frontier_2026_12_23/Minimum.csv) · [Singular-value test](count_frontier_2026_12_23/rank/README.md) · [Lean bridge](count_frontier_2026_12_23/lean/README.md) · [Exact contact](count_frontier_2026_12_23/boundary/README.md). The new co-rotation planner closes D4 and T4 at 5% without changing the masks. For all 12 panels one active wedge is excluded and a single optical pair with a different signed differential control per image succeeds. Both motors turn forward with equal means and at most 20% speed variation. The worst certified two-way bound is 4.9360%. The original upstream motor rates and hardware are not identified. General exact contact, uniform practical efficiency and the optical premises of an end-to-end Lean proof remain open.

**December 23, 2026 — Minimum wedge count and programmable replication.** [Count proof](robust_replication_2026_12_23/Count.md) · [Universal construction](robust_replication_2026_12_23/Guarantee.md) · [Original masks](robust_replication_2026_12_23/Summary.csv) · [Replay](robust_replication_2026_12_23/README.md). At 5% under signed speeds varying up to 20%, ten original masks have certified minimum two. D4 and T4 are bounded between two and three. A single programmable three-wedge design covers any compact connected target inside an 8 mm disk at arbitrary positive tolerance in ideal control. Its finite programs pass all twelve original masks at 5% and nine at three pixels. The remaining three fail a necessary connectedness test for every continuous single spot. This construction changes the allowed controls. The source apparatus remains nonunique.

**December 23, 2026 — Reconstruction with smooth speed variation.** [Study](direct_inverse_2026_12_22/field_replay/Reconstruction.md) · [Per-panel results](direct_inverse_2026_12_22/field_replay/reconstruction.csv) · [D3 comparison](direct_inverse_2026_12_22/field_replay/D3_fit.png). The two-active model now passes the full-cycle 5% criterion on ten original masks and all twelve after the existing D4 and T4 extraction corrections. D3 passes on the original pixels with mean signed ratio +8. The timing is one feasible reconstruction, and does not identify the actual motor history.

**December 23, 2026 — Twelve-panel speed recovery.** [Methods and remaining discrepancy](direct_inverse_2026_12_22/field_replay/Recovery.md) · [Comparison](direct_inverse_2026_12_22/field_replay/comparison.csv). Both revised methods recovered all twelve published signed ratios on the original pixels. Full-cycle geometry passes 5% on 9/12 original images and 11/12 after two documented extraction corrections. D3 remains unresolved. This comparison is retrospective.

**December 23, 2026 — Physical Snell verification and hardware checks.** [Current scope](direct_inverse_2026_12_22/PhysicalStatus.md) · [Lean replay](direct_inverse_2026_12_22/physical_verification.txt) · [Remaining test](direct_inverse_2026_12_22/CommonRotation.lean) · [Field scores](direct_inverse_2026_12_22/field_replay/scores.csv). Lean proves both directions of the phase criterion with at most two active slots, nonzero active derivatives throughout the prior and the transverse three-active case. Common-rotation planes still need a formal rank proof. Nine of twelve experimental masks passed the 5% allowance. A separate three-prism pointer exceeds the model's field of regard.

**December 23, 2026 — Physical sharpness and active phase rank.** [Proof guide](direct_inverse_2026_12_22/SnellSharp.md) · [Fixed-phase optimum](direct_inverse_2026_12_22/PhysicalLength.md) · [Priority comparison](direct_inverse_2026_12_22/Priority.md) · [Replay](direct_inverse_2026_12_22/snell_verification.txt). In the December Snell model every relatively open patch of two independent active angle directions has image with interior. The written proof rules out the exceptional translated planes in the older rank reduction. Under nonzero winding, removing inactive coordinates leaves zero transverse variation. Counting all three coordinates gives sharp leading coefficients of \(\sqrt3/2\) for intrinsic sensitivity and \(\sqrt{3/8}\) for global sensitivity in the winding-dominated regime. Ten new Lean declarations check the explicit scanner and scaled cylinder construction. The full classification remains a written argument.

**December 23, 2026 — Segmentwise compression verified in Lean.** [Results and review](direct_inverse_2026_12_22/Review.md) · [Theorem](direct_inverse_2026_12_22/LineAnalytic.md) · [Source](direct_inverse_2026_12_22/LineAnalytic.lean) · [Replay](direct_inverse_2026_12_22/compression_verification.txt). Every continuous thin planar image of a nonempty compact convex set is covered by one straight chord if the map is analytic on each open segment. The source may have empty interior. Analytic extensions on the individual closed segments give a stronger scalar factorization even without compactness.

**December 23, 2026 — Optimal transverse constants verified in Lean.** [Sharp constants](direct_inverse_2026_12_22/SharpRate.md) · [Three minima](direct_inverse_2026_12_22/SharpConstants.lean) · [Ambient examples](direct_inverse_2026_12_22/AmbientSharp.lean) · [Length theorem](direct_inverse_2026_12_22/sharp_compression.md). Near the winding bound with nonzero winding and D<W, the best uniform leading coefficient is √3/2 under the stated geometric hypotheses. The analytical examples establish sharpness for this class. The coupled Snell reduction and characterization of ambient attainment remain written proofs. The phase set is unknown in blind inversion.

**December 22, 2026 · Clock-free inverse theorem.** [What is identifiable](direct_inverse_2026_12_22/inverse_theorem.md) · [Proof for arbitrary winding](direct_inverse_2026_12_22/compression.md) · [Global polynomial test](direct_inverse_2026_12_22/hierarchy.md). For compact ideal drawings with empty interior, phase limits can be compressed to single finite scans at the same static settings, retaining all clearance bounds. This separates exact minimum count from robust minimum count and characterizes limiting hardware ambiguity. A Fourier construction gives a finite polynomial exclusion for every positive gap on noisy data, without a turn cutoff. Practical cost and a terminating test at unrestricted noisy equality remain open.

**December 22, 2026 · Image to hardware and proof of three.** [Results](direct_inverse_2026_12_22/README.md) · [Desktop solver](direct_inverse_2026_12_22/Drawing.pyw) · [Why three are necessary](direct_inverse_2026_12_22/Three_Wedges.png) · 48 noisy pictures (`Camera.html`, not on GitHub). The clock-free search verified 36/36 fine and 33/36 quantized partial scans, plus 44/48 standard simulated camera frames. A geometric excursion bound excludes two wedges independently of winding and detector translation on four large-span calibrated drawings. The extended solver found blind three-active witnesses on two of those drawings and two of their high-resolution rasters. A separate wide low-resolution stress set gave only 1/6 fits. A new generic open-scan theorem gives a finite list of effective parameters and stability under visible-end and jet hypotheses. The numerical solver can still miss realizations, and the inverse need not identify the original apparatus.

**December 22, 2026 · Recovery from geometry alone.** [Results and replay](geometric_inverse_2026_12_22/README.md) · Interactive Thorlabs comparison (`Thorlabs.html`, not on GitHub) · [Shared scanner](geometric_inverse_2026_12_22/Shared_Scanner.png). A single two-wedge design fits 1,721 unordered printed positions across four scans with pooled spot RMS 24.252–24.552 µm. At a retrospective 201 µm two-way allowance, the minimum is two on each. When training on three panels and freezing the optics and registration, exactly one of 184 signed full-cycle rate pairs passes on the fourth in every fold. The original three-pixel ink test still fails. New local geometric inverse and implicit drawing results accompany 18/18 verified simulated full cycles, 27/36 open clouds and 16/24 simulated camera frames. Practical global recovery remains incomplete.

**December 22, 2026 · Free observation windows and minimum wedge count.** [Methods, evidence and replay](window_inverse_2026_12_22/README.md) · [Exponential turn lower bound](window_inverse_2026_12_22/turn_lower_bound.md) · Camera trials (`Camera_Audit.png`, not on GitHub) · [Field study](realistic_shape_2026_12_22/README.md). The inverse now allows partial scans, real signed advances, tilted and displaced beams and an unknown translation. A draft proof rules out polynomial turn cutoffs for exact two-active feasibility while leaving symbolic complexity open. Verified reproductions include 16/24 new simulated camera frames with 13 minimum counts proved. At three pixels, 3/12 archived masks were impossible for any continuous path and the other nine remain unresolved.

**December 22, 2026 · Blind recovery from drawings.** [Interactive gallery](blind_shape_2026_12_22/Pattern_Recovery.html) · [Run the picture solver and verify counts](blind_shape_2026_12_22/README.md). A new solver takes unordered pixels, reconstructs a continuous coupled Snell scan and proves the minimum active wedge count when smaller designs can be excluded. The minimum matched all 42 regular synthetic drawings, under centered normal launch and full cycles. Separate controls show why the original count can be unknowable.

**December 22, 2026 · Untimed continuous scans.** [One fixed scanner for all four paths](geometric_2026_12_22/Untimed_Curves.pdf) · [Proofs and replay](geometric_2026_12_22/README.md). Two identical wedges with fixed reference angles trace each measured polyline within 95 µm per coordinate. An exact geometric test rules out 10 µm on all four for periodic scans spanning at least one period. Shorter and nonperiodic scans remain open at 10 µm in the full model. These results use ordered, linearly joined positions without assumed exposure times.

**December 22, 2026 · Timed 14 + 4 solver.** [Run and check the assigned-clock solver](realizability_2026_12_22/regular/README.md) · [Six-page implementation note](realizability_2026_12_22/regular/Regular_Clocks.pdf). The December solver now eliminates four geometry variables in its fast search and can certify exact contact by a root box. It returned 24 verified decisions across 30 selected tests under a one-second budget. Six measured tests remained unresolved after five seconds. The uncapped algebraic route has no practical time bound.

**December 22, 2026 · Clock complexity.** [The mathematical argument](realizability_2026_12_22/complexity/Clock_Complexity.pdf) separates sparse assigned times from modest regular clocks. [The checks and solver example](realizability_2026_12_22/complexity/README.md) cover the graph reduction, a full-rank witness, and the number of readings needed over a bounded span with a specified error allowance.

**December 22, 2026 · Working feasibility solver.** [Run solve_scan.py and verify its evidence](realizability_2026_12_22/engine/README.md) for known times, a missing equal step, or free times. A [three-wedge construction](realizability_2026_12_22/engine/wide_proof.md) extends the positive-error guarantee to a centered 162 mm radius disk under the December ranges with sufficient time. [Controlled timings](realizability_2026_12_22/engine/benchmark_results.json) include both successful decisions and a budget stop. No universal runtime or measured-record recovery guarantee follows.

**December 22, 2026 · Solvability with a deadline.** [The research note, proofs and executable checks](realizability_2026_12_22/README.md) treat arbitrary unknown exposure times within a finite horizon, exact contact, an algebraic algorithm with an error allowance, and a direct construction over a 78 mm radius disk. The general exact decision uses Miller and complex Schanuel. The new proofs await independent review. Practical global computation and the general unlimited-waiting contact decision remain open.

**December 14, 2026 · Missing timestamps and solvability.** [What one screen can decide](clock_invariance_2026_12_13/README.md) separates finding any fit, identifying a scanner and recovering time. The new arguments cover shuffled even-clock records, generic exact unknown times and a time-free feasibility test for positive error with slack and unlimited waiting. Absolute speeds need a time scale. Exact tolerance contact with freely chosen unbounded times remains separate.

**December 13, 2026 · Passive identification.** The [new proof](passive_uniqueness_2026_12_13/README.md) rules out a second physical scanner anywhere in the prior for generic exact data from the first seventeen positions on the original clock. It gives rational functions in principle for the ordered faces, squared indices, distances and entrance ray. With freedom to choose fixed times, ten exposures are necessary and sufficient for generic uniqueness. [Every nine-time schedule has an open ambiguity](passive_uniqueness_2026_12_13/fold.md), and [all but finitely many tenth times in a bounded interval](passive_uniqueness_2026_12_13/extra_exposure.md) give generic uniqueness. Ten consecutive rows remain open. See the [clock theorem](passive_uniqueness_2026_12_13/clocks.md) and [polynomial construction](passive_uniqueness_2026_12_13/construction.md). The full-prior small-error law is record dependent. The practical cost of evaluating the inverse and deciding broad noisy scans remains open.

**December 13, 2026 · Uniform bounds for the December ranges.** A [positive series for the exact Snell kick](positive_majorant_2026_12_13/README.md) gives a uniform angular Fourier tail below 0.459 µm for wedges through 18 degrees, indices from 1 to 1.55 and launch within 2 degrees per axis. A separate eight-by-eight matrix test can exclude whole speed cells with the other parameters free. The Fourier error measures the forward approximation only.

**November 30, night: first run on measured scans.** The certified solver was run on real measurements for the first time: four scans recorded with a beam profiler on a two-wedge bench of PS810 wedges, read out of a figure in a Thorlabs application note. For each scan it returned a complete setting that reproduces the measured spots and a proof of how close any setting of the class can get (first scan: every one of 128 spots within 77.9 µm, and no setting within 76.3 µm). The speed ratios it found match the bench. The clock of the scans was never recorded and cannot be obtained; the results are proved for every evenly ticking clock, whatever its step (December 1). The scans are two-wedge only. One command now takes a scan file and gives the answer: `guarantee_2026_11_30/solve_scan.py`. Also since December 1 the solver covers the lengths and the source offset of the full stock range (gap 2 to 15 mm, screen 50 to 200 mm, offset 5 mm); the launch direction stays within 0.35 degrees. [Measured scans: source, protocol, results, limits](guarantee_2026_11_30/real_scans/README.md)

**November 30 certified decision.** For two-wedge and three-wedge workpieces of the bench class the solver now ends with a proof either way: a fit that passes the exact replay, or a proof that no setting of the class fits. Stages built the same day: clearly different speeds, close speeds, very close speeds including a wedge at rest, and the two-wedge class. On 200 three-wedge scans with random speeds all 200 are answered (first version: 122), on 200 two-wedge scans 198, and 119 of the 120 scans of November 24. A spot moved by 30 µm is proved impossible in about 1.5 s when the speeds are at least a quarter turn apart over the record. For three wedges at clearly different speeds the proof of no fit now also covers the computer arithmetic (airtight mode, about 8 s): it assumes only that the processor rounds additions, subtractions, multiplications, divisions and square roots correctly. Still open: a reliable proof of no fit when two wedges turn within a quarter turn of each other, and a single bound valid for all workpieces. [Results, proofs and limits](guarantee_2026_11_30/README.md)

**November 22 tracking bounds.** On the full native disk at 10 µm per coordinate, the three-wedge guaranteed speed is now proved to lie between 0.11 and 1.073 mm/s (was 0.03071626 to 1.58112024). The floor comes from a new controller: a rim map that lets the beam wait just inside the rim, an outer section on which wedges 1 and 2 open against each other, and a rate-limited director near the axis. The ceiling comes from a target that circles faster than a shaft can turn and then breaks away at a chosen moment. The proved gain over every centered pair rises from 6.0183× to 21.55× on the native disk and on the 9.9 mm disk. The exact speed is still open. [Statements, proofs and replay](tracking_boundary_2026_11_22/README.md)

**November 20 whole-field tracking.** At matched aperture and motor limits, the calibrated three-wedge instrument can follow every admissible target on its full 13.761252593… mm radius disk at 0.03071626 mm/s with 10 µm per coordinate from acquisition onward. A winding obstruction caps every centered pair at 0.00510376 mm/s. The guaranteed gain is at least 6.0183× on the entire native disk and 8.0137× on the 9.9 mm interior disk, where the triple tracks exactly. At the native rim the optimal speed scales as ε to the power 3/4 for the triple and as ε for the best centered pair. The exact finite-tolerance wide-field optima remain open. These results concern continuously driven, calibrated optics. [Tracking theory, field definitions and replay](tracking_limits_2026_11_20/README.md)

**November 19 sparse clocks.** Fit the rotor phase advance between nominal exposures and its change across the actual timing offsets, then realize the fitted phases with physical motor speeds. The public solver now recovers the archived 18,900-second miss. A positive-margin stock cover bounds the number of speed cells independently of the nominal gap for fixed tick indices and residual offsets. The original-prior full18 fit also varies all three glasses. Independently feasible irregular schedules still defeat bounded discovery when the timing offsets grow. [Derivation, implementation, tests and recovered scanner](clock_recovery_2026_11_19/README.md)

**Full-turn stock hardware and exact tolerance contact.** Over both catalog-informed motor ranges, a positive screen margin guarantees a finite optical search with four geometry settings fitted jointly. Uniform Snell and aperture bounds cover every phase. A separate exact decision includes zero-margin witnesses. The explicit covering count can be enormous even at 10 µm of spare tolerance. Observation-only proposals, exact geometry equations and adaptive precision accelerate particular workpieces. [Manuscript, solver and reproducible boundary tests](yes_guarantee_2026_11_18/README.md)

**Fast YES on realistic bench settings.** A catalog-informed search fits slow matched Risley pairs and faster three-wedge stacks using their measured times. Four synthetic N-BK7 bench workpieces each yielded a verified scanner within 10 µm per coordinate. Warm discovery and certification took 74–260 ms in this study. [Hardware settings, timings and runnable example](realistic_yes_2026_11_18/README.md)

**Any Refinement** is the workpiece decision algorithm for any finite rational schedule. Fit one scanner to an active set of readings, verify it at every original timestamp, and retain a failed reading for the next solve. A whole-record witness proves YES, and a certified infeasible subset proves NO. The remaining research question is how quickly these alternatives can be found near the tolerance boundary. [Algorithm, proof and implementation](total_decision_2026_11_18/README.md)

**Global workpiece feasibility, November 18.** For every infeasible workpiece, a finite collection of one-reading quadratic inequalities and an optical cover can certify NO. Each inequality is validated once and can be reused across the full prior. After that, the cover uses only nineteen-variable linear programs and rational contradiction checks. An exact zero-variance criterion in the same nineteen variables characterizes when a shared scanner exists. The cost of discovering a small enough cover remains open. [Theorems, physical boundaries, implementation and replay](global_separation_2026_11_18/README.md)

**Practical existence, Phase 3.** Two previously missed slow scans now
have physical witnesses, as do four fresh slow scans with near-saturated
measurement bands. Signed optical projections and two-time motion bounds
can exclude records across the full hardware prior. A separate local
projection quantifies the one-coordinate perturbation that remains globally
undecided at its original tolerance. [Methods, limits and exact replay](phase3_2026_11_18/README.md)

**Current workpiece task, November 18.** The [two-sided global decision and range theorem](total_decision_2026_11_18/README.md)
cover any finite rational schedule, including irregular and repeated timestamps.
Give the solver a workpiece and a hard coordinate tolerance. Its two
possible completed answers are one physical scanner fitting every band,
or a replayable full-prior proof of impossibility. The terminating general
search can be prohibitively slow. The [original-clock scanner files and
replay commands](feasibility_2026_11_18/README.md) include the six-decimal
record with a certified maximum error below 4.849376e-7 at its requested 5e-7.

**Practical decision benchmarks, Phase 2.** The solver profiles the four
affine geometry coordinates while fitting the optics, and can exclude
time series by bounding the supports of the three rotating Snell kicks.
The resulting NO proofs cover the entire prior. Tests include blind
fits at near-saturated measurement walls, a 200-row negative certificate
on the ordinary clock, and a tightly bracketed global optimum on a
paired clock. A subtle one-spot edit still defeats the fast stages.
[Results and replay](practical_2026_11_18/README.md)

**November 18 continuation.** [Global certificates from one timed workpiece](global_2026_11_18/README.md)
gives a record-driven ambiguity decision, a speed and beam-sign exclusion,
an observable three-prism transmission margin, and a convex optical-path
inverse for the launch direction. A two-reading rational certificate
excludes a continuous class of optics across the entire original beam and
geometry priors. The blind ambiguity example verifies two distant physical
explanations for all 400 noisy coordinates. A positive full-prior .001
recovery certificate remains open.

**October 14 research direction:** accelerate the already constructed
complete analytic inverse over the original broad physical priors, retaining
its exact observation-error contract and every compatible branch.
The user has explicitly rejected further recovery demonstrations supplied
with a small parameter box around the answer. The October 12--13 local
certificates remain conditional results; they do not fulfill this task.
Start with the scanner equations in [the full report](REPORT.md) and the
[exact geometry reduction](theory/reduced_algebraic_inverse_addendum.md).
See the latest `DIARY.md` entry before continuing research.

- [Executable exact backend and full-range timing comparison](continuation_2026_10_14/elimination_backend/README.md):
  connects the shared rotor powers to exact NLSAT and gap quantifier
  elimination, preserving all 200 observations, the original broad priors,
  error allowance, and compatible branches. An exact substitution pass
  removes 6,600 helper variables. The tested queries remain UNKNOWN at their
  time or memory limits; no completed runtime speedup or global exclusion
  has been demonstrated. This executable optical graph still has sample
  auxiliaries; it is not the theoretical fixed-21-variable eliminated form.
- [Shared rotor-power analytic reformulation](continuation_2026_10_13/analytic_rotor_lift/README.md):
  preserves the complete wide-range inverse while lowering the existing
  200-sample polynomial-degree bound from 1,076,096 to 108,416. Three shared
  auxiliary coordinates and eight circle charts replace repeated high
  rotor powers. Exact symbolic and rational checks pass. This is a smaller
  algebraic encoding; better total elimination time remains unproved.
- [October 13 concrete round trip](continuation_2026_10_13/roundtrip_demo/README.md):
  a historical local-refinement demonstration supplied with the correct
  small parameter box. Its center already meets the requested .001 accuracy.
  The finer fit and local certificate are valid, but this is not discovery
  of the scanner from its observations and is not the accepted deliverable.
- [October 13 measurement-error study](continuation_2026_10_13/noise_tolerance/README.md):
  a redesigned projection and correction clipped to the unchanged native
  plus/minus .001 box certify hard position error `9.8e-7` (98 times the
  earlier benchmark). Two validated physical alternatives already preclude
  .001 recovery at error `2.154e-6`. Physical length units remain unspecified;
  practical precision and complete global exclusion are not established.
- [October 13 global-exclusion work](continuation_2026_10_13/global_exclusion/README.md):
  exact exclusion of distant geometry conditional on the certified optics,
  global final-prism bounds, and a verified exterior neighbourhood exclusion.
  Complete exclusion of exterior optical branches remains unresolved.
- [October 12 computational continuation](continuation_2026_10_12/README.md):
  projected exact-residual correction, one-block global range queries, and a
  small lifted sagittal system. The projected corrector now has a passing
  local certificate on the unchanged native plus/minus .001 box at the
  original working eta=1e-8. Practical complete global recovery remains open.
- [Full report](REPORT.md): construction, physical assumptions, error bounds,
  computational complexity, later reductions, and implementation status.
- [Complete inverse theorem](theory/global_inverse_completeness.md): the
  finite exact algorithm, proof of completeness, and input conventions.
- [Reduced algebraic inverse](theory/reduced_algebraic_inverse_addendum.md):
  five-root compiler and exact elimination of affine geometry variables.
- [Adaptive inverse construction](theory/certified_adaptive_inverse_algorithm.md):
  validated exclusions, remaining regions, and the exact completion obligation.
- [Partial certificate engine](certificate_engine/README.md): executable
  coupled-vector enclosures, shared-geometry constraints, and saved certificates.
- [Original-record provenance](RECORD_PROVENANCE.md): the distinction between
  historical independent-axis observations and full-vector synthetic evidence.

## How the mathematical algorithm works

1. Take timed laser positions and a hard bound on their measurement error.
2. Rewrite sampled rotor motion, vector refraction, and actual surface
   intersections as exact polynomial equations and inequalities. Preserve
   transmission signs and forward traversal.
3. Require the same eighteen parameters to satisfy every sample. Eliminate
   sample-specific internal rays before combining the observations.
4. Use complete real-algebraic elimination and cell decomposition to retain
   every compatible system, including isolated answers, disconnected branches,
   and continuous families.
5. Project that set onto each native parameter to obtain its possible range.
   For a nonempty compatible set and an unrestricted estimate, error at most
   0.001 in every coordinate is
   possible exactly when every range has width at most 0.002. Requiring the
   estimate itself to be a compatible physical system is a separate test.

The costly step is computing the complete compatible set and its projections.
For fixed optics and sampling clock, the theoretical dependence on sample
count is polynomial, but the constants and exponents can be enormous. The
reduced compiler's conservative degree bound at 200 samples is 1,076,096.
This is a polynomial degree bound, not a measured running time or storage bound.

## What has been completed

| Layer | Established result | Current limit |
| --- | --- | --- |
| Exact inverse | A terminating construction for every compatible physical system under the stated finite-input and sampled-time model | No practical complete decomposition of the full-prior 200-sample problem |
| Native uncertainty | Exact parameter envelopes and recovery-to-tolerance decisions in principle | Useful record-specific envelopes have not been computed globally |
| Algebraic reductions | Five-root forward compiler; affine geometry elimination; later guarded optical reductions | Exceptional branches and denominator conditions must remain accounted for |
| October 14 exact backend | Shared rotor encoding connected to exact real-algebraic queries; full-record contract checks; 6,600 deterministic helpers eliminated exactly | Full-prior feasibility and gap projection remain unresolved under tested resource limits; no completed speedup |
| Certificate engine | Exact rational interval evaluation, shared-geometry LP exclusions, and bounded subdivision with replayable evidence | Saved full-prior subdivision still has four unresolved leaves |
| October 12 local correction | Projected exact-residual self-map and weighted contraction pass on the original prescribed box; native uncertainty below .000132681 at eta=1e-8 | Supplied-box result; full-data compatibility and global exterior exclusion remain separate |
| October 13 noise tolerance | Same-box clipped correction with redesigned projection passes at eta=9.8e-7; explicit full-prior ambiguity prevents .001 accuracy at eta=2.154e-6 | Sufficient local threshold, not an optimal or global guarantee; hardware units unspecified |
| Lean support | Nineteen supporting declarations with saved verification evidence | The full inverse and Python certificate pipeline are not Lean-formalized |

The theorem includes ambiguity. It does not assert that every possible scan
uniquely determines its hardware. Measurement error, zero wedges, and other
degenerate configurations can leave genuinely different explanations.

The full-vector optical model here couples the two transverse directions.
The older `risley_lattice/` package at the repository root uses the canonical
independent-axis model. Its numerical results are recorded separately in
section 9 of the report and in [EVIDENCE_REPORT.md](EVIDENCE_REPORT.md).

## Replay saved implementation evidence

The certificate engine uses Python 3.10 or newer and only the standard
library. From the repository root:

```sh
cd research/full18/certificate_engine
python engine.py verify spotcheck/small_box_input.json spotcheck/small_box_certificate.json
python adaptive.py verify adaptive_checks/full_prior_input.json adaptive_checks/full_prior_certificate.json
```

These commands replay saved certificates. The small box was supplied to the
engine; it was not recovered from observations. Verification of the full-prior
certificate preserves its unresolved regions and does not establish global
recovery. See the engine README for further commands and outcome semantics.

Historical proof checks and numerical experiments have their own dependencies
and execution contracts. Some preserve original machine paths or source hashes;
they are evidence snapshots, not a newly unified portable solver. The imported
engine and proof sources are unchanged so their recorded hashes remain usable.
Build any Lean package outside the Dropbox checkout as directed by the root
repository guidance. Compiled Lean artifacts are omitted.

## Source preservation

This directory brings together work that previously lived in a separate local
research workspace. [SOURCE_SNAPSHOT.json](SOURCE_SNAPSHOT.json) records the
size and SHA-256 of each imported file and names omitted machine artifacts and
Library transfer metadata. Imported scientific files are copied byte-for-byte;
the original workspace is preserved. `.gitattributes` disables line-ending
conversion here to retain certificate and source-hash identity.

Earlier report revisions, source backups, saved synthetic observations,
supporting proofs, and result files remain available as provenance. Dates and
claims in those historical files belong to their original revision. This
README and report revision 13 describe the current status.
