# Exact full18 inverse: current research

Published in this repository on **October 6, 2026**. The research report is
**revision 13, dated October 3, 2026**.

**The complete mathematical inverse is constructed. Making its global
algebraic computation practical remains unfinished.** This package is the
current entry point for the exact coupled three-dimensional vector-Snell
problem with all eighteen native hardware parameters unknown.

## Start here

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
