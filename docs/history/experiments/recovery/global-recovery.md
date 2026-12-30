> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_recovery_2026_11_01/README.md)

# Global .001 recovery attempt — unresolved

The requested milestone is **not achieved**. A fresh observation-only fit
recovers a compatible eighteen-parameter system, but no useful global accuracy
certificate over the original broad prior has been obtained. No paper files
were edited. The independent-axis working model is used throughout; this is
not a certificate for the separate coupled-vector full18 model.

## Frozen input and blind discovery

`discovery/record.json` contains200 positions on the declared ideal k/20 clock,
the original prior, and a hard componentwise allowance of1e-8 (its exact stored
binary64 value). Its SHA256 is
`da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5`.
The generation parameters are kept in a separate `generation_only/` directory.
The discovery process reads the observation file only, disables generation
helpers, and performs no physical-order sorting after fitting.

The pinned numerical solver returned a candidate in0.903s. An independent
ideal-clock point enclosure verifies its physical branch and every observation
within eta. A separate scoring process measures maximum native error1.2594e-10;
this post-hoc score is not a global guarantee. Neither generating parameters nor
a supplied neighborhood are used in the global queries or contractions.

## Work actually executed

1. **Rational global exterior queries.** New `exterior_relaxation.py` replaces
   expensive algebraic prior constants with outward rational caps, and replaces
   native accuracy thresholds with inward rational windows. Every original
   exterior competitor remains. Optional exact normalized rotor charts share
   low-degree rotation powers at samples0,1,2,50,100,199. All optical branch
   guards and observation constraints remain. Sixteen controls and543 exact
   generated-rotor assertion checks pass; an independent implication audit
   checks the prior, rotor and observation bindings. Eight coordinate-side
   executions return UNKNOWN, including a45s/1536MB strengthened rerun. No
   complete native coordinate side has been excluded. See `relaxation/`.

2. **Observation-derived global restrictions.** The existing scan-excursion
   theorem proves at least one wedge has absolute tangent greater than
   8333/500000 (about.955 degrees). Existing output bounds yield positive
   transmitted-root margins at all400 final-prism axis/sample ports and284
   second-prism ports. These are derived from the observations, with no added
   physical margin or candidate box. Exact SMT also confirms the already
   excluded collective small-wedge region; that plumbing control is not an
   additional uniqueness theorem. The cut adapter rejects six source/data/noise
   mismatches and tamper cases. See `discovery/record_cuts.py` and its evidence.

3. **Shared geometry and verified linear relaxations.** Existing exact source
   cancellation is now run on this optical record. A new division-free cofactor
   helper eliminates all four affine coordinates from necessary five-row
   constraints, retaining rank-deficient cases. Exact identity, bounded-noise,
   source-binding and tampering controls pass. Original-prior runs with these
   cuts and stronger physical margins do not narrow any physical coordinate.
   This is measured failure of these relaxations, not proof that the inverse is
   impossible. See `geometry/` and `contractor/`.

4. **Outward dyadic propagation.** New `dyadic_contractors.py` removes a rational-
   expression-size abort by rounding interval endpoints outward with exact
   integer floor/ceiling. It preserves the original term-isolation rules,
   strict-guard rejection tests, closed covering slices and zero-divisor checks.
   Controls pass1,038 exact primitive-containment checks and36 compatible
   polynomial-system retention cases, with additional independent review.
   The whole200-sample problem now reaches an actual fixed point, rather than
   stopping partway through propagation. This is an arithmetic improvement,
   not a global recovery certificate.

| Executed relaxation | Verified LP proposals | Physical bound updates | Outcome |
|---|---:|---:|---|
| Original quadratic graph,8 samples | 37/37 | 0 | unresolved |
| Source-cancellation bridge,8 samples | 37/37 | 0 | unresolved |
| Four-coordinate circuits,8 samples | 37/37 | 0 | unresolved |
| Sharpened margins,8 samples | 37/37 | 0 | unresolved |
| Sharpened margins,16 samples | 31/37 | 0 | unresolved |
| Completed dyadic propagation followed by LP,8 samples | 37/37 | 0 | unresolved |
| Original graph,all200 samples,9 selected coordinates | 0/19 | 0 | unresolved; proposals yielded no accepted certificate |

With sharpened margins and the original coarse angular outer bounds, dyadic
propagation visits58,251 constraints, tightens16,570 auxiliary bounds and reaches
a fixed point in39.28s. Replacing the coarse caps by80-bit outward enclosures of
the original native angular prior gives61,088 visits and17,729 auxiliary updates,
reaching a fixed point in40.03s. Both use all200 observations and leave all18
physical input intervals unchanged. Internal-state tightening must not be
reported as physical-parameter recovery.

## What this establishes and what it does not

The global computational bottleneck persists even after removing expensive
angle constants, sharing late-time rotor powers, eliminating affine variables
from necessary constraints, adding proven physical margins, and completing
whole-record propagation. The tested relaxations still lose too much of the
joint relationship among rotor motion, refraction and common hardware to force
the parameters into a small set. The numerical initializer is already adequate
on this record; improving its synthetic parameter error does not close this gap.

The full-prior candidate exterior is still unresolved. There is no SOLVED
verdict, no recovered global .001 error box, no assumption that the truth lies
near the fit, and no promoted SAT relaxation. Unknown/resource-limited regions
remain retained. Earlier exact-decimal eta queries and later frozen-binary eta
queries are explicitly distinguished in `relaxation/SUMMARY.json`; no positive
recovery conclusion is transferred between them. The archived query tolerance
uses the stored binary64 .001 input; the requested mathematical milestone
requires bounds no larger than exact1/1000 in every native coordinate.

The next substantive obligation is a stronger joint optical constraint or
exact elimination that excludes complete native exterior regions. Repeating
these unchanged relaxations, increasing fit accuracy, or counting auxiliary
bound updates does not satisfy that obligation.

## Reproduction

From the repository root, using Python3.11 for the exact dyadic checks:

```text
python experiments/global_recovery_2026_11_01/check_dyadic.py --output NEW_CONTROLS.json
python experiments/global_recovery_2026_11_01/check_dyadic.py --samples 200 --steps 160000 --native-prior --output NEW_PROPAGATION.json
```

The blind recovery and LP comparisons use the pinned Python3.12/NumPy2.3.5/
SciPy1.18.1 runtime described in `discovery/README.md` and the preceding solver
benchmark. The exact SMT backend records its own Z3 version, budgets, query
hash and trusted-solver status. Its UNSAT evidence is not an independently
replayed formal proof. Interval/LP experiments retain their distinct arithmetic
and verification contracts.

Completed JSON, SMT2 and compressed proof files are preserved. Compilation is
not included in the SMT backend time limit; LP proposal limits do not bound
exact graph construction or dual checking. Setup errors before producing
evidence (an incorrect imported checker name and list/array conversion) were
fixed before the successful dyadic runs; they supplied no mathematical result.
