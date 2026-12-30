> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_exclusion_continue_2026_11_01/adversarial/README.md)

# Bounded search for distant compatible branches

This experiment reads only the frozen observation and its saved blind fit
from `experiments/global_recovery_2026_11_01/discovery/`. It does not read
generation parameters. The model is independent-axis, the full original
eighteen-dimensional prior is retained, the observation allowance is the
record's exact stored binary64 `1e-8`, and the native target is exact `1/1000`.

`search.py` freezes nineteen numerical proposals before fitting:

- All five nonidentity physical prism permutations, carrying speeds, wedge
  angles, phases and glass indices together.
- All seven nonempty selections of speed-and-phase sign reversal.
- All seven nonempty selections of wedge sign reversal.

These are starting proposals, not asserted model symmetries. Every refinement
releases all eighteen parameters, uses the entire 200-sample record, and keeps
the original bounds. There is no prism sorting. The pinned runtime is Python
3.12.14, NumPy 2.3.5 and SciPy 1.18.1, with BLAS threads set to one. Each child
has a 12-second hard wall cap; the whole run has a 180-second cap. The nonlinear
stage permits 250 evaluations and the existing separable routine adds at most
100 ordinary TRF evaluations. Small residuals receive precision polishing.

All nineteen children completed in 63.90 seconds total, including startup.
All final endpoints passed full-record physical branch checks. None produced
a distant compatible endpoint:

| Proposal family | Count | Full-record compatible endpoints | Result |
|---|---:|---:|---|
| Physical permutations | 5 | 0 | All final points incompatible |
| Speed/phase conjugations | 7 | 0 | All final points incompatible |
| Wedge sign reversals | 7 | 6 | Six returned to the reference; one incompatible |

The six compatible endpoints are within `1.52e-10` native units of the saved
reference. Each was checked as an actual-observation pair on the ideal `k/20`
clock. The exact-rational comparison of certified half-separation floors
against `1/1000` yielded no impossibility witness. Failed numerical proposals
do not exclude their starting regions, and this search does not prove global
uniqueness. `manifest.json`, `proposals.json`, individual `proposal_XX.json`
files, `progress.jsonl` and `summary.json` retain inputs, budgets and source
hashes. No new global decision was established.

## Existing rigorous routes to frequency localization

`frequency_candidates.py` and `spectral.py` are candidate generators; fitting
spectral lines does not certify physical speed bounds. The exact conditional
Prony bounds in `constructive_rotor_entry.py` require an independently
established region and remainder. They cannot discard the rest of this prior.

The collision-safe normalized annihilator in
`research/full18/theory/full_prior_spectral_cover.md` avoids root separation
and retains zero amplitudes, zero speeds and collisions. Its optical remainder
theorem and demonstrated global-tail limitations concern the coupled-vector
model. They have not been substituted for an independent-axis bound here.
A use on this record would require a sound independent-axis optical remainder
over every region being excluded; there is no such useful whole-prior bound
available in this experiment.

The independent-axis `reduced_rotor_ports.py` plus `rotor_cell_exclusion.py`
is an executable exact alternative: necessary halfplanes in a rotor's initial
two-vector can exclude continuous speed intervals, retaining both wedge signs
and degenerate cases. However, it needs informative rotor bounds from the
joint optics.

`rotor_port_audit.py` inspected the already-completed full200-sample native-prior
dyadic fixed point; it ran no new optical contraction. The exact audit shows
that all 803 halfplanes in each of six prism/sign branches allow the zero
rotor at every speed. More strongly, every saved per-time rotor rectangle
contains the entire circle of radius `1/50`, and phase zero is permitted.
That radius exceeds the proved collective lower threshold `8333/500000`.
Consequently every speed also survives these marginal rotor constraints
together with that collective nonzero-wedge cut. The saved
`rotor_port_audit.json` binds this conclusion to the source state and code.
It is a limitation of this particular outer relaxation, not a physical
ambiguity result. A stronger joint optical relation is still required.
