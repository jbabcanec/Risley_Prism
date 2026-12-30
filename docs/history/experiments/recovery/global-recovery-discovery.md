> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_recovery_2026_11_01/discovery/README.md)

# Frozen observation and data-only discovery

This directory concerns the independent-axis model, all eighteen unknowns,
the original native prior, and the exact ideal clock `t=k/20`. It contains
one frozen 200-sample record with a declared per-coordinate allowance of
`1e-8` (the exact stored binary64 value) and native accuracy target `0.001`.
There is no full-prior global recovery certificate here.

`record.json` SHA256:
`da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5`.

## Separation of generation, discovery, and scoring

`generate.py` created the record from standard battery case 1, seed 2026.
Generation parameters and provenance are stored separately in
`generation_only/`. The observation file contains no generating parameters.
The simulator uses its ordinary sampling implementation; the subsequent
ideal-clock interval check includes the resulting numerical discrepancy
within the declared allowance.

`discover.py` read only `record.json`, disabled battery generation/canonical
sorting helpers, and called `recover18(..., certify=False)`. Its saved
`candidate.json` records Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1 and source
hashes captured before the run. The blind fit took 0.903 seconds on the
pinned bundled runtime, using `hybrid/separable:primary`. An independent
full-record ideal-clock interval check proved the candidate compatible.
No physical-order postprocessing was applied.

Only the separate `score.py` process read the generation parameters. Its
maximum native parameter error was `1.2594e-10`. That is a synthetic scoring
result, not evidence that other original-prior compatible systems are absent.

## Necessary global cuts from the observations

`record_cuts.py` reads observations and their allowance, without a candidate
or generating parameters. `record_cuts.json` reuses the existing proved
independent-axis scan-excursion and output-transmission inequalities, with
their source hashes. It establishes:

- At least one wedge obeys `abs(tan(ax_i)) > 8333/500000` (about 0.955 degrees).
- The second normalized transmitted exit root has a positive lower bound
  at 284 of the 400 axis/sample ports.
- The third normalized transmitted exit root has a positive lower bound
  at all 400 ports, with minimum lower bound about `0.0282281`.

These are consequences of the observations over the complete original
prior. No wedge identity, speed order, candidate neighborhood, sequential
ray condition, or additional branch margin is assumed. They do not by
themselves localize all eighteen parameters to the accuracy target.

The exact SMT graph uses a scaled root. Before prism `j`,
`H=(1+b_axis^2) product_(i<j)(1+a_i^2)^2`; therefore the necessary cut is
`E_graph^2 >= lower^2 H`. The adapter emits that polynomial inequality.
Its collective wedge cut uses the supplied full source observation sequence;
without that sequence it rechecks the cut using only the query samples and
omits it if those samples do not justify it.

`check_cut_binding.py` replays every cut and checks the actual graph allowance,
sample constants, complete supplied record, and source hashes. All six
negative controls pass in `cut_binding_final.json`: changed root bound, full
record, queried observation, eta argument, actual graph eta, and graph source
hash are rejected. The earlier binding-check outputs are retained as history.

## Relaxed exterior compiler audit

`audit_relaxation.py` inspected the final `exterior_relaxation.py` source
`bb1684a403d54f025643b5c87a9845f6b90a11eac113bc63ae1270c6da8394cc`.
The saved `relaxation_audit.json` binds the six-sample query at
`0,1,2,50,100,199` to this record and candidate. It verifies the exact expected
48 removed prior rows, 54 replaced rotor rows, and all 349 unchanged remaining
constraints; it checks all 36 native exterior threshold directions.

The implication review found no defect: the prior bounds round outward,
while the native accuracy window rounds inward. The normalized equations
`C+hS=1`, `S=h(1+C)` uniquely define the original step rotation because
`1+h^2>0`; exact angle addition supplies each requested integer power. Only
always-positive rotor denominators are discarded. Optical root, intersection,
forward, transfer, and observation obligations remain.

This audit is a structural regression plus mathematical review, not a
machine-checked proof or an exterior UNSAT result. The sibling relaxation
experiments retain `UNKNOWN` for the attempted full-horizon coordinate sides.
No spectral peak has been promoted to a rigorous speed restriction.
