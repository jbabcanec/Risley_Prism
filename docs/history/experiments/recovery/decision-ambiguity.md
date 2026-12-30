> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/decision_2026_11_01/ambiguity/README.md)

# Actual-record ambiguity search, November 1, 2026

`risley_lattice/ambiguity_search.py::find_actual_ambiguity` now discovers two
physical systems that fit the **actual observations** and are separated by
more than twice the requested native-coordinate tolerance. Such a pair proves
that no estimate can meet that tolerance for every compatible system. This is
an observation-specific impossibility result, not a statement that the record
has no physical explanation.

All eighteen coordinates remain unknown over the original prior. Weak
Jacobian directions propose pairs first. If necessary, constrained profile
fits keep one endpoint coordinate fixed to preserve the required separation
while fitting the other seventeen. These proposal calculations carry no
guarantee; the final interval endpoint checks make the decision.

## Completed evidence

Tolerance is .001 in every native coordinate. Every proof uses all 200 samples,
the original prior, and the exact rational clock `t_k = k/20`.

| Record | Declared hard position error | Certified uncertainty floor | Largest endpoint error bound against actual observations | Search time |
| --- | ---: | ---: | ---: | ---: |
| 371451, saved blind-refined estimate | 1e-8 | ng1: .00105 | 5.29865e-9 | .859 s |
| Ben90, saved blind-refined estimate | 1e-7 | d_W: .00105 | 2.35619e-8 | .109 s |
| Ben90, fresh blind recovery | 1e-7 | d_W: .00105 | 2.35614e-8 | .094 s after recovery |

The fresh Ben90 run completed successfully: blind `recover18` took 177.408 s
before the ambiguity search. A stop was requested just as its already-completed
output returned; the process exited normally and the result file is complete.
It is not a timeout or an interrupted result. No previous fit initialized this
run. The saved-fit controls explicitly identify their prior blind-fit sources.

The fresh run used Python 3.12 / NumPy 2.3.5 / SciPy 1.18.1; saved-fit controls
used Python 3.11 / NumPy 1.26.4 / SciPy 1.10.1. Timings are descriptive, not an
isolated runtime comparison. These selected development controls do not
establish a population success rate.

For G1 214731 at eta=1e-8, the five-second binary-clock search exhausted its
budget and returned `unresolved`. It made no impossibility or uniqueness claim.
All positive controls independently replay their endpoint certificates. Moving
the actual record by four times eta correctly rejects the actual-record NO,
even though a midpoint-record ambiguity may still exist. An immediate budget
expiration also returns `unresolved`. Ten malformed-input checks and Python
compilation passed.

## Interface and scope

```python
from risley_lattice.ambiguity_search import find_actual_ambiguity

decision = find_actual_ambiguity(
    fitted_parameters, observations, eta=1e-8, tolerance=.001,
    clock="ideal_k_over_20", max_seconds=30,
)
```

`proved_unrecoverable` is returned only when both endpoints are certified
physical and compatible with the actual record, and a coordinate's certified
half-separation strictly exceeds tolerance. Search failures, invalid physical
proposals, incompatible starting estimates and exhausted budgets remain
`unresolved`. No result establishes global recoverability.

The default `binary64_arange` clock preserves existing numerical conventions;
the new decision wrapper should select `ideal_k_over_20` to match its exact
backend. Numerical proposal fits may use binary64 times because the final proof
checks the selected clock independently. The physical/arithmetic scope is the
sampled independent-axis model and `ivx` assumptions, not the coupled-vector
model or unmeasured between-sample behavior.

`run_checks.py` saves the actual observations, initial estimate provenance,
both witness endpoints, certificates, negative controls, runtime versions and
source-file hashes. Files are not overwritten. The hashes are observed source
files at output creation, not an archived image of the live process; the saved
endpoint proofs can be replayed without trusting proposal code.

## Reproduce

From the repository root, use a new output filename:

```sh
python experiments/decision_2026_11_01/ambiguity/run_checks.py false_accept371451 --eta 1e-8 --clock ideal_k_over_20 --output new_371451_proof.json
python experiments/decision_2026_11_01/ambiguity/run_checks.py ben90 --eta 1e-7 --clock ideal_k_over_20 --output new_ben90_proof.json
```

For fresh discovery, add `--blind`; the discovery stage can be slow. The root
decision wrapper supplies an external discovery budget. `--seconds` bounds
only ambiguity proposal search. Bundled Python 3.12 can use `--local-deps` for
the existing pinned `.codex-deps` installation.

Final ideal-clock controls: `371451_ideal_final.json`, `ben90_ideal_final.json`,
and `ben90_blind_ideal_eta1e-7.json`. Earlier binary-clock and development
outputs remain separately preserved.
