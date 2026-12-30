> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/decision_2026_11_01/README.md)

# Actual-record solve-or-decide work, November 1, 2026

The user redirected work from manuscript preparation to an executable decision:
determine whether the observed record permits the requested recovery, and return
the parameters when that accuracy is established. No manuscript changes belong
to this follow-up. The practical complete full-prior decision remains unfinished.

The new entry point is `risley_lattice.decision.decide18`, also exported from
`risley_lattice`. It accepts ordered positions, a hard componentwise error bound
`eta`, native accuracy tolerances, and resource budgets. It searches without
truth input and emits `SOLVED`, `NOT_RECOVERABLE`, or `UNRESOLVED`. It preserves
the original independent-axis prior with all18 coordinates unknown. Its clock
is exactly k/20; `decision_clock.py` encloses these rational times instead of
silently equating them with floating-point arange timestamps. The coupled-vector
full18 construction remains a separate research result and model.

`SOLVED` requires a compatible physical candidate and exclusion of all original-
prior competitors outside its native tolerance window. The new exact QF-NRA
adapter supplies that query, with input/source hashes and explicit UNKNOWN.
The exact solver's UNSAT is trusted rather than independently proof-replayed.
A sufficiently broad tolerance can instead contain the whole prior, which is
proved directly with rational arithmetic. This positive control is explicitly
not evidence of useful .001 recovery. Local certificates are not a positive
decision gate.

`NOT_RECOVERABLE` requires two physical systems that fit every actual sample
within eta and differ by strictly more than 2*tolerance in some coordinate.
The new data-only search proposes weak-Jacobian perturbations and constrained
profile fits, then checks both endpoints with interval arithmetic. Fixing one
coordinate to construct a proposal does not narrow the final inference prior.
The wrapper independently replays successful endpoints against its own inputs.

The constructive negative results below are new actual-record evidence. The
truth is used only to generate synthetic observations, never to initialize or
stop the searches. All rows request .001 in every native coordinate.

| Record | eta | Discovery source | Certified coordinate floor | Larger endpoint residual upper bound |
|---|---:|---|---:|---:|
| Standard battery case1 | 1e-5 | Fresh automatic `decide18`, no candidate supplied | d_W: .00105 | 8.91267e-6 |
| Archived371451 | 1e-8 | Previously saved blind fit | ng1: .00105 | 5.29864e-9 |
| Ben90 | 1e-7 | Previously saved blind fit | d_W: .00105 | 2.35618e-8 |
| Ben90, repeat | 1e-7 | Fresh blind `recover18`, previous fit unused | d_W: .00105 | 2.35614e-8 |

Case1 took4.36s including fitting and proof search on the recorded bundled
environment. The fresh Ben90 fit took177.41s; ambiguity verification followed
in.094s. That uncapped development probe is not a result under the wrapper's
default60s fit budget. These are development controls, not a held-out success
rate. Changing eta, accuracy, observations or model changes the question.

The tight-tolerance global route is still unresolved. Actual full-prior exterior
queries ran on flat and nonflat optical data and returned UNKNOWN under their
recorded budgets. A full1600-sample G1 record that already has a successful
conditional local certificate also remains `UNRESOLVED` after its global query
times out. This confirms that the wrapper does not promote local success to a
global answer. No useful tight-tolerance full-prior SOLVED result is claimed.

The earlier `hardware_verdict` could label local bounds SOLVED, synthetic
midpoint-data floors IMPOSSIBLE for an actual record, and exact speed collisions
IMPOSSIBLE even with eta=0. It now returns UNRESOLVED with explicitly scoped
diagnostics. Numeric formula outputs are retained. Old experiments that count
the former verdict strings need their expectations updated before reuse.

Evidence and reproduction:

- `check_decision.py`, `integration.json`:10 passing integration groups,
  including fresh blind case1, exact rational clock containment, strict2tau,
  changed-record rejection, timeout handling and14 invalid-input cases.
- `integration_final.json`:8 applicable groups repeated after the budget-scope
  metadata update; no extra blind campaign. The original blind run is preserved.
- `cli_flat_input.json`, `cli_flat_decision.json`, `cli_checks.json`: actual
  command-line run and refusal to overwrite an existing evidence file.
- `local_success_global_check.json`: G1 full-record existence plus global
  exterior UNKNOWN, with no global accuracy claim.
- `ambiguity/`: search scripts, endpoint evidence and independent ideal-clock
  replay, including refusal after displacing the actual observation.
- `global/`: exact query builder controls, actual exported SMT2 queries,
  compatibility fallback, positive prior-containment controls and UNKNOWNs.
- `hardware/`: legacy false-verdict reproductions and repaired-scope controls.

Run the integration control from the repository root with the pinned Python3.12
runtime and repository `.codex-deps` used in the preceding solver benchmark:

```text
python experiments/decision_2026_11_01/check_decision.py --local-deps --blind --output NEW_RESULT.json
```

For the installed system Python3.11/SciPy1.10 environment omit `--local-deps`;
its numerical search path and runtime can differ. Each report records its
runtime and source hashes. Earlier reports remain execution snapshots when
later source changes occur; do not rewrite evidence to claim a new execution.
