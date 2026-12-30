# Wedge project instructions

Start with [research/full18/README.md](research/full18/README.md), [REPORT.md](research/full18/REPORT.md) (October 3, revision 13) and the latest entry at the end of [DIARY.md](DIARY.md). Read the diary before assessing capabilities or starting solver experiments. The [December index](research/full18/DECEMBER.md) and [final timing guide](research/full18/finite_2026_12_24/README.md) cover the later work. [CLAUDE.md](CLAUDE.md) gives a review sequence.

## Preserve the scientific distinctions

- The current model couples three-dimensional vector Snell refraction across three ordered prisms with 18 unknowns. Keep slot order, units, physical traversal tests and timing assumptions explicit. The exact compatible-set inverse exists in principle. Efficient guaranteed recovery on the full prior remains open. A bounded search can stop unresolved.
- Keep timed exact identification, noisy feasibility and programmable image reproduction separate. Use deterministic bounds for guarantees. Label statistical diagnostics and empirical fits as such.
- The earlier independent-axis model has its own records, formalization and solver. Read [its original architecture, commands and caveats](docs/archive/LEGACY.md) before changing that layer. Preserve parity with `archive/independent-axis/reverse_problem_v2/core.py` there. Pin BLAS threads for reproducible batteries. The gallery in `archive/independent-axis/forward_problem/` uses different physics.

## Preserve the evidence

- Consult [SOURCE_SNAPSHOT.json](research/full18/SOURCE_SNAPSHOT.json) before editing imported sources. Keep hash-bound inputs and historical outputs byte-for-byte at their recorded paths. Put new experiments in separate dated directories and log the model, parameters, commands, outcomes and failures.
- Keep Lean builds and `.lake` outside Dropbox. Use the pinned Mathlib version in the relevant study. The older `archive/independent-axis/formal/` build lives at `C:/Users/josep/lean/risley`. Keep those two copies synchronized if modifying that older layer.
- Follow [LOCAL_ONLY.md](LOCAL_ONLY.md). The paper has been public since December 30, 2026. Keep the older drafts, collaborator material, copyrighted references, scratch and recovery data out of public Git. Opening an online-only file downloads it. Prefer targeted checks to recursive archive reads.
- Run `python -B tools/review.py` from the root for the public checks. A verified log is evidence of a prior run. State explicitly when you rebuild Lean or repeat an experiment.
