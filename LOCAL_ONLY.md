# Files kept local

This repository is public. The following stay on the authors' machines and are not in git.

1. **Collaborator deliverables** (`experiments/results/lisa_2026_*/`). Shared with us privately.
   The scripts and reports that read them are in the repository.
2. **The optics paper draft** (`paper_optics/`), until it is submitted.
3. **Reference PDFs** (`resources/References/`). Copyrighted works. The citations are in
   `resources/REFERENCES.md`. The PDFs were removed from the whole git history on December 3, 2026.
4. **Scratch and third-party packages** (`tmp/`, and the solver packages in
   `experiments/global_exclusion_continue_2026_11_01/runtime/`).
5. **Generated data over 1 MB, and every `.bin` dump.** 647 files, 11.25 GB in all, mostly
   solver covers and certificate dumps under `experiments/global_joint_exclusion_2026_11_01/`.
   Each one is listed with its size and SHA-256 in `LARGE_FILES_NOT_IN_GIT.tsv`, so a regenerated
   or archived copy can be checked against it. They are outputs of scripts in this repository.

Code, Lean sources (generated certificate files included), notes, logs and data files up to 1 MB
are all in git.
