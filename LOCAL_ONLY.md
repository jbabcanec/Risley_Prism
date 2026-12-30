# What stays private

This folder and the [GitHub repository](https://github.com/jbabcanec/Risley_Prism) have the same layout and the same files. GitHub is public, so these stay on the authors' machines:

| Kept here only | Why |
|---|---|
| `manuscript/`, `review/`, `archive/frozen-paper/`, `archive/optics-drafts/` and the audit of the paper in `research/full18/audit_2026_12_29/README.md` | The paper and its review, until it is submitted. On GitHub the first two folders hold a short note |
| `docs/references/References/` and nine copied figures in `research/full18/realistic_shape_2026_12_22/` | Copyrighted works of others. The citations are in [REFERENCES.md](docs/references/REFERENCES.md) |
| `archive/independent-axis/experiments/results/lisa_2026_*/` | Shared with us privately |
| `archive/recovery/`, `archive/scratch/`, `archive/python-cache/` | Backups and scratch |
| Large and generated data | Too big for Git. The main lists, with sizes and hashes, are [large-files.tsv](docs/storage/large-files.tsv) (647 files, 11.25 GB) and [LOCAL_OUTPUTS.tsv](research/full18/LOCAL_OUTPUTS.tsv) (12 files) |
| Trained weights, data sets, build output and copied packages in `archive/` | Generated or not ours. About 700 files, 3.6 GB. Never on GitHub |
| `research/full18/unknown_times_2026_12_30/` | The proof is being corrected after its first review |
| `.claude/`, `.codex-deps/`, `desktop.ini` | Settings of the programs on this computer |

[.gitignore](.gitignore) contains these rules, and [tools/mirror.py](tools/mirror.py) follows them.

## Keeping GitHub equal to this folder

```sh
python -B tools/mirror.py PATH_TO_CLONE
python -B tools/mirror.py PATH_TO_CLONE --commit "What changed"
```

The first command lists the differences between this folder and a separate clone of the repository. The second also records them in the clone as one commit. Neither changes this folder and neither publishes anything. That takes a `git push` in the clone.

**Do not run `git add`, `git clean`, `git restore` or `git pull` in this folder.** Its own Git index is older than the layout and shows the files moved on December 24 as missing.

## Generated files

The list of large files uses the path names from before December 24. The 643 entries that begin with `experiments/` are now under `archive/independent-axis/`. Four entries in `research/` did not move. `python -B tools/audit_repository.py --local --hash-large` reads all of them and may download them from Dropbox first.
