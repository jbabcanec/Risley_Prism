# What is not on GitHub

The [GitHub repository](https://github.com/jbabcanec/Risley_Prism) is public. It has the same folders and files as the authors' folder, except for 5,667 files (16 GB) in these groups:

| Only in the authors' folder | Files | Size | Why |
|---|---:|---:|---|
| Raw results, training data, trained networks and build output in `archive/independent-axis/` and `archive/full18/` | 784 | 15.0 GB | Too big for Git, or made by the code that is on GitHub. [large-files.tsv](docs/storage/large-files.tsv) (647 files, 11.25 GB) and [LOCAL_OUTPUTS.tsv](archive/full18/research/full18/LOCAL_OUTPUTS.tsv) (12 files) list sizes and hashes |
| `archive/recovery/`, `archive/scratch/`, `archive/python-cache/` | 204 | 0.34 GB | Backups of the project and scratch files |
| `.codex-deps/`, `.claude/`, `__pycache__/`, `desktop.ini`, Windows shortcuts and one copied Linux package | 4,424 | 0.26 GB | Programs, their caches and their settings |
| `archive/independent-axis/experiments/results/lisa_2026_*/` | 159 | 0.22 GB | Shared with us privately |
| `archive/frozen-paper/`, `archive/optics-drafts/` | 64 | 0.13 GB | Older drafts of the paper, December 1 to 24. The [current paper](manuscript/README.md) replaces them. Two files contain a copy of a published figure |
| `docs/references/References/` and nine copied figures in `archive/full18/research/full18/realistic_shape_2026_12_22/` | 32 | 0.04 GB | Copyrighted works of others. The citations are in [REFERENCES.md](docs/references/REFERENCES.md) |

The paper has been on GitHub since December 30, 2026. [.gitignore](.gitignore) contains the rules above. [tools/mirror.py](tools/mirror.py) follows them and prints these counts every time it runs.

## Keeping GitHub equal to this folder

```sh
python -B tools/mirror.py PATH_TO_CLONE
python -B tools/mirror.py PATH_TO_CLONE --commit "What changed"
```

The first command lists the differences between this folder and a separate clone of the repository, and counts the files that are only here. With `--kept` it also prints each of their names. The second also records them in the clone as one commit. Neither changes this folder and neither publishes anything. That takes a `git push` in the clone.

**Do not run `git add`, `git clean`, `git restore` or `git pull` in this folder.** Its own Git index is older than the layout and shows the files moved on December 24 as missing.

## Generated files

Both lists use the path names of the time when they were written. Names that begin with `experiments/` are now under `archive/independent-axis/`. Names that begin with `research/` are under `archive/full18/`. `python -B tools/audit_repository.py --local --hash-large` reads all of them and may download them from Dropbox first.
