"""Keep the public GitHub repository equal to this folder, and say what is not on it.

    python -B tools/mirror.py CLONE                        list the differences
    python -B tools/mirror.py CLONE --commit "Message"     record them in CLONE as one commit
    python -B tools/mirror.py CLONE --kept                 also list every file that is only here

CLONE is a clone of the repository outside this folder. This folder is the reference: files that
are new or changed here go into the clone, and files that are gone here leave it. What .gitignore
lists stays here. Every run ends with the number of those files and the reasons. The public files
of the older collections in archive/ are compared by name only, because reading them would download
them from Dropbox. Nothing here is changed and nothing is pushed.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from audit_repository import ROOT, private, reason

EXACT = ("research/", "archive/full18/research/", "manuscript/")     # hash lists cover files in these folders
TEXT = {".md", ".py", ".txt", ".tsv", ".csv", ".json", ".sha256", ".gitignore"}
ONLINE_ONLY = 0x1000 | 0x40000 | 0x400000       # Windows marks files that are not on this disk


def git(clone, *args, data=None, index=None):
    env = {**os.environ, **({"GIT_INDEX_FILE": str(index)} if index else {})}
    return subprocess.run(["git", "-C", str(clone), *args], input=data, stdout=subprocess.PIPE,
                          check=True, env=env).stdout


def tree(clone, commit):
    """Every file of a commit: its mode and the name of its content."""
    files = {}
    for entry in git(clone, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if entry:
            about, path = entry.split(b"\t", 1)
            mode, _, blob = about.decode().split()
            files[path.decode()] = (mode, blob)
    return files


def files_here():
    """Every file of this folder: its size, and whether its content may be read without a download."""
    found, folders = {}, [ROOT]
    while folders:
        for item in os.scandir(folders.pop()):
            path = Path(item.path).relative_to(ROOT).as_posix()
            if item.is_dir(follow_symlinks=False):
                if path != ".git":
                    folders.append(item.path)
            elif item.is_file(follow_symlinks=False):
                about = item.stat(follow_symlinks=False)
                closed = path.startswith("archive/") and not path.startswith(("archive/README.md", "archive/full18/"))
                online = getattr(about, "st_file_attributes", 0) & ONLINE_ONLY
                found[path] = (about.st_size, not closed and not online)
    return found


def ignored(clone, paths):
    run = subprocess.run(["git", "--git-dir", str(clone / ".git"), "--work-tree", str(ROOT), "check-ignore",
                          "--no-index", "-z", "--stdin"], cwd=ROOT, stdout=subprocess.PIPE,
                         input=b"".join(p.encode() + b"\0" for p in paths))
    if run.returncode not in (0, 1):
        raise RuntimeError("git check-ignore failed")
    return {p.decode() for p in run.stdout.split(b"\0") if p}


def content(path):
    """What GitHub gets. Studies and the paper keep their exact bytes. Other text files get plain line ends."""
    data = (ROOT / path).read_bytes()
    if not path.startswith(EXACT) and (Path(path).suffix or Path(path).name) in TEXT:
        data = data.replace(b"\r\n", b"\n")
    return data


def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def compare(clone, public):
    """Returns {path: blob} of the new and of the changed files, the paths that are gone here, and
    {path: size} of the files that are only here."""
    here = files_here()
    hidden = ignored(clone, here)
    new, changed = {}, {}
    for path, (_, readable) in sorted(here.items()):
        if path in public:
            if readable:
                name = blob(content(path))
                if name != public[path][1]:
                    changed[path] = name
        elif path not in hidden:
            new[path] = blob(content(path))
    gone = [p for p in public if p not in here]
    kept = {p: here[p][0] for p in hidden if p not in public}
    result = (public.keys() | new.keys()) - set(gone)
    wrong = sorted(p for p in result if private(p))
    if wrong:
        raise ValueError("These files may not be public: " + ", ".join(wrong[:10]))
    if len({p.casefold() for p in result}) != len(result):
        raise ValueError("Two file names differ only in upper and lower case")
    return new, changed, gone, kept


def say_kept(kept, every):
    """What GitHub does not have, by reason."""
    number, size = Counter(), Counter()
    for path, length in kept.items():
        number[reason(path)] += 1
        size[reason(path)] += length
    print(f"\nOnly in this folder, not on GitHub: {len(kept):,} files, {sum(kept.values()) / 1e9:.2f} GB.")
    for why in sorted(number, key=size.get, reverse=True):
        print(f"{number[why]:>7,} files {size[why] / 1e6:>10,.1f} MB  {why}")
    if every:
        for path in sorted(kept, key=lambda p: (reason(p), p)):
            print(f"{reason(path)}\t{kept[path]}\t{path}")


def record(clone, public, new, changed, gone, message):
    """Make one commit on top of the clone and bring its files up to date."""
    head = git(clone, "rev-parse", "HEAD").decode().strip()
    names = {**new, **changed}
    listed = git(clone, "cat-file", "--batch-check", data="".join(b + "\n" for b in names.values()).encode())
    known = {line.split()[0] for line in listed.decode().splitlines() if not line.endswith("missing")}
    for path, name in names.items():
        if name not in known:
            made = git(clone, "hash-object", "-w", "--stdin", data=content(path)).decode().strip()
            if made != name:
                raise RuntimeError(f"{path} changed while it was read")
            known.add(name)
    files = {p: v for p, v in public.items() if p not in set(gone)}
    files.update({p: (public.get(p, ("100644",))[0], b) for p, b in names.items()})
    index = Path(git(clone, "rev-parse", "--absolute-git-dir").decode().strip()) / "mirror-index"
    index.unlink(missing_ok=True)
    try:
        git(clone, "update-index", "-z", "--index-info", index=index,
            data=b"".join(f"{mode} {name}\t{path}\0".encode() for path, (mode, name) in sorted(files.items())))
        top = git(clone, "write-tree", index=index).decode().strip()
    finally:
        index.unlink(missing_ok=True)
    commit = git(clone, "commit-tree", top, "-p", head, data=message.encode()).decode().strip()
    git(clone, "read-tree", "-m", "-u", head, commit)
    git(clone, "update-ref", "-m", "mirror", "HEAD", commit, head)
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clone", type=Path)
    parser.add_argument("--commit", metavar="MESSAGE")
    parser.add_argument("--kept", action="store_true")
    args = parser.parse_args()
    clone = args.clone.resolve(strict=True)
    if clone == ROOT or ROOT in clone.parents or not (clone / ".git").is_dir():
        parser.error("CLONE has to be a clone of the repository outside this folder")
    if git(clone, "status", "--porcelain"):
        parser.error("The clone has changes of its own. Commit or remove them first.")
    public = tree(clone, "HEAD")
    new, changed, gone, kept = compare(clone, public)
    for label, paths in (("new here", new), ("changed here", changed), ("gone here", gone)):
        for path in sorted(paths):
            print(f"{label:<13} {path}")
    if not (new or changed or gone):
        print(f"GitHub has {len(public):,} files, all of them as in this folder.")
    elif args.commit:
        print("Committed", record(clone, public, new, changed, gone, args.commit + "\n"))
    else:
        print(f"{len(new)} new, {len(changed)} changed, {len(gone)} gone. Nothing was changed.")
    say_kept(kept, args.kept)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as problem:
        sys.exit(f"Stopped: {problem}")
