"""Keep the public GitHub repository equal to this folder.

    python -B tools/mirror.py CLONE                        list the differences
    python -B tools/mirror.py CLONE --commit "Message"     record them in CLONE as one commit

CLONE is a clone of the repository outside this folder. This folder is the reference: files that
are new or changed here go into the clone, and files that are gone here leave it. What .gitignore
lists stays here. The archive is closed, so its public files are compared by name only, because
reading them would download them from Dropbox. Nothing here is changed and nothing is pushed.
"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from audit_repository import NOTES, ROOT, private

PROGRAMS = {".git", ".claude", ".codex-deps", "__pycache__"}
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
    """Every file of this folder outside the archive, and whether it is only online."""
    found, folders = {}, [ROOT]
    while folders:
        for item in os.scandir(folders.pop()):
            path = Path(item.path).relative_to(ROOT).as_posix()
            if item.is_dir(follow_symlinks=False):
                if item.name not in PROGRAMS and path != "archive":
                    folders.append(item.path)
            elif item.is_file(follow_symlinks=False):
                found[path] = bool(getattr(item.stat(follow_symlinks=False), "st_file_attributes", 0) & ONLINE_ONLY)
    found["archive/README.md"] = False
    return found


def ignored(clone, paths):
    run = subprocess.run(["git", "--git-dir", str(clone / ".git"), "--work-tree", str(ROOT), "check-ignore",
                          "--no-index", "-z", "--stdin"], cwd=ROOT, stdout=subprocess.PIPE,
                         input=b"".join(p.encode() + b"\0" for p in paths))
    if run.returncode not in (0, 1):
        raise RuntimeError("git check-ignore failed")
    return {p.decode() for p in run.stdout.split(b"\0") if p}


def content(path):
    """What GitHub gets. Study files keep their exact bytes. Other text files get plain line ends."""
    if path in NOTES:
        return NOTES[path].encode()
    data = (ROOT / path).read_bytes()
    if not path.startswith("research/full18/") and (Path(path).suffix or Path(path).name) in TEXT:
        data = data.replace(b"\r\n", b"\n")
    return data


def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def compare(clone, public):
    """Returns {path: blob} of the new and of the changed files, and the paths that are gone here."""
    here = files_here()
    hidden = ignored(clone, here)
    new, changed = {}, {}
    for path, online in sorted(here.items()):
        if path in public:
            if not online:
                name = blob(content(path))
                if name != public[path][1]:
                    changed[path] = name
        elif path in NOTES or path not in hidden:
            new[path] = blob(content(path))
    gone = [p for p in public if p not in here and not (p.startswith("archive/") and (ROOT / p).exists())]
    result = (public.keys() | new.keys()) - set(gone)
    wrong = sorted(p for p in result if private(p))
    if wrong:
        raise ValueError("These files may not be public: " + ", ".join(wrong[:10]))
    if len({p.casefold() for p in result}) != len(result):
        raise ValueError("Two file names differ only in upper and lower case")
    return new, changed, gone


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
    args = parser.parse_args()
    clone = args.clone.resolve(strict=True)
    if clone == ROOT or ROOT in clone.parents or not (clone / ".git").is_dir():
        parser.error("CLONE has to be a clone of the repository outside this folder")
    if git(clone, "status", "--porcelain"):
        parser.error("The clone has changes of its own. Commit or remove them first.")
    public = tree(clone, "HEAD")
    new, changed, gone = compare(clone, public)
    for label, paths in (("new here", new), ("changed here", changed), ("gone here", gone)):
        for path in sorted(paths):
            print(f"{label:<13} {path}")
    if not (new or changed or gone):
        print(f"Equal: {len(public):,} files.")
    elif args.commit:
        print("Committed", record(clone, public, new, changed, gone, args.commit + "\n"))
    else:
        print(f"{len(new)} new, {len(changed)} changed, {len(gone)} gone. Nothing was changed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as problem:
        sys.exit(f"Stopped: {problem}")
