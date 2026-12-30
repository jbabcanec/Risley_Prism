"""Rebuild only the ScanReconstruction.zip payload read by robust_replication.

The frozen manifest lists all 178 research/ members of the original archive
(SHA-256 99fe4b1a9850a45a4bce8193e9d96baf9818149f42ed4dcf709d0dd98a62ef92).
The five other members are unused by the bundle chain and omitted here.
Eight members are figures copied from published papers. They are not on GitHub.
Run python -B -S tools/prepare_scan_bundle.py from a checkout that has them.
"""
import argparse
import hashlib
import io
from pathlib import Path
import zipfile

MANIFEST = Path(__file__).with_name("scan_reconstruction.sha256")
MANIFEST_SHA256 = "a9ca147e484f2d7b683419c113f5f8d7279f2797fb26805ad624994f0f342d18"
TARGET = Path("research/full18/direct_inverse_2026_12_22/ScanReconstruction.zip")
FIGURES = "research/full18/realistic_shape_2026_12_22/"
COPIED = {f"{FIGURES}{name}{i}.png" for name in ("external/S", "profile_data/panel") for i in range(1, 5)}


def read_sources(root, allow_missing=False):
    # Universal newlines allow CRLF checkouts of the manifest only.
    text = MANIFEST.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"Unexpected manifest contents in {MANIFEST}")
    sources = {}
    for line in text.splitlines():
        digest, name = line.split("  ", 1)
        if name in COPIED and allow_missing and not (root / name).exists():
            continue
        path = (root / name).resolve(strict=True)
        path.relative_to(root)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        sources[name] = data
    return sources


def pack(sources):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sources.items():
            info = zipfile.ZipInfo(name, (2026, 12, 22, 0, 0, 0))
            info.create_system = 3
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(buffer) as archive:
        if archive.namelist() != list(sources) or any(
            archive.read(k) != v for k, v in sources.items()
        ):
            raise ValueError("Archive verification failed")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "archive/full18",
                        help="folder that holds research/full18 (defaults to archive/full18)")
    parser.add_argument("--check", action="store_true",
                        help="verify checkout sources without writing an archive")
    args = parser.parse_args()
    try:
        root = args.root.resolve(strict=True)
        sources = read_sources(root, allow_missing=args.check)
        absent = sum(name not in sources for name in COPIED)
        print(f"Verified {len(sources)} research files"
              + (f". {absent} figures copied from published papers are not on GitHub" if absent else ""))
        if args.check:
            return
        target = root / TARGET
        target.parent.resolve(strict=True).relative_to(root)
        payload = pack(sources)
        with target.open("xb") as output:
            output.write(payload)
        print(f"Created {target} (bundle input only)")
    except FileExistsError:
        parser.error(f"Refusing to overwrite {target}")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
