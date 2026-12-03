"""Download and inspect the upstream pinned dReal Debian archive locally.

Run in existing Ubuntu WSL. No apt configuration or system installation.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import urllib.request

HERE=Path(__file__).resolve().parent
DEST=HERE/'runtime'
DEST.mkdir(exist_ok=True)
URL='https://github.com/dreal/dreal4/releases/download/4.21.06.2/dreal_4.21.06.2_amd64.deb'
SHA='c1798357bd967bf84b06fdaf7e962e102ff6703b3dee546fdc02862a1ecc09f1'
archive=DEST/'dreal_4.21.06.2_amd64.deb'
if not archive.exists():
    urllib.request.urlretrieve(URL,archive)
assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA
print(subprocess.run(['dpkg-deb','--info',str(archive)],capture_output=True,text=True,check=True).stdout,flush=True)
unpacked=DEST/'unpacked'
subprocess.run(['dpkg-deb','--extract',str(archive),str(unpacked)],check=True)
binary=unpacked/'opt/dreal/4.21.06.2/bin/dreal'
if not binary.exists():
    binaries=list(unpacked.rglob('dreal'))
    binary=next(p for p in binaries if p.is_file())
linked=subprocess.run(['ldd',str(binary)],capture_output=True,text=True)
manifest=dict(url=URL,sha256=SHA,binary=str(binary),ldd=linked.stdout)
(DEST/'package_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2),flush=True)
