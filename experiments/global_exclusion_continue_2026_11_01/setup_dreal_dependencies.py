"""Extract official Ubuntu and dReal PPA dependencies into the local runtime."""
from pathlib import Path
import hashlib
import gzip
import json
import os
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent
DEST = HERE / 'runtime'
UNPACKED = DEST / 'unpacked'
packages = ['libnlopt0=2.7.1-5build2', 'libgmpxx4ldbl=2:6.3.0+dfsg-2ubuntu6.1',
            'coinor-libclp1=1.17.9+ds-1',
            'coinor-libcoinutils3v5=2.11.4+repack1-4',
            'coinor-libosi1v5=0.108.9+ds-1']
out = subprocess.run(['apt-get', 'download', *packages], cwd=DEST,
                     capture_output=True, text=True)
print(out.stdout, out.stderr, flush=True)
out.check_returncode()
base = 'https://ppa.launchpadcontent.net/dreal/dreal/ubuntu/'
index = gzip.decompress(urllib.request.urlopen(base + 'dists/jammy/main/binary-amd64/Packages.gz', timeout=30).read()).decode()
(DEST / 'ibex_packages_index.txt').write_text(index)
sections = [dict(line.split(': ', 1) for line in section.splitlines()
                 if ': ' in line and not line.startswith(' '))
            for section in index.split('\n\n')]
selected = [s for s in sections if s.get('Package') == 'libibex-dev']
if len(selected) != 1:
    raise RuntimeError(f'Expected one libibex package, got {selected}')
pkg = selected[0]
assert pkg['SHA256'] == '40f767e737871070d48a46ac068bb3a7cfc958554c0737762449a6b57ab4811c', 'Pinned IBEX package changed'
archive = DEST / Path(pkg['Filename']).name
urllib.request.urlretrieve(base + pkg['Filename'], archive)
assert hashlib.sha256(archive.read_bytes()).hexdigest() == pkg['SHA256']
manifest = []
for path in sorted(DEST.glob('*.deb')):
    subprocess.run(['dpkg-deb', '--extract', str(path), str(UNPACKED)], check=True)
    manifest.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
env = dict(os.environ)
env['LD_LIBRARY_PATH'] = ':'.join(str(p) for p in [UNPACKED/'usr/lib/x86_64-linux-gnu', UNPACKED/'usr/lib', UNPACKED/'opt/libibex/2.7.4/lib'])
binary = UNPACKED/'opt/dreal/4.21.06.2/bin/dreal'
linked = subprocess.run(['ldd', str(binary)], env=env, capture_output=True, text=True)
version = subprocess.run([str(binary), '--version'], env=env, capture_output=True, text=True)
result = dict(packages=manifest, ppa_package=pkg, ldd=linked.stdout,
              version=version.stdout, version_stderr=version.stderr, returncode=version.returncode,
              ld_library_path=env['LD_LIBRARY_PATH'])
(DEST/'dependency_manifest.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
