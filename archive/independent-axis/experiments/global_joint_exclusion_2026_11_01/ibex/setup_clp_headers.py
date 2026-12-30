"""Locally extract headers matching the already pinned CLP runtime libraries."""
from pathlib import Path
import hashlib,json,subprocess
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
DEST=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
packages=['coinor-libclp-dev=1.17.9+ds-1','coinor-libcoinutils-dev=2.11.4+repack1-4',
          'coinor-libosi-dev=0.108.9+ds-1']
done=subprocess.run(['apt-get','download',*packages],cwd=DEST,capture_output=True,text=True)
print(done.stdout,done.stderr,flush=True);done.check_returncode()
manifest=[]
for package in packages:
    name=package.split('=')[0]
    paths=list(DEST.glob(name+'_*.deb'))
    if len(paths)!=1:raise RuntimeError('Ambiguous archive '+name)
    path=paths[0]
    subprocess.run(['dpkg-deb','--extract',str(path),str(DEST/'unpacked')],check=True)
    manifest.append(dict(package=package,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
header=DEST/'unpacked/usr/include/coin/ClpSimplex.hpp'
assert header.is_file()
result=dict(packages=manifest,header=str(header),header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
            system_installation=False)
(HERE/'clp_header_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
