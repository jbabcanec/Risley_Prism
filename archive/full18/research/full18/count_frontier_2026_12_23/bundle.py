"""Assemble this research directory and its pinned project dependencies."""
from pathlib import Path
import zipfile
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'WedgeCount.zip'
OLD=HERE.parent/'robust_replication_2026_12_23'/'WedgeVerification.zip'
INTRO="""# Minimum active wedge count

Open [the report](research/full18/count_frontier_2026_12_23/README.md) and its [comparison](research/full18/count_frontier_2026_12_23/Minimum.png).
The new result concerns programmed speeds within 20 percent of their means under the December optical model. It does not identify an original scanner.

From the extracted root, run these commands with Python 3.11, NumPy and SciPy.

~~~powershell
Set-Location research/full18/count_frontier_2026_12_23
python -B certify.py
python -B rank/independent.py --half
~~~

The package includes earlier project files required for replay. Older research reports describe earlier results. The current report supersedes their wedge counts under the programmed-speed assumptions. Some links to the broader history require the repository. No external runtime or paper PDFs are bundled.
"""

def build():
    with zipfile.ZipFile(OLD) as z:
        files={k:z.read(k) for k in z.namelist() if k.startswith('research/')}
    for k,v in files.items():
        if (ROOT/k).read_bytes()!=v:raise ValueError('prior file changed '+k)
    extra=[HERE.parent/f for f in ('window_inverse_2026_12_22/test_closure.py',
           'theory/exact_shift_module_obstruction.md','positive_majorant_2026_12_13/README.md')]
    for p in [*HERE.rglob('*'),*extra]:
        if p.is_file() and p.suffix in ('.py','.csv','.json','.gz','.lean','.md','.log','.png') and p.name!='bundle.py':
            files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    files['README.md']=INTRO.encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(k,(2026,12,23,0,0,0)),v,compress_type=zipfile.ZIP_DEFLATED)
    print(len(files),'files',OUT.stat().st_size,hashlib.sha256(OUT.read_bytes()).hexdigest(),flush=True)

def replay():
    with tempfile.TemporaryDirectory(prefix='CountReplay',dir=Path.home()/'AppData/Local/Temp' if sys.platform=='win32' else None) as tmp:
        tmp=Path(tmp)
        with zipfile.ZipFile(OUT) as z:z.extractall(tmp)
        for ln in (tmp/'SHA256SUMS').read_text().splitlines():
            h,key=ln.split('  ',1)
            if hashlib.sha256((tmp/key).read_bytes()).hexdigest()!=h:raise ValueError(key)
        where=tmp/HERE.relative_to(ROOT)
        def job(s):
            r=subprocess.run([sys.executable,'-B',*s.split()],cwd=where,text=True,capture_output=True)
            if r.returncode:
                raise ArithmeticError(s+'\n'+r.stdout[-1200:]+r.stderr[-1200:])
            print(s,(r.stdout+r.stderr).strip().splitlines()[-1][:150],flush=True)
        commands=['certify.py','rank/independent.py --half','boundary/integer_example.py',
             '-m unittest test_pair test_support rank.test_svd boundary.test_diameter research.full18.window_inverse_2026_12_22.test_closure',
             'rank/spectral_collision.py','panel_lean.py','lean/verify_bridge.py']
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(job,commands))
        print('Fresh-copy verification passed',flush=True)

if __name__=='__main__':
    if '--build' in sys.argv:build()
    if '--replay' in sys.argv:replay()
