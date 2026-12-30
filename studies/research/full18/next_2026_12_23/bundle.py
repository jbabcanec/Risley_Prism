"""Package only the research sources and verified historical dependencies."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import zipfile,hashlib,tempfile,sys,subprocess,os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRIOR=HERE.parent/'count_frontier_2026_12_23'/'WedgeCount.zip'
OUT=HERE/'WedgeReplay.zip'
INTRO="""# Wedge count and unlimited-duration programs

Start with the [current report](research/full18/next_2026_12_23/README.md).
From this extracted directory, run the following commands in a Python 3.11 environment with NumPy and SciPy.

~~~powershell
python -B research/full18/next_2026_12_23/replay.py
python -B research/full18/next_2026_12_23/field_proof.py
python -B research/full18/next_2026_12_23/grid.py
python -B -m unittest discover -s research/full18/next_2026_12_23 -t .
~~~

The separate combined Lean replay needs Lean 4.33.0 and a matching built Mathlib. The archive includes earlier reports for reference. Some historical links lead outside this replay set. The archive includes no toolchains or paper PDFs.
"""
def build():
    with zipfile.ZipFile(PRIOR) as old:
        files={k:old.read(k) for k in old.namelist() if k.startswith('research/')}
    for k,v in files.items():
        if (ROOT/k).read_bytes()!=v: raise ValueError('prior changed '+k)
    for p in HERE.rglob('*'):
        if p.is_file() and p.suffix in ('.py','.json','.gz','.csv','.log','.md','.lean') and p.name!='bundle.py':
            files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    files['README.md']=INTRO.encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(k,(2026,12,23,0,0,0)),v,compress_type=zipfile.ZIP_DEFLATED)
    print(len(files),'files',OUT.stat().st_size,hashlib.sha256(OUT.read_bytes()).hexdigest(),flush=True)

def check():
    with tempfile.TemporaryDirectory(prefix='Wedge23-',dir=Path.home()/'AppData/Local/Temp' if sys.platform=='win32' else None) as tmp:
        tmp=Path(tmp)
        with zipfile.ZipFile(OUT) as z: z.extractall(tmp)
        for ln in (tmp/'SHA256SUMS').read_text().splitlines():
            h,k=ln.split('  ',1)
            if hashlib.sha256((tmp/k).read_bytes()).hexdigest()!=h: raise ValueError(k)
        d=HERE.relative_to(ROOT).as_posix()
        def run(cmd):
            result=subprocess.run([sys.executable,'-B',*cmd.split()],cwd=tmp,capture_output=True,
                   env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONIOENCODING='utf-8'),
                   text=True,encoding='utf-8')
            t=(result.stdout+result.stderr).strip()
            if result.returncode: raise ValueError(cmd+'\n'+t[-2000:])
            print(cmd,t.splitlines()[-1][:204],flush=True)
        import re
        log=(tmp/d/'Verified.log').read_text(encoding='utf8')
        checks=re.findall(r'^([A-Za-z0-9]+\.lean)  (\d+) checks  SHA256 ([0-9a-f]{64})$',log,re.M)
        if len(checks)!=25 or sum(int(n) for _,n,_ in checks)!=142:
            raise ValueError('Lean check inventory')
        for name,_,digest in checks:
            if not any(hashlib.sha256(p.read_bytes()).hexdigest()==digest for p in tmp.rglob(name)):
                raise ValueError('missing verified source '+name)
        print('PASS extracted sources agree with all 25 Lean hashes')
        cmds=[d+'/'+s for s in ['replay.py','grid.py','field_proof.py','independent_check.py',
               'independent_check.py --half','optics/audit_registration.py']]
        cmds+=['-m unittest discover -s '+d+' -t .',
               '-m research.full18.next_2026_12_23.exact.turns --cloud',
               '-m research.full18.next_2026_12_23.exact.degree',
               '-m research.full18.next_2026_12_23.exact.compare']
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run,cmds))
        print('PASS checksums and',len(cmds),'clean Python replays')

if __name__=='__main__':
    if '--check-only' not in sys.argv: build()
    if '--build-only' not in sys.argv: check()
